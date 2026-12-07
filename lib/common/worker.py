"""
lib/common/worker.py

Work in other processes, so that it does not hold up the window:

    spawn        starts a process that runs a function, with this process's settings
    Worker       a process that runs generators of (fraction done, text), one at a time;
                 finish() asks the running one to end early but keep what it has
    Finish       what a job gets at a yield when finish() was called
    Helpers      processes that answer calls, for the parallel parts of a job
    relayed      the steps of a generator, shown in another way
    scaled       the steps of a generator as a part of a longer job
    WorkerError  a job failed, or its process ended

Processes are spawned, never forked: threads and native libraries do not survive a fork.
No user interface here. Fixed values are in constants.py.
"""

import atexit
import importlib
import multiprocessing
import signal
from collections import deque
from multiprocessing.connection import wait

import constants as C
import settings


class WorkerError(Exception):
    pass


class Finish(Exception):
    """Thrown into a job at a yield by Worker.finish: end early, keeping what there is. A job
    that does not catch it is cancelled."""


FINISH = "finish"        # in a message, instead of a job's target: throw Finish into it


def _function(target: str):
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _entry(conn, values, target, args):
    """What a spawned process runs. The settings go first: imports read them."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # the window's process ends this one
    settings.apply(values)
    try:
        _function(target)(conn, *args)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass                                         # the window's process is gone


def spawn(target: str, *args, daemon=True):
    """
    (process, connection) of a process running target, "module:function", with its end
    and args. Only one that is not a daemon can start processes itself; it must be stopped
    before this process exits.
    """
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    process = context.Process(target=_entry, args=(theirs, settings.snapshot(), target, args),
                              daemon=daemon)
    process.start()
    theirs.close()       # so that this process notices when the other one ends
    return process, ours


# ----------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------
def _serve(conn):
    """
    Run the jobs that arrive: (number, target, arguments, settings). During a job, a message
    with no target cancels it; one with FINISH throws Finish into it (the first one only).
    """
    while True:
        number, target, args, values = conn.recv()
        if target is None or target == FINISH:     # of a job that has ended by itself
            continue
        steps = None
        try:
            settings.apply(values)
            steps = _function(target)(*args)
            finish, asked = False, False
            while True:
                try:
                    progress = steps.throw(Finish()) if finish else next(steps)
                except StopIteration as end:
                    reply = "done", end.value
                    break
                except Finish:           # a job that does not end early is cancelled
                    reply = "cancelled", None
                    break
                finish = False
                conn.send((number, "progress", progress))
                if conn.poll():
                    _, what, _, _ = conn.recv()
                    if what == FINISH:
                        finish, asked = not asked, True
                        continue
                    reply = "cancelled", None
                    break
        except (EOFError, BrokenPipeError, ConnectionResetError):
            raise
        except Exception as err:     # whatever a job does, the next one can run
            reply = "error", str(err) or type(err).__name__
        finally:
            if steps is not None:
                steps.close()        # it tidies up before the reply
        try:
            conn.send((number, *reply))
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as err:     # a result that cannot be sent
            conn.send((number, "error", str(err)))


class _Job:
    """The steps of a job of a Worker, an iterator; close() cancels it, also before it began."""

    def __init__(self, worker, steps):
        self.worker, self.steps, self.ended = worker, steps, False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.steps)
        except BaseException:
            self._end()
            raise

    def close(self):
        try:
            self.steps.close()
        finally:
            self._end()

    def _end(self):
        if not self.ended:
            self.ended = True
            self.worker._ended(self)


class Worker:
    """
    run() gives a job's steps; note says that a cancelled job is still tidying up. One job at
    a time: busy says whether one runs and title what it is; the functions given to watch()
    are called when one starts and when it ends.
    """

    def __init__(self):
        self._process = self._conn = None
        self._tidying = None     # number of a cancelled job that has not ended yet
        self._number = 0
        self._job = None         # the _Job that runs
        self._running = None     # its number, once it was sent
        self.title = ""          # what the job that runs is
        self._watchers = []

    @property
    def busy(self) -> bool:
        return self._job is not None

    def watch(self, function):
        """Call function() when a job starts and when it ends."""
        self._watchers.append(function)

    def _tell(self):
        for function in self._watchers:
            function()

    def _ended(self, job):
        if job is self._job:
            self._job, self._running, self.title = None, None, ""
            self._tell()

    def finish(self):
        """Ask the job that runs to end early and keep what it has (Finish); it may not."""
        if self._running is None or self._conn is None:
            return
        try:
            self._conn.send((self._running, FINISH, (), None))
        except OSError:
            pass                 # the job's steps notice that the process ended

    def start(self):
        """Start the process, unless it runs. It stays for the next job."""
        if self._process is not None and not self._process.is_alive():
            self._drop()
        if self._process is None:
            self._process, self._conn = spawn("lib.common.worker:_serve", daemon=False)
            # After the spawn, so before multiprocessing's own, which waits for it to end.
            atexit.unregister(self.stop)
            atexit.register(self.stop)

    def _drop(self):
        if self._conn is not None:
            self._conn.close()
        self._process = self._conn = self._tidying = None

    def run(self, target: str, *args, title: str = ""):
        """
        Iterator of (fraction done, text) that runs a generator function, given as
        "module:function", in the process, and returns what that returns. Closing it
        cancels. WorkerError with the text of what went wrong; at once if a job runs
        already. If the function also yields the new lines of a log, third, all of them are
        handed on. title: what the job is, for busy.
        """
        if self.busy:
            raise WorkerError(f"busy with {self.title}")
        self._job = _Job(self, self._steps(target, args))
        self.title = title or target
        self._tell()
        return self._job

    def _steps(self, target, args):
        self._number += 1
        number, last, ended = self._number, (0.0, "Starting"), False
        lines = []               # of the log, not handed on yet
        try:
            try:
                self.start()
                self._conn.send((number, target, args, settings.snapshot()))
                self._running = number
                while self._conn is not None:        # None once stop() was called
                    wait = C.WORKER_POLL_S
                    while self._conn.poll(wait):
                        wait = 0                     # what is there, up to the newest
                        which, kind, value = self._conn.recv()
                        if which != number:          # of a job cancelled before
                            if which == self._tidying and kind != "progress":
                                self._tidying = None
                            continue
                        if kind == "progress":
                            last = value[:2]
                            lines += value[2] if len(value) > 2 else ()
                            continue
                        ended = True
                        if kind == "error":
                            raise WorkerError(value)
                        if lines:
                            yield (*last, lines)
                        return value
                    if lines:
                        new, lines = lines, []
                        yield (*last, new)
                    else:
                        yield last
                raise EOFError
            except (EOFError, OSError):
                ended = True
                self._drop()
                raise WorkerError("the background process ended") from None
        finally:
            if not ended:
                self._cancel(number)

    def _cancel(self, number):
        """Ask for the end of a job, and wait a little for it to tidy up."""
        if self._conn is None:
            return
        try:
            self._conn.send((number, None, (), None))
            self._tidying = number
            self._await_end(C.WORKER_STOP_S)
        except (EOFError, OSError):
            self._drop()

    def _await_end(self, wait: float):
        while self._tidying is not None and self._conn.poll(wait):
            which, kind, _ = self._conn.recv()
            if which == self._tidying and kind != "progress":
                self._tidying = None

    @property
    def note(self) -> str:
        """Between jobs: says that a cancelled one is still tidying up, else empty."""
        try:
            self._await_end(0)
        except (EOFError, OSError):
            self._drop()
        return "" if self._tidying is None else "The background process is still tidying up"

    def stop(self):
        """End the process; a job that runs is cancelled."""
        process = self._process
        self._drop()
        if process is not None:
            process.join(C.WORKER_STOP_S)
            if process.is_alive():
                process.terminate()
                process.join()


def relayed(steps, show):
    """Generator of show(step) of a generator's steps; returns what that returns."""
    while True:
        try:
            step = next(steps)
        except StopIteration as stop:
            return stop.value
        try:
            yield show(step)
        except GeneratorExit:
            steps.close()
            raise


def scaled(steps, start, end):
    """The steps of a generator between two fractions; returns what it returns."""
    return relayed(steps, lambda step: (start + (end - start) * step[0], step[1]))


# ----------------------------------------------------------------------------
# Helpers of a job
# ----------------------------------------------------------------------------
def _answer(conn, factory, args):
    """Make an object and answer calls of its methods: (name, arguments)."""
    thing = error = None
    try:
        thing = _function(factory)(*args)
    except Exception as err:
        error = str(err) or type(err).__name__
    while True:
        method, values = conn.recv()
        try:
            reply = (False, error) if error else (True, getattr(thing, method)(*values))
        except Exception as err:     # whatever a call does, the job hears of it
            reply = False, str(err) or type(err).__name__
        conn.send(reply)


class Helpers:
    """
    n processes, each with an object of its own that factory ("module:function") made of
    args. With n = 1, or if none can be started, the object is in this process. WorkerError
    when a call fails. To be stopped by whoever made them.
    """

    def __init__(self, n: int, factory: str, args):
        self._processes, self._conns, self._thing = [], [], None
        try:
            for _ in range(n if n > 1 else 0):
                process, conn = spawn("lib.common.worker:_answer", factory, args)
                self._processes.append(process)
                self._conns.append(conn)
        except OSError:
            pass                     # those that started do the work
        if not self._conns:
            self._thing = _function(factory)(*args)

    def __len__(self):
        return len(self._conns) or 1

    @staticmethod
    def _send(conn, method, args):
        try:
            conn.send((method, args))
        except OSError:
            raise WorkerError("a helper process ended") from None

    @staticmethod
    def _receive(conn):
        try:
            good, value = conn.recv()
        except (EOFError, OSError):
            raise WorkerError("a helper process ended") from None
        if not good:
            raise WorkerError(value)
        return value

    def all(self, method: str, args):
        """Call a method of every object; args: arguments for each. The list of answers."""
        if self._thing is not None:
            return [getattr(self._thing, method)(*args[0])]
        for conn, values in zip(self._conns, args):
            self._send(conn, method, values)
        return [self._receive(conn) for conn in self._conns]

    def run(self, method: str, chains):
        """
        Run generators side by side: each yields lists of arguments for a method, and gets
        the list of answers, from whichever objects were free. Generator of the number of
        answers so far, that returns what the generators returned.
        """
        chains = list(chains)
        out = [None] * len(chains)
        queue, missing, answers = deque(), {}, {}

        def advance(k, value):
            """Go on with a chain until it needs an answer."""
            try:
                jobs = chains[k].send(value)
                while not jobs:
                    jobs = chains[k].send([])
            except StopIteration as end:
                out[k] = end.value
                return
            answers[k], missing[k] = [None] * len(jobs), len(jobs)
            queue.extend((k, i, values) for i, values in enumerate(jobs))

        def found(k, i, value):
            answers[k][i] = value
            missing[k] -= 1
            if not missing[k]:
                advance(k, answers[k])

        for k in range(len(chains)):
            advance(k, None)
        free, busy, count = list(self._conns), {}, 0
        while queue or busy:
            if self._thing is not None:
                k, i, values = queue.popleft()
                found(k, i, getattr(self._thing, method)(*values))
                count += 1
                yield count
                continue
            while queue and free:
                k, i, values = queue.popleft()
                conn = free.pop()
                self._send(conn, method, values)
                busy[conn] = k, i
            for conn in wait(list(busy)):
                k, i = busy.pop(conn)
                value = self._receive(conn)
                free.append(conn)
                found(k, i, value)
                count += 1
            yield count
        return out

    def stop(self):
        """End the processes, in the middle of a call too."""
        for conn in self._conns:
            conn.close()
        for process in self._processes:
            process.terminate()
        for process in self._processes:
            process.join()
        self._processes, self._conns = [], []
