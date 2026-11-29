"""
lib/worker.py

Work in other processes, so that it does not hold up the window:

    spawn        starts a process that runs a function, with this process's settings
    Worker       a process that runs generators of (fraction done, text), one at a time
    WorkerError  a job failed, or its process ended

Processes are spawned, never forked: threads and native libraries do not survive a fork.
No user interface here. Fixed values are in constants.py.
"""

import importlib
import multiprocessing
import signal

import constants as C
import settings


class WorkerError(Exception):
    pass


def _function(target: str):
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def _entry(conn, values, target):
    """What a spawned process runs. The settings go first: imports read them."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # the window's process ends this one
    settings.apply(values)
    try:
        _function(target)(conn)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass                                         # the window's process is gone


def spawn(target: str):
    """(process, connection) of a process running target, "module:function", with its end."""
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    process = context.Process(target=_entry, args=(theirs, settings.snapshot(), target),
                              daemon=True)
    process.start()
    theirs.close()       # so that this process notices when the other one ends
    return process, ours


# ----------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------
def _serve(conn):
    """Run the jobs that arrive: (number, target, arguments, settings); no target: cancel."""
    while True:
        number, target, args, values = conn.recv()
        if target is None:       # of a job that has ended by itself
            continue
        steps = None
        try:
            settings.apply(values)
            steps = _function(target)(*args)
            while True:
                try:
                    progress = next(steps)
                except StopIteration as end:
                    reply = "done", end.value
                    break
                conn.send((number, "progress", progress))
                if conn.poll():
                    conn.recv()      # only its cancellation can come now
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


class Worker:
    """run() gives a job's steps; note says that a cancelled job is still tidying up."""

    def __init__(self):
        self._process = self._conn = None
        self._tidying = None     # number of a cancelled job that has not ended yet
        self._number = 0

    def start(self):
        """Start the process, unless it runs. It stays for the next job."""
        if self._process is not None and not self._process.is_alive():
            self._drop()
        if self._process is None:
            self._process, self._conn = spawn("lib.worker:_serve")

    def _drop(self):
        if self._conn is not None:
            self._conn.close()
        self._process = self._conn = self._tidying = None

    def run(self, target: str, *args):
        """
        Generator of (fraction done, text) that runs a generator function, given as
        "module:function", in the process, and returns what that returns. Closing it
        cancels. WorkerError with the text of what went wrong.
        """
        self._number += 1
        number, last, ended = self._number, (0.0, "Starting"), False
        try:
            try:
                self.start()
                self._conn.send((number, target, args, settings.snapshot()))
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
                            last = value
                            continue
                        ended = True
                        if kind == "error":
                            raise WorkerError(value)
                        return value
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
