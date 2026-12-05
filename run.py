"""
run.pyb

Starts the pose sandbox. Run it with the project venv:

    .venv/bin/python run.py
"""

if __name__ == "__main__":
    # Only here: the processes of lib/common/worker.py import this file again.
    from interface.user_interface import main

    main()
