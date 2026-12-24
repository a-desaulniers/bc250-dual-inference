#!/usr/bin/env python3
"""Run both boards above 1500 MHz only while their temperatures are being watched. Run on the main board's host, not in a container.

Each board runs board-guard.sh, which puts its own GPU back to 1500 MHz if anything goes wrong. When one board drops,
this script drops the other. After "too hot" both stay at 1500 until the server is restarted; after a lost connection it tries again.
It waits for llama-server, and ends when the server stops.
Usage: SECOND_BOARD=user@host scripts/clock-guard.py MHZ        limits: HEAT_GPU (80 C) and HEAT_CPU (88 C)
"""
import datetime, fcntl, os, signal, subprocess, sys, threading, time

D = os.path.dirname(os.path.abspath(__file__))
SECOND = os.environ.get("SECOND_BOARD") or sys.exit("set SECOND_BOARD to user@host of the second board")
if len(sys.argv) != 2 or not sys.argv[1].isdigit():
    sys.exit("usage: SECOND_BOARD=user@host clock-guard.py MHZ")
ARGS = [sys.argv[1], os.environ.get("HEAT_GPU", "80"), os.environ.get("HEAT_CPU", "88")]
stopping = threading.Event()


def log(text):
    print(f"{datetime.datetime.now():%m-%d %H:%M:%S} {text}", flush=True)


class Board:
    def __init__(self, name, cmd):
        self.name, self.end, self.last, self.max = name, None, time.time(), [0, 0]
        with open(f"{D}/board-guard.sh") as script:
            self.p = subprocess.Popen(cmd + ["bash", "-s", *ARGS], stdin=script, stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.t = threading.Thread(target=self.read, daemon=True)
        self.t.start()

    def read(self):
        for line in self.p.stdout:
            if line.startswith("T "):
                now = [int(x) for x in line.split()[1:]]
                self.last, self.max = time.time(), [max(a, b) for a, b in zip(self.max, now)]
            else:
                self.end = line.strip().removeprefix("END ")
        self.end = self.end or "connection lost"

    def problem(self):
        return self.end or ("no temperature for 15 s" if time.time() - self.last > 15 else None)

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
        try:
            self.p.wait(15)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.t.join(5)


def server_running():
    return subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 0


def watch():
    """Hold the clock until something ends it; returns the reason, or None if the server stopped"""
    boards = [Board("main board", []), Board("second board", ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=3", SECOND])]
    log(f"both boards at {ARGS[0]} MHz; limits: graphics {ARGS[1]} C, processor {ARGS[2]} C")
    why = None
    try:
        while not stopping.wait(1) and server_running():
            why = next((f"{b.name}: {b.problem()}" for b in boards if b.problem()), None)
            if why:
                break
    finally:
        for b in boards:
            b.stop()
        # also from here, in case a board's own script could not do it
        subprocess.run([f"{D}/gpu-clock.sh", "1500"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        log("both boards set to 1500 MHz" + (f" ({why})" if why else "") + "; hottest: "
            + ", ".join(f"{b.name} graphics {b.max[0]} processor {b.max[1]}" for b in boards))
    return why


lock = open(f"{os.environ.get('XDG_RUNTIME_DIR', '/tmp')}/bc250-clock-guard.lock", "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit(0)  # already running
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, lambda *_: stopping.set())
while not stopping.is_set() and not server_running():
    stopping.wait(2)
while not stopping.is_set() and server_running():
    why = watch()
    if why and "TOO HOT" in why:
        log("staying at 1500 MHz until the server is restarted")
        subprocess.run(["notify-send", "-u", "critical", "AI server slowed down to cool off", why], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while not stopping.wait(5) and server_running():
            pass
    elif why:
        stopping.wait(30)
