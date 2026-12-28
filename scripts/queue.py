#!/usr/bin/env python3
"""GPU job queue: runs queue/*.json one at a time, in name order.

Job file: {"cmd": ["python", "x.py"], "timeout_min": 60}   ("python" means the project venv)
Finished jobs move to queue/done or queue/failed; nothing is ever retried automatically.
Write job files atomically (write *.tmp, then rename to *.json).
Run with --drain to exit when the queue is empty. By default it waits for more jobs.
"""
import datetime as dt, fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q = Path(os.environ.get("LC_QUEUE", ROOT / "queue"))
NIGHT = Path(os.environ.get("LC_NIGHT", ROOT / ".night"))
LOGS = NIGHT / "logs"
GRACE = float(os.environ.get("LC_GRACE", 600))  # seconds a job gets to save after STOP


def log(msg):
    line = f"{dt.datetime.now():%F %T} {msg}"
    print(line, flush=True)
    with open(LOGS / "queue.log", "a") as f:
        f.write(line + "\n")


def alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def end(proc):
    """Stop the process group this script started, including workers that outlive their parent."""
    for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
        t = time.monotonic()
        while alive(proc.pid) and time.monotonic() - t < wait:
            if time.monotonic() - t < 0.5:
                os.killpg(proc.pid, sig)
            proc.poll()  # reap the leader
            time.sleep(0.2)


def run(path):
    job = json.loads(path.read_text())
    cmd = list(job["cmd"])
    if cmd[0] == "python":
        cmd[0] = str(ROOT / ".venv/bin/python")
    limit = time.monotonic() + 60 * job.get("timeout_min", 60)
    stop_at = None
    with open(LOGS / f"job_{path.stem}.log", "a") as out:
        p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            now = time.monotonic()
            if stop_at is None and (NIGHT / "STOP").exists():
                stop_at = now + GRACE
            if now > limit or (stop_at and now > stop_at):
                end(p)
                return "timeout"
            time.sleep(0.5)
        end(p)  # no worker may keep the GPU after its parent exits
    return "ok" if p.returncode == 0 else f"exit {p.returncode}"


def main():
    for d in (Q / "done", Q / "failed", LOGS):
        d.mkdir(parents=True, exist_ok=True)
    lock = open(NIGHT / "queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another queue is already running")
    log("queue started")
    while not any((NIGHT / s).exists() for s in ("STOP", "STOP_NEW_JOBS")):
        jobs = sorted(Q.glob("*.json"))
        if not jobs:
            if "--drain" in sys.argv:
                break
            time.sleep(3)
            continue
        path, t0 = jobs[0], time.time()
        log(f"start {path.name}")
        try:
            result = run(path)
        except Exception as e:  # a bad job file must not stop the night
            result = f"bad job: {e!r}"
        path.rename(Q / ("done" if result == "ok" else "failed") / f"{path.stem}.{time.time_ns()}.json")
        log(f"end {path.name}: {result} after {(time.time() - t0) / 60:.1f} min")
    log("queue stopped")


if __name__ == "__main__":
    main()
