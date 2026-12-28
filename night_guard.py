#!/usr/bin/env python3
"""night_guard.py - keep this laptop awake while the Linear C night runs, then suspend it.

Run it yourself, in its own terminal, from the project folder:

    python3 night_guard.py --check          # is everything ready? changes nothing
    python3 night_guard.py --hours 8        # hold the machine awake, suspend at the end
    python3 night_guard.py --hours 8 --dry-run   # same, but never suspends

Why a separate program: if Claude Code hits its usage limit or crashes at 3 am, the machine
must still go to sleep in the morning. This script needs no AI, no network and no sudo.

It suspends when the first of these happens:
  * the lead writes .night/DONE.json (work finished), or
  * the deadline passes, or
  * the charger is unplugged and the battery drops to 20%.

To keep the machine awake after all:  touch .night/KEEP_AWAKE     (or press Ctrl+C here)

It never kills a process, never uses sudo, and never changes a power setting.
"""
import argparse, datetime as dt, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hours", type=float, default=8.0, help="hard limit from now (default 8)")
ap.add_argument("--wrap-up", type=float, default=45, help="minutes before the deadline when no new GPU job may start")
ap.add_argument("--grace", type=float, default=15, help="minutes that running GPU jobs get to save and stop")
ap.add_argument("--poll", type=float, default=20, help="seconds between checks")
ap.add_argument("--countdown", type=float, default=60, help="seconds of warning before suspending")
ap.add_argument("--project", default=".", help="project folder (default: here)")
ap.add_argument("--check", action="store_true", help="only report readiness")
ap.add_argument("--dry-run", action="store_true", help="do everything except suspend")
args = ap.parse_args()

ROOT = Path(args.project).resolve()
NIGHT = ROOT / ".night"
LOG = NIGHT / "guard.log"


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sh(*cmd, timeout=15):
    """Run a command. Returns (exit code, output); a missing or stuck command is exit code 127 or 124."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError:
        return 127, f"{cmd[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, f"{cmd[0]} timed out"


def can_suspend():
    """Ask systemd-logind whether this user may suspend without a password: yes / challenge / no / na / ..."""
    rc, out = sh("busctl", "--system", "call", "org.freedesktop.login1", "/org/freedesktop/login1",
                 "org.freedesktop.login1.Manager", "CanSuspend")
    return out.split('"')[1] if rc == 0 and '"' in out else f"unknown ({out[:80]})"


def power():
    """(on charger?, battery %). None where the machine does not say."""
    plugged, pct = None, None
    for d in Path("/sys/class/power_supply").glob("*"):
        try:
            kind = (d / "type").read_text().strip()
            if kind in ("Mains", "USB") and (d / "online").exists():
                plugged = bool(plugged) or (d / "online").read_text().strip() != "0"
            elif kind == "Battery" and not ((d / "scope").exists() and (d / "scope").read_text().strip() == "Device"):
                pct = int((d / "capacity").read_text())
        except (OSError, ValueError):
            pass
    return plugged, pct


def gpu():
    rc, out = sh("nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits")
    if rc:
        return None
    try:
        n, t, u, m, tot = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": n, "temp_c": int(t), "util_pct": int(u), "mem_mib": int(m), "mem_total_mib": int(tot)}
    except (ValueError, IndexError):
        return None


def project_gpu_jobs():
    """GPU compute processes that were started inside the project folder."""
    rc, out = sh("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    pids = []
    for x in out.split() if rc == 0 else []:
        try:
            cwd = Path(os.readlink(f"/proc/{int(x)}/cwd"))
            if cwd == ROOT or ROOT in cwd.parents:
                pids.append(int(x))
        except (OSError, ValueError):
            pass
    return pids


def updates_running():
    return any(sh("pgrep", "-x", n)[0] == 0 for n in ("apt", "apt-get", "dpkg", "unattended-upgr"))


def write_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def check():
    ok = True
    def row(good, text):
        nonlocal ok
        ok &= good is not False
        print({True: "[ OK ]", False: "[FAIL]", None: "[ ?? ]"}[good], text)
    s = can_suspend()
    row(s == "yes", f"Suspend không cần mật khẩu: {s}" + ("" if s == "yes" else "  -> máy sẽ KHÔNG tự suspend được"))
    row(shutil.which("systemd-inhibit") is not None, "systemd-inhibit có sẵn (giữ máy thức)")
    if "GNOME" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
        row(True if shutil.which("gnome-session-inhibit") else None, "gnome-session-inhibit (chặn GNOME tự ngủ khi không ai dùng)")
    p, b = power()
    row(p, f"Đang cắm sạc: {p}, pin {b}%")
    g = gpu()
    row(g is not None, f"GPU: {g}" if g else "nvidia-smi không chạy được")
    free = shutil.disk_usage(ROOT).free / 1e9
    row(free > 25, f"Ổ đĩa còn trống {free:.0f} GB (cần khoảng 25 GB cho PyTorch và model)")
    row(True, f"Thư mục dự án: {ROOT}")
    print("\nSẵn sàng." if ok else "\nCó mục FAIL: sửa xong rồi hãy đi ngủ.")
    return 0 if ok else 1


if args.check:
    sys.exit(check())

# ---------------------------------------------------------------- the night itself
NIGHT.mkdir(exist_ok=True)
for old in ("STOP_NEW_JOBS", "STOP", "KEEP_AWAKE"):
    (NIGHT / old).unlink(missing_ok=True)
start = time.time()
deadline = start + args.hours * 3600
DONE = NIGHT / "DONE.json"
holders = []


def hold_awake():
    me = str(os.getpid())
    keep = ["tail", f"--pid={me}", "-f", "/dev/null"]     # ends by itself if this script dies
    cmds = [["systemd-inhibit", "--what=sleep:idle", "--mode=block", "--who=linear-c night",
             "--why=GPU experiments are running"] + keep]
    if shutil.which("gnome-session-inhibit") and "GNOME" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper():
        cmds.append(["gnome-session-inhibit", "--inhibit", "suspend", "--reason", "GPU experiments are running"] + keep)
    for c in cmds:
        try:
            holders.append(subprocess.Popen(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
        except FileNotFoundError:
            log(f"WARNING: {c[0]} not found")
    time.sleep(1)
    alive = [h for h in holders if h.poll() is None]
    log(f"Holding the machine awake with {len(alive)} of {len(cmds)} locks")
    if not alive:
        log("WARNING: no lock was accepted. Turn off automatic suspend in Settings > Power for tonight.")


def release():
    for h in holders:
        try:
            os.killpg(h.pid, signal.SIGTERM)
            h.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    holders.clear()


def finished():
    try:
        return DONE.stat().st_mtime >= start
    except OSError:
        return False


def wait_while(cond, minutes, why):
    end = time.time() + minutes * 60
    said = False
    while cond() and time.time() < end:
        if not said:
            log(f"Waiting up to {minutes:g} min: {why}")
            said = True
        time.sleep(min(args.poll, 10))
    return not cond()


def bye(*_):
    release()
    log("Stopped by hand. The machine stays awake.")
    sys.exit(130)


signal.signal(signal.SIGINT, bye)
signal.signal(signal.SIGTERM, bye)

log(f"Night starts. Deadline {dt.datetime.fromtimestamp(deadline):%a %H:%M}. Project {ROOT}")
s = can_suspend()
if s != "yes":
    log(f"WARNING: logind answers '{s}' to CanSuspend, so the suspend at the end may fail")
hold_awake()

reason, last_note = None, 0
while reason is None:
    now = time.time()
    plugged, pct = power()
    g = gpu()
    write_atomic(NIGHT / "status.json", {
        "now": dt.datetime.now().isoformat(timespec="seconds"),
        "started": dt.datetime.fromtimestamp(start).isoformat(timespec="seconds"),
        "deadline": dt.datetime.fromtimestamp(deadline).isoformat(timespec="seconds"),
        "minutes_left": round((deadline - now) / 60, 1),
        "no_new_gpu_jobs": now >= deadline - args.wrap_up * 60,
        "plugged_in": plugged, "battery_pct": pct, "gpu": g})
    if now - last_note > 1800:
        log(f"{(deadline - now) / 3600:.1f} h left, plugged in: {plugged}, battery {pct}%, GPU {g}")
        last_note = now
    if now >= deadline - args.wrap_up * 60 and not (NIGHT / "STOP_NEW_JOBS").exists():
        (NIGHT / "STOP_NEW_JOBS").touch()
        log("Wrap-up time: no new GPU jobs from here")
    if finished():
        reason = "the lead reported that the work is finished"
    elif now >= deadline:
        reason = "the deadline has passed"
    elif plugged is False and pct is not None and pct <= 20:
        reason = f"unplugged and battery at {pct}%"
    else:
        time.sleep(max(0.05, min(args.poll, deadline - now)))

log(f"Ending the night: {reason}")
(NIGHT / "STOP_NEW_JOBS").touch()
(NIGHT / "STOP").touch()          # running jobs poll this file, save and exit
low = reason.startswith("unplugged")
if not wait_while(project_gpu_jobs, 2 if low else args.grace, "GPU jobs of this project are saving"):
    log("GPU jobs are still running. Their results are on disk up to the last save; suspending does not kill them.")
if not low and not wait_while(updates_running, 30, "a system update is running"):
    release()
    log("A system update is still running, so the machine stays awake.")
    sys.exit(3)
if (NIGHT / "KEEP_AWAKE").exists():
    release()
    log("KEEP_AWAKE found. The machine stays awake.")
    sys.exit(0)

log(f"Suspending in {args.countdown:g} s. Ctrl+C or `touch {NIGHT / 'KEEP_AWAKE'}` cancels.")
end = time.time() + args.countdown
while time.time() < end:
    if (NIGHT / "KEEP_AWAKE").exists():
        release()
        log("KEEP_AWAKE found. The machine stays awake.")
        sys.exit(0)
    time.sleep(0.5)

release()                          # newer systemd also honours our own lock, so let go first
os.sync()
if args.dry_run:
    log("Dry run: this is where the machine would suspend.")
    sys.exit(0)
for attempt in range(1, 4):
    log(f"systemctl suspend (try {attempt})")
    rc, out = sh("systemctl", "suspend", timeout=60)
    if rc == 0:
        log("Suspend accepted. Good morning.")
        sys.exit(0)
    log(f"Suspend refused (exit {rc}): {out[:300]}")
    if attempt < 3:
        time.sleep(min(180, args.poll * 9))
log("Could not suspend without a password or past another program's lock. The machine is left awake and idle.")
sys.exit(4)
