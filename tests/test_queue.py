import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def drain(tmp, jobs, stop=None):
    (tmp / "night/logs").mkdir(parents=True); (tmp / "queue").mkdir()
    for name, job in jobs.items():
        (tmp / "queue" / f"{name}.json").write_text(json.dumps(job))
    if stop:
        (tmp / "night" / stop).touch()
    env = dict(os.environ, LC_NIGHT=str(tmp / "night"), LC_QUEUE=str(tmp / "queue"), LC_GRACE="1")
    subprocess.run([sys.executable, str(ROOT / "scripts/queue.py"), "--drain"], env=env, check=True, timeout=50)
    return {d: sorted(p.name.split(".")[0] for p in (tmp / "queue" / d).glob("*.json")) for d in ("done", "failed", "")}


def test_failure_is_skipped_and_order_kept(tmp_path):
    f = tmp_path / "o"
    r = drain(tmp_path, {"1": {"cmd": ["false"]}, "2": {"cmd": ["sh", "-c", f"echo b >> {f}"]}, "3": {"cmd": ["sh", "-c", f"echo c >> {f}"]}, "4": {"bad": 1}})
    assert r["failed"] == ["1", "4"] and r["done"] == ["2", "3"] and f.read_text() == "b\nc\n"


def test_no_new_jobs(tmp_path):
    assert drain(tmp_path, {"1": {"cmd": ["true"]}}, "STOP_NEW_JOBS")[""] == ["1"]


def test_worker_ignoring_sigterm_is_killed(tmp_path):
    pid = tmp_path / "pid"
    child = f"import signal,time,os; signal.signal(15, signal.SIG_IGN); open({str(pid)!r},'w').write(str(os.getpid())); time.sleep(90)"
    r = drain(tmp_path, {"1": {"cmd": [sys.executable, "-c", f"import subprocess,sys; subprocess.run([sys.executable,'-c',{child!r}])"], "timeout_min": 0.03}})
    assert r["failed"] == ["1"]
    time.sleep(0.5)
    st = Path(f"/proc/{pid.read_text()}/stat")
    assert not st.exists() or st.read_text().split()[2] == "Z"


def test_quick_job_is_not_a_timeout(tmp_path):
    assert drain(tmp_path, {"1": {"cmd": ["sleep", "0.1"], "timeout_min": 0.005}})["done"] == ["1"]
