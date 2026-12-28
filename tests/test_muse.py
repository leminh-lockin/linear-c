import json, os, subprocess, sys, time, urllib.error, urllib.request
import pytest
from lc import muse

URL, A, B = "http://127.0.0.1:18791/mcp", "a" * 40, "b" * 40


def task(files, **k):
    return dict(status="done", payload=dict(allowed=["t/r.md"]), result=dict(files=files)) | k


@pytest.fixture
def server(tmp_path, monkeypatch):
    env = dict(os.environ, TOKENS=f"claude:{A},muse:{B}", DB=str(tmp_path / "i.db"), PORT="18791", LEASE_SECONDS="1")
    p = subprocess.Popen([sys.executable, "-I", str(muse.ROOT / "lc/muse_bridge/server.py")], env=env, stderr=subprocess.DEVNULL)
    monkeypatch.setenv("LC_MUSE_URL", URL); monkeypatch.setenv("LC_MUSE_TOKENS", f"claude:{A}")
    for _ in range(50):
        try: urllib.request.urlopen(URL)
        except urllib.error.HTTPError: break
        except OSError: time.sleep(0.1)
    yield lambda who: monkeypatch.setenv("LC_MUSE_TOKENS", f"claude:{who}")
    p.terminate(); p.wait()


def test_round_trip_and_requeue(server):
    tid = muse.post("t", "write", ["r.md"], [])
    server(B)
    assert muse.call("claim_task")["task"]["id"] == tid
    assert muse.call("claim_task")["task"] is None
    time.sleep(1.2)  # no answer: the lease ends and the job is handed out again
    assert muse.call("claim_task")["task"]["attempts"] == 2
    muse.call("complete_task", id=tid, result={"files": {"t/r.md": "x" * 30}})
    server(A)
    assert muse.check(muse.call("get_task", id=tid)["task"]) == {"t/r.md": "x" * 30}


def test_wrong_key_is_refused(server):
    server("c" * 40)
    with pytest.raises(urllib.error.HTTPError):
        muse.call("claim_task")


@pytest.mark.parametrize("files", [{"../x.md": "x" * 30}, {"t/r.md": "x" * 30, "t/more.md": "x" * 30}, {"t/r.md": ""}, {}, "text"])
def test_bad_results_are_rejected(files):
    with pytest.raises(ValueError):
        muse.check(task(files))


def test_private_data_and_outside_files_are_not_sent():
    for job, inputs in (("mail me a@b.com", []), ("x", ["NIGHT.md"]), ("x", [".night/muse/tokens"]), ("x", ["../x"])):
        with pytest.raises((ValueError, FileNotFoundError)):
            muse.post("t", job, ["r.md"], inputs)
