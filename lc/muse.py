"""Hand text jobs to Muse and check what comes back. Muse's output is untrusted text: stored, never executed.

python -m lc.muse ping | post NAME TASK_FILE OUT.md[,OUT.json] [INPUT_FILE ...] | wait TASK_ID [MINUTES] | status
"""
import json, os, re, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".night/muse"
OUT = ROOT / "docs/agent_reports/muse"
PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.\w+|/home/\w+|leminhloc|\bLoc\b|hf_[A-Za-z0-9]{20,}|sk-[\w-]{20,}|[0-9a-f]{48}")
NAME = re.compile(r"[a-z0-9_]+/[A-Za-z0-9_-]+\.(md|json)")


def call(tool, **args):
    url = os.environ.get("LC_MUSE_URL", "http://127.0.0.1:8791/mcp")
    token = re.search(r"claude:(\w+)", os.environ.get("LC_MUSE_TOKENS") or (STATE / "tokens").read_text())[1]
    body = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=tool, arguments=args))
    req = urllib.request.Request(url, json.dumps(body).encode(), {"authorization": "Bearer " + token, "content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=30))["result"]
    d = json.loads(r["content"][0]["text"])
    if r["isError"]:
        raise RuntimeError(d)
    return d


def post(name, job, outputs, inputs):
    allowed = [f"{name}/{o}" for o in outputs]
    if not allowed or not all(NAME.fullmatch(a) for a in allowed):
        raise ValueError(f"bad output names {allowed}")
    files = {}
    for i in inputs:
        p = (ROOT / i).resolve()
        rel = p.relative_to(ROOT)
        if rel.parts[0] not in ("lc", "docs", "tests", "scripts", "results"):
            raise ValueError(f"{i} may not be sent")
        files[str(rel)] = p.read_text()
    payload = dict(job=job, files=files, allowed=allowed)
    text = json.dumps(payload)
    if m := PRIVATE.search(text):
        raise ValueError(f"private data near offset {m.start()}; not sent")
    if len(text.encode()) > 200_000:
        raise ValueError("job is too large")
    return call("post_task", to="muse", kind="research_text", payload=payload, key=f"{name}-{time.time_ns()}")["task"]["id"]


def check(task):
    """Return {path: text} or raise ValueError."""
    r = task["result"]
    if task["status"] != "done":
        raise ValueError(f"Muse did not finish: {str(r)[:500]}")
    if isinstance(r, str):
        r = json.loads(r)
    files = r.get("files") if isinstance(r, dict) else None
    allowed = task["payload"]["allowed"]
    if not isinstance(files, dict) or set(files) != set(allowed):
        raise ValueError("returned paths differ from the allowed paths")
    out = {}
    for path, text in files.items():
        if not NAME.fullmatch(path):
            raise ValueError("bad path")
        text = text if isinstance(text, str) else json.dumps(text, indent=1, ensure_ascii=False)
        if not 20 <= len(text) <= 200_000 or "\0" in text:
            raise ValueError(f"{path}: empty, too long or not text")
        if path.endswith(".json"):
            json.loads(text)
        out[path] = text
    return out


def store(files, out=OUT):
    for path, text in files.items():
        f = out / path
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.is_symlink() or not f.parent.resolve().is_relative_to(out.resolve()):
            raise ValueError("path leaves the report folder")
        f.write_text(text)
        print("stored", path, len(text), "chars")


def wait(tid, minutes):
    end = time.monotonic() + 60 * minutes
    while time.monotonic() < end and not (ROOT / ".night/STOP").exists():
        t = call("get_task", id=tid)["task"]
        if t["status"] in ("done", "failed"):
            return t
        time.sleep(5)
    sys.exit(f"no answer to {tid} in {minutes} min; it stays queued")


def main():
    cmd, *a = sys.argv[1:]
    if cmd == "ping":
        print(call("post_task", to="muse", kind="ping", key=f"ping-{time.time_ns()}")["task"]["id"])
    elif cmd == "post":
        print(post(a[0], Path(a[1]).read_text(), a[2].split(","), a[3:]))
    elif cmd == "wait":
        t = wait(a[0], float(a[1]) if len(a) > 1 else 45)
        if t["kind"] == "ping":
            print("ping:", t["status"], str(t["result"])[:80])
        else:
            store(check(t))
    elif cmd == "status":
        for t in call("list_tasks")["tasks"]:
            print(t["id"], t["kind"], t["status"], "attempts", t["attempts"], t["updated_at"])


if __name__ == "__main__":
    main()
