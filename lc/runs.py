"""Run records: results/<time>_<name>/ with config.json, pages.jsonl, metrics.json. Never overwritten."""
import datetime as dt, importlib.metadata as md, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = ROOT / ".night/STOP"


class Run:
    def __init__(self, name, **config):
        self.dir = ROOT / "results" / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{name}"
        self.dir.mkdir(parents=True)
        from . import vlm
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        config |= dict(name=name, argv=sys.argv, commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "lc")),
                       model=vlm.MODEL, revision=vlm.REV, versions={p: md.version(p) for p in ("torch", "transformers", "pillow", "numpy")})
        (self.dir / "config.json").write_text(json.dumps(config, indent=1))
        self.f = open(self.dir / "pages.jsonl", "a")
        self.finish({}, "running")
        print("run", self.dir.name, flush=True)

    def row(self, **r):
        self.f.write(json.dumps(r) + "\n"); self.f.flush()

    def finish(self, metrics, status="complete"):
        tmp = self.dir / "metrics.tmp"
        tmp.write_text(json.dumps(dict(status=status, **metrics), indent=1))
        os.replace(tmp, self.dir / "metrics.json")

    def check_stop(self, metrics=None):
        if STOP.exists():
            old = json.loads((self.dir / "metrics.json").read_text()); old.pop("status")
            self.finish(old | (metrics or {}), "stopped"); sys.exit(3)  # not 0: the queue must not file an unfinished job as done
