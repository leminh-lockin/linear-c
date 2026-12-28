"""60-second GPU job that writes line by line and exits cleanly on STOP."""
import json, os, sys, time
from pathlib import Path
import torch

night = Path(os.environ.get("LC_NIGHT", ".night"))
out, secs = Path(sys.argv[1]), float(sys.argv[2])
a = torch.randn(2048, 2048, device="cuda")
t0, n = time.time(), 0
with open(out, "w") as f:
    while time.time() - t0 < secs:
        s = (a @ a).sum().item(); n += 1
        if n % 50 == 0:
            f.write(json.dumps({"n": n, "t": time.time() - t0, "sum": s}) + "\n"); f.flush()
            if (night / "STOP").exists():
                f.write(json.dumps({"status": "stopped", "t": time.time() - t0}) + "\n"); sys.exit(0)
    f.write(json.dumps({"status": "complete", "t": time.time() - t0}) + "\n")
