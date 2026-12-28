"""Small MCP server (stdio) that lets the lead hand one bounded task to the Muse CLI.

Muse is told not to edit, and any action that needs approval is refused because stdin is closed.
"""
import os, subprocess
from pathlib import Path
from mcp.server.mcpserver import MCPServer

ROOT = Path(__file__).resolve().parents[1]
RULES = "Do not create, edit or delete files. Do not start other agents. Do not read credentials.\n\n"
server = MCPServer("muse")


@server.tool()
def muse_task(prompt: str, effort: str = "medium", timeout_min: float = 20) -> str:
    """Give Muse one self-contained, read-only task about this project and return its answer."""
    cmd = ["muse", "exec", "--provider", os.environ.get("LC_MUSE_PROVIDER", "meta"), "--workspace", str(ROOT),
           "--approval-mode", "untrusted", "--disable-write", "--reasoning-effort", effort, RULES + prompt]
    try:
        p = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60 * timeout_min)
    except subprocess.TimeoutExpired:
        return f"ERROR: Muse timed out after {timeout_min} min"
    return p.stdout.strip() if p.returncode == 0 else f"ERROR: exit {p.returncode}\n{(p.stderr or p.stdout)[-1500:]}"


if __name__ == "__main__":
    server.run()
