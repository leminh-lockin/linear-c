# Research log

## 2026-12-27, Phase 0
- Language: Loc asked for English everywhere; this overrides the Vietnamese rules in NIGHT.md (the sleep line stays as written).
- `codex1` = `CODEX_HOME=~/.codex`, `codex2` = `CODEX_HOME=~/.codex-plus2`. Both work with gpt-6.2-sol; reasoning tokens 0 on a lookup, 409 on a real review. gpt-6.1-sol also works (1054).
- `agy` is not installed and the old `gemini` CLI is retired. Literature delta uses web search.
- Kiro works read-only. Muse: bridge in `lc/muse_mcp.py`, waiting for login and MCP approval.
- Second VLM: SmolVLM2-2.2B-Instruct @ be92141c8d0ceb98596a923c308ac2bbb4a7c466 (Apache-2.0).
- Experiment code lives in `lc/`, run with `python -m`, because `scripts/queue.py` would shadow the standard `queue` module.
- `linear_c_pilot.py` is not in this folder, so the OCR-proxy fallback of section 9 would have to be rewritten.
- Codex review of the queue found that workers could survive a timeout and that quick jobs could be marked as timeouts. Fixed, with tests.
- Qwen3-VL-2B-Instruct @ 89644892e4d85e24eaac8bacfd4f463576704203: 512x128 page, 64 visual tokens, not resized, CER 0.047 on 128 characters, peak 4.0 GiB. Its generation_config turns sampling on, so greedy must be forced.
- Muse: Loc asked for the web-account bridge. Copied from ACADEMIC-FORGE to `lc/muse_bridge/` (port 8791, sessions `lc-muse-*`, state in `.night/muse`). This replaces the CLI bridge. Loc explicitly allowed the tunnel. Close it at the end with `lc/muse_bridge/up.sh stop`.
