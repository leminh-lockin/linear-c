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

## 2026-12-28
- E0 `results/20261228_001008_e0`: tokens exact on 5 page sizes, deterministic, blank 0.915 and wrong page 0.926 CER, ceiling 2.5% (see protocol addition).
- The processor's default minimum upscales pages under 65,536 px (8 tokens become 72). `SIZE` in `lc/vlm.py` sets the limits; `Qwen.inputs` asserts the size.
- Literature delta (3 web searches, no agent): no paper found that optimizes glyph shapes for a VLM reader. This is a short search, not proof of absence.
- Muse answers pings but its schedule refuses `research_text`. Not worked around. It needs new rules pasted by Loc (`.night/muse/PASTE_RULES.txt`). Test job 89ece947d32c stays queued.
- A speech worker of another project holds about 2.2 GB of VRAM. Not ours, left alone; training must fit in about 5.3 GB.
