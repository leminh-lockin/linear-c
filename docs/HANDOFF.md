# Handoff (updated 2026-12-28 00:55)

**Verified**
- E0 ruler: `results/20261228_001008_e0`. Tokens exact, deterministic, blank 91.5%, ceiling 2.5% (lookalikes).
- E1 curve, best human font, 80 validation pages: 16x16 20.3%, 12x16 25.3%, 10x16 32.6%, 8x16 44.4%, 8x12 96.2%. Knee = 16x16.
- E2 gradient: `results/20261228_004241_e2_16x16`. Autograd = finite differences on 10 pixels, weights frozen, 4-string overfit 30.9% -> 0.8%.
- G1 = CONDITIONAL; conditions being met by the deep font search (job 045).

**Running / queued**: `queue/` (GPU, tmux `lc-queue`), G2 by Codex 1 -> `docs/agent_reports/G2_codex.md`.

**Next**
1. G2 at least CONDITIONAL and job 046 shows rounding only -> start E3.
2. E3: `python -m lc.e3 --cell 16x16 --font F --fit X --seed 0|1`, seed 2 from a different good font, one seed at 12x16, and `--mode style` as the same-budget human control.
3. E4 on test, once: plan file for `lc.e4`, then `lc.final`. Then E5 on SmolVLM2, the cost table, reports.

**Open doubts**
- Checkpointing changes single logits by up to 1.5 (loss by 0.0003).
- Runaway outputs dominate small cells.
- 2.2 GB of VRAM belongs to another project's speech worker; leave it.

**At the end**: `lc/muse_bridge/up.sh stop`, reports, commit, then `.night/DONE.json`.
