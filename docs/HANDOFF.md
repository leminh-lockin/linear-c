# Handoff (updated 2026-12-28 03:20)

**Verified**
- E0 ruler `results/20261228_001008_e0`; E1 curve, best human font: 16x16 20.3%, 12x16 25.3%, 10x16 32.6%, 8x16 44.4%, 8x12 96.2%, smaller cells about 100%. Knee = 16x16.
- E2 gradient `results/20261228_004241_e2_16x16`. G1 CONDITIONAL (met), G2 CONDITIONAL (met, second verdict on the design without checkpointing).
- Validation only: seed 0 at 16x16 0.194 -> 0.077; style control (lr 0.03) 0.194 -> 0.168.

**Queue** (tmux `lc-queue`, name order): 120 s1, 121 dry run of the test code on validation, 122 diagnosis on validation, 130 s2, 140 12x16 s0, 150/151 style lr 0.01/0.003, 160 writes test plans by rule, 161 test 16x16, 162 test 12x16, 163 SmolVLM2.

**Next**
1. After 121: check that all six checks ran and `python -m lc.final RUN human s0 style` works. If not, remove 161-163 before they start.
2. After 161: `python -m lc.final RUN human,human2 s0 s1 s2 style noise0 shuffle0`; after 162: same with `s0 noise0 shuffle0`, then `python -m lc.matched RUN12 s0 RUN16 human,human2`.
3. `lc.bill`, confusion table, optional exploratory training at 8x16. No new GPU job after about 07:03.
4. Codex 2 audits the final claim from raw data. Then MORNING.md, HOC.md, number check script.

**Open doubts**
- The learned letters look like the start font plus faint texture. Shape or texture? Job 122, shuffle0, JPEG and SmolVLM2 answer this.
- Style control has four global knobs, not one set per letter.

**At the end**: `lc/muse_bridge/up.sh stop`, remind Loc to turn off Muse's schedule, commit, then `.night/DONE.json`.
