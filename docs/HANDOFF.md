# Handoff (updated 2026-12-28 06:50)

**Verdict: PROMISING by the frozen rule, with a serious limit.** See `reports/MORNING.md`.

**Verified** (test sets read once; Codex 2 recomputed them: `docs/agent_reports/AUDIT3_codex.md`)
- 16x16 `results/20261228_045735_e4_test_16x16`: human 19.9%, learned 7.5 / 7.1 / 7.6%. Moved by (4,4): 12.2% against 41 to 54%. Moved by (9,6): 13.9% against about 100%.
- 12x16 `results/20261228_061117_e4_test_12x16`: human 23.6%, learned 14.2%; moved by (4,4) 17.1% against 15.0%.
- Matched CER: learned 12x16 14.2% against human 16x16 19.9%, 25% fewer pixels. It does not beat the human font off the grid (12.2%, post hoc, more padding tokens).
- Trained on moved pages (s20): 10.6 against 12.2% and 11.8 against 13.9% on moved pages; no gain on the normal layout.
- Cost table `results/20261228_062922_bill_16x16`. Second model `results/20261228_063522_e5_smolvlm2_16x16`: human 21.6%, learned 97 to 100%.

**Rebuild the reports**: edit `reports/src/*.md`, then `.venv/bin/python -m lc.report` (fills every number from raw pages.jsonl). Figures: `lc.plot_curve`, `lc.picture`.

**Next action**: train longer on moved pages (command at the end of `reports/MORNING.md`).

**Open doubts**
- Is anything left of the gain for a reader that never sees aligned letters? s20 stopped while still improving.
- 12x16 has one seed. The style control has four global settings, not four per letter.
- Why does the human font read worse when it sits exactly on the patch grid?
- The test pages 0 to 119 have now been seen. A new claim needs new test pages.

**Other machines and accounts**: the Muse connection is closed with `lc/muse_bridge/up.sh stop`; Loc must turn off the schedule `muse-inbox-worker`.
