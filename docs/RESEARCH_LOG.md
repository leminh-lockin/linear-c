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
- E1 so far: 16x16 0.203 (UbuntuSansMono stretch), 8x16 0.444 (CourierNewBold stretch), 8x12 0.962. Knee cell = 16x16. The full job was stopped by hand after 8x12 because the smaller cells are expected above 90%; they are rerun with `--quick` (2 fonts generated instead of 5) to confirm that. The unfinished 8x8 run folder has status "running" and is not used.
- Codex 1 (sol 6.2, high, 1426 reasoning tokens) reviewed E2/E3 before any training: float32 check would not fit on the GPU, resume would crash (numpy float in the optimizer state), the style control could not learn stroke weight, resume could mix settings, E2 could miss a cut deepstack path. All 8 findings fixed.
- Muse bridge works after Loc updated its rules. First job accepted; it found that `cer("")` divides by zero (now a clear error).
- E1 more: 12x16 0.253, 10x16 0.326 (`results/20261228_00*_e1_12x16`, `_e1_10x16`).
- G1 (Codex 2, sol 6.2 high, 17,790 reasoning tokens): CONDITIONAL. Numbers reproduce exactly, no leaks. Conditions and fixes are in the protocol addition of 00:50.
- Literature (Muse, titles checked by script): 2612.35654 "The Pixel Tax" reports an English legibility size of 8.4 px/em for Qwen3-VL-8B and flat thresholds over font weight. More evidence against a large effect of shape.
- Deep font search, 16x16: UbuntuSansMono-300 stretch2 wins on val 100-179 (0.170) but measures 0.216 [0.175, 0.265] on val 200-279; the first font measured 0.203 [0.172, 0.241] on the same pages. The two are not distinguishable; 0.170 was selection luck. 12x16: UbuntuSansMono-500 stretch, 0.278 [0.240, 0.322].
- G2 (Codex 1): FAIL because a STOP during the final validation could lose it, and because the checkpointing logit difference was unexplained. Fix: one schedule function `drive` with a regression test. Rounding: `results/20261228_012402_e2b_16x16`.
- G2 recheck: FAIL again on one point, correctly: the "train without checkpointing" arm of e2b still had checkpointing on in all 52 blocks, so it proves nothing, and the claim that the difference is only rounding is withdrawn. The resume fix is confirmed.
- Decision: training uses no gradient checkpointing and no training mode, one page per backward pass (peak 5.72 GiB, 0.17 s per page in E2). The disputed code path is no longer in the experiment.
- Deviation from NIGHT.md section 8 (one recheck): a second verdict is requested because the design changed. Asked from the other Codex account. No training before it is at least CONDITIONAL.
- G2 on the checkpoint-free design (Codex 2): CONDITIONAL (`docs/agent_reports/G2b_codex.md`). Conditions met: fresh runs with micro 1, batch 4, 8 rows; resume needs identical code, versions and start letters; checkpoints and baselines frozen on validation before test; final result also without runaway pages.
- Gap search: no wider gap beats UbuntuSansMono-300 stretch2 at 16x16; 12x16 stays UbuntuSansMono-500 stretch on the choice pages.
- Learning-rate trials (seed 9, 200 steps, val 300-339): 0.194 -> 0.096 (lr 0.01) and 0.194 -> 0.109 (lr 0.03). First sign of an effect; no controls yet. Main runs queued as jobs 100 to 150.
- E1 small cells (`--quick`): 8x8, 5x8, 4x8 and 4x6 are all at 100% CER, 6x10 at 98.8% (`results/20261228_015704_e1_8x8` to `_021331_e1_4x6`). Below 8x16 no human font is read.
- Seed 0 at 16x16 (`results/20261228_021737_e3_*`): val CER 0.194 -> 0.077 (step 1000). Same-budget style control (`results/20261228_023837_e3_style_*`): 0.194 -> 0.168 (step 500), noisy. Both are validation, 40 pages, best of 12 looks.
- The learned letters look like the start font plus faint texture. Diagnosis on validation only (job 122): change kept only in the strokes, only in the paper around them, and black-and-white letters.
- `lc/plans.py` writes the test plans from the frozen rules; `lc/matched.py` compares cells. Codex 1 reviews the test code before the single test run. Muse searches for earlier work on helpful pixel changes.
- Review of the test code (Codex 1, sol 6.2 high, 1,350 reasoning tokens): real problems found before the test run: a weaker human font could have been the base, the interval ignored the choice between two fonts, partial runs could be scored, and a stopped job was filed as done. Fixed with tests. Not done: a per-letter style control (36x4 values), because it needs new training code and 20 more minutes; listed as a gap.
- Prior work on helpful pixel changes (Muse, 8 arXiv titles checked by script): `docs/agent_reports/muse/unadv/notes.md`. Closest: "Unadversarial Examples" (2012.12235), "Exploring Visual Prompts" (2203.17274), "Poison as Cure" (2501.19164). The idea of helpful perturbations for a frozen model is not new; one reusable bitmap per letter was not found in that search.
- Seed 1: val 0.194 -> 0.071 (step 1100). Changes of seeds 0 and 1 correlate at 0.49.
- Correction: "faint texture" was true at step 200 only. At step 1000 the RMS change is 0.35 of the gray range and texture fills the cell; strokes stay recognizable.
- Validation rehearsal, 16 pages: s0 beats the human font on clean (0.062/0.177), JPEG (0.062/0.183), resize (0.098/0.236), UUID (0.040/0.091); loses on shift4 (0.418/0.133) and English (0.080/0.031).
- Validation diagnosis, 48 pages: human 0.203, learned 0.087, change only in strokes 0.158, only in paper 0.311, learned in black and white 0.951, same values shuffled 1.000, random noise 1.000. The gain needs the exact gray pattern in strokes and paper together.
- The human font itself reads better at shift4 (0.133 against 0.177), at more tokens (85 against 64).
- Validation CER at the chosen checkpoint (40 pages, best of 13 looks): seed 2 0.182 -> 0.076; 12x16 seed 0 0.252 -> 0.146; style lr 0.01 0.194 -> 0.168; shift-trained s20 0.141 -> 0.107 (validated on shifted pages, lowest at the last step, so it may not have finished). No training step was skipped in any main run.
- 04:57: the single 16x16 test run started (`plans/test16.json`, checkpoint hashes inside).
- 06:11 test 16x16 done (`results/20261228_045735_e4_test_16x16`, 120 pages, read once). Clean: human 0.199, seeds 0.075/0.071/0.076, style 0.184, noise and shuffle 1.000. JPEG, resize and UUID keep the gain. Shift by (4,4): human 0.122, seeds 0.41 to 0.54. Shift by (9,6): human 0.139, seeds about 1.00. The learned letters are codes for one alignment with the patch grid.
- Shift-trained s20: small gain on shifted pages (0.106/0.122 and 0.118/0.139, intervals exclude zero), no gain on clean pages, worse on English.
- Not planned, found on test: the human font reads better off the grid (0.122 at shift 4) than on it (0.199), at 85 tokens instead of 64 because of padding. The report also compares the learned letters on clean pages with this stronger number. It is a post-hoc comparison and is labeled so.
- 12x16 test (`results/20261228_061117_e4_test_12x16`): human 0.236, learned 0.142; shift4 0.171/0.150. Matched CER met against the frozen 16x16 baseline (0.199), not against the post-hoc off-grid human number (0.122).
- Final audit (Codex 2): PASS, PROMISING by the literal rule, no disagreement with the stored numbers.
- SmolVLM2: the learned 16x16 letters do not transfer: 0.999/1.000/0.970 against 0.216 for its best human font (CourierNewBold stretch), 60 test pages.

## 2026-12-28, Run 002 (contract: NIGHT-002.md), Phase 0
- Loc writes Vietnamese again and NIGHT-002 asks for it: messages and `reports/MORNING-002.md` in Vietnamese; code, protocol and log stay in English.
- Loc: do not suspend. `.night/KEEP_AWAKE` (the guard's own switch) is set. Deadline 20:59 stays as the work limit.
- No tunnel, inbox or MCP bridge to Muse runs. muse.ai answered a one-line test in the browser. NIGHT-002 does not need it.
- Reproduction: learned seed 0 on 40 old test pages 0.073 (`results/20261228_130303_e4_test_16x16`), Night 001 0.075 on 120. From now on those pages count as validation.
- Thinking 2B @ 33e0ad94c327808ebc7d3bbc97e78e600f1eeecd, 4B @ ebb281ec70b05090aa6165b016eac8ec08e71b17, both Apache-2.0. bitsandbytes 0.51.0 added.
- 4.1, first part (`results/20261228_130540_phase_conditions`, 40 validation pages): on the grid with 64 tokens the human font has CER 0.206; the same pixels on a page with a blank strip (85 tokens) 0.116; moved 4 px as well 0.121. **The gain of the human font comes from blank tokens, not from phase.** Night 001's report said it "reads better off the patch grid"; that explanation was wrong.
- 4.3 (`results/20261228_130642_errors`), bits per visual token from the confusion matrix: human 16x16 15.8 (moved 13.3, because the page has more tokens), learned 16x16 18.6 to 18.8, human 12x16 19.8, learned 12x16 22.6.
- 4.1, rest: 31 columns on the grid (64 tokens, one blank column) already helps the human font: 0.144 against 0.206; moving those 31 columns by 4 px adds nothing (0.144). Learned seed 0: 0.077 on the grid, 0.078 with blank tokens, 0.588 moved 4 px right, **0.047 moved by exactly 16 px and 0.053 by 32 px**. So the learned code belongs to the 16 px patch, not to the 32 px token.
- Loc asked again for Muse: used in a browser side chat for a literature search on blank tokens. Only project text is sent.
- Muse literature on blank tokens (`docs/agent_reports/muse/blank/notes.md`): titles and all quoted numbers checked in the full texts; correct, with two omissions noted. No paper found that shows the blank-strip effect. Rival to cite for human text images: 2510.18279.
- Codex reviews before training (`docs/agent_reports/REV2_codex.md`, `BLANK_codex.md`): 12 code findings, two had to be fixed first (identical `I`/`l` in one start font, no validation at 25%); no leak, no difference in data between L and S. On the blank strip: about half of the human font's gain is two pages that stop running away; on the other 38 pages 16.5% becomes 11.6%, most of all in the last column. So "blank tokens" are not one mechanism yet: a margin at the line ends, changed position embeddings and register-like tokens are all open.
- Human search, first round (`results/20261228_131545_human2`, validation): best H is Lato-Medium on a 256x256 page, 3.1% CER on passages 40 to 99. **Before any training**, 95 ordinary letters in 8x16 cells (MesloLGS) read at 2.4% on passages 16 to 39, where H's candidates read at 1.1 to 1.9%. So on English the human font is already below 5% at a gain of 1.41: the open question is only how much learned shapes add.
- Smoke run S256, seed 9, 40 steps (`results/20261228_132917_t2_S256_s9_n40`): validation CER 94% at the start, 24.5% after 20 steps, 10.9% after 40; 0.77 s per step, 5.2 GiB. 3,000 steps are about 40 minutes. The plan stays: 3,000 steps for every arm, then the direct-vector control.
- Prior measurements of text density (`docs/agent_reports/muse/blank/density.md`): FICO reports 34% CER for this same model on pages of 1,600 text tokens; FocusVTC already ranks 15 fonts by a 5% CER threshold on Qwen3.5-9B. "Small text saves tokens" is not our finding.
