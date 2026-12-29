# Protocol (fixed before the first real run, 2026-12-28)

**Question.** At equal visual-token cost, can a frozen vision-language model read learned letter shapes better than the best human font?

- **Alphabet:** `a-z0-9`, 36 symbols.
- **Page:** 32 columns x 8 rows, 256 random characters, monospaced cells of `w x h` px. Dark text on white, white padding right and below to multiples of 32. All arms share strings, cells and page size.
- **Cost:** image tokens counted in the processor output that the model receives.
- **Density:** characters / visual tokens.
- **CER:** edit distance / reference length on the whole page, free greedy generation (repetition penalty 1.0). All whitespace is removed from reference and output, the same way in every arm. Mean of min(CER, 1). A runaway is an output that reaches the token cap (2x the longest reference in tokens); counted separately.
- **Prompt:** one fixed string for all arms, `lc/vlm.py: PROMPT`. It does not state the number of rows or characters.
- **Splits:** `train`, `val`, `test`, each page seeded by `(split, index)`; `lc/pages.py`. Test runs append a line to `results/test_access.log`. Test runs once per final comparison.
- **Fonts:** at least 25, each in up to three fits (native, stretched to the cell, tall with wide letters squeezed) and two contrast levels. Ranked per cell by teacher-forced loss on validation; the top 5 get real generation on validation; the best CER there is the human baseline.
- **Knee cell:** where the best font's validation CER is nearest 20%, and between 10% and 40%.
- **Primary comparison:** learned glyphs against that font at the knee cell, test set, same visual tokens, images written as 8-bit PNG and read by the official processor.
- **Uncertainty:** 95% paired bootstrap over pages (10,000 resamples). The page is the unit.
- **Sample size:** 120 test pages per arm if time allows, never under 40.

| Verdict | Requires all of |
|---|---|
| `PROMISING` | CER at least 30% lower (relative) than the best human font at the knee; interval excludes zero; all 3 seeds agree in sign; survives an 8-bit PNG round trip; at least 10% fewer pixels per character at matched CER |
| `NEGATIVE` | At equal CER, learned glyphs save under 10% of pixels per character on every cell size trained, and the gradient path passed G2 |
| `INCONCLUSIVE` | Anything else, naming the measurement that would settle it |

## Dated additions
- **2026-12-28 00:20, after E0, before E1** (`results/20261228_001008_e0`).
  1. The ceiling at 16x32 is 2.5% to 4.1% CER for six fonts, not under 2%, and shorter pages (4, 2 rows) do not lower it. Most residual errors are `o/0` and `l/1/i`. The page stays at 8 rows and the alphabet stays. Because learned glyphs could win only by separating these lookalikes, a secondary CER with `o=0` and `l=1=i` merged is reported next to the primary one.
  2. Batch size changes the greedy text of a page (0/8 identical, mean CER 0.391 vs 0.399 for batch 1 and 8) although equal-sized pages need no padding. Every arm therefore uses batch 8 and the same page order.
  3. Validation pages: 0-19 rank fonts by loss, 100-139 choose the best font by generation, 200-279 measure the reported curve, so the curve does not carry the selection bias.
- **2026-12-28 00:25, during E1.** Cells 12x16 and 10x16 are added to the reading curve, because the best font goes from 20% CER at 16x16 to above 40% at 8x16 and a matched-CER comparison needs points in between. Same procedure and pages. They do not replace a listed cell and do not change the rule for the knee.
- **2026-12-28 00:50, conditions of audit G1 (CONDITIONAL), before any training.**
  1. Human baseline at the training cells: a deep search (52 faces including bold and light weights, six fits, two contrasts; loss on val 0-19; generation on val 100-179 for 10 candidates) replaces the first choice of baseline. Pixel fonts now keep their designed spacing.
  2. The output cap is a constant 410 tokens for every page and arm (before: twice the longest reference of the batch, 392 to 410).
  3. Runaways weigh heavily at small cells, so final comparisons also report the result without pages where either arm ran away.
  4. Training cells: 16x16 (knee) and 12x16 as "the next smaller cell", because 12x16 reading like 16x16 would mean 25% fewer pixels.
- **2026-12-28 02:00, before the main training runs.** Frozen now:
  1. Human baseline 16x16: UbuntuSansMono-300, stretch2, plain (lowest CER on val 100-179 over the deep and gap searches, 0.170). Because its fresh measurement (0.216 on val 200-279) is not better than the first choice (UbuntuSansMono stretch plain, 0.203), both go to test and **the better of the two on test counts as the human font**. That favors the human side.
  2. Human baseline 12x16: UbuntuSansMono-500, stretch, plain (0.232 on val 100-179); second human arm TrebuchetMS tall2 plain, same rule.
  3. Training: 1,200 steps, 4 pages of 8 rows per step, Adam, learning rate 0.03 (200-step trials: 0.01 gives val CER 0.096, 0.03 gives 0.109, but 0.03 has the lower training loss at every stage), validation every 100 steps on val 300-339; the lowest validation CER picks the checkpoint.
  4. Seeds 0 and 1 start from the baseline; seed 2 starts from MesloLGS stretch2 plain. 12x16: seed 0 from its baseline. Style control: seed 0, same start, steps, pages and schedule, at both cells.
- **2026-12-28 03:15, before any test page was read** (review of the test code: `docs/agent_reports/REV_E4_codex.md`; seed 0 and style results on validation were known).
  1. The better of the two human fonts on test is the base in every comparison, and the bootstrap repeats that choice in each resample (`lc/final.py`). Secondary scores keep the same font.
  2. New control `shuffle0`: the learned pixel values of seed 0, shuffled within each letter among pixels of equal original gray. Same size and histogram, no pattern. It and `noise0` are read on clean pages only.
  3. Style control: also trained with learning rates 0.01 and 0.003, because 0.03 was tuned on shapes. The lowest validation CER of the three goes to test. To pay for this, the 12x16 style control is dropped; the primary comparison is at 16x16.
  4. The 30% threshold is judged on seed 0; seeds 1 and 2 must agree in sign. Matched CER: learned 12x16 seed 0 against the better human font at 16x16, clean test pages. At 12x16 the checks are clean, shift4, jpeg80.
  5. `shift4` adds padding, so the page costs more tokens (85 instead of 64), equally in all arms.
  6. SmolVLM2: six human fonts are frozen in `lc/plans.py`; batch 4 in both phases.
  7. The cost table (`lc/bill.py`) uses validation pages at batch 1 and never enters the verdict.
- **2026-12-28 03:40, before any test page was read** (after a rehearsal and a diagnosis on validation, `results/20261228_032131_e4_val_16x16`, `results/20261228_032527_e4_val_16x16`).
  1. On validation the learned letters of seed 0 lose to the human font when the page moves by 4 px (0.418 against 0.133) and on English (0.080 against 0.031). At 16x16 every letter fills exactly one 16 px patch, so they may be codes for one alignment.
  2. New secondary arm `s20`: same settings, but trained and validated on pages with a random offset of 1 to 15 px (`lc/e3_shift.py`). New check `shift9x6` for all 16x16 arms. Neither enters the PROMISING rule; both decide how the result may be worded.
  3. The style run with learning rate 0.003 is dropped to pay for this. Style is chosen from 0.03 and 0.01.
  4. The decision table is unchanged. Whatever its outcome, a failure under shift goes in the first lines of the report.

---

# Run 002: letters against signs (fixed 2026-12-28 13:20, before any English page was read)

**Question.** With the same 64 visual tokens, which carries English best into a frozen Qwen3-VL-2B-Instruct: small human letters, small learned letters, or fewer, larger learned signs of one or more letters? Does the winner cost fewer tokens than plain text?

- **Text:** arXiv abstracts by first submission date in 2026 (`lc/arxiv.py`): train January to October (18,123), validation November (1,804), test December (1,768). Printable ASCII, single spaces, at least 700 characters. Abstracts found in a later split are removed from the earlier one.
- **Signs** (`lc/signs.py`): the 95 printable ASCII characters plus merges of the most frequent neighbours in training text, inside one word; a leading space belongs to its word. `data/signs_256.json` sha 3ab33167c850, `data/signs_512.json` sha a326d0f7e80d.
- **Passage:** the start of an abstract, cut at a word end, at most 256 signs of the 256 set and at most 512 characters, so that every arm can hold it. Unused cells stay white. S512 reads its own, longer passages (same starts), because on the shared passages it would only leave cells empty; its CER is therefore not paired with the other arms.
- **Page:** 64 visual tokens for every arm, 512 x 128 px for L and S. L: 95 letters in 8 x 16 px cells. S: 16 x 16 px cells. H: any face, size, letter width, line distance, wrapping, darkness, blank strip and page shape (512 x 128, 256 x 256, 1024 x 64) at 64 tokens, chosen on validation (`lc/human2.py`).
- **Target:** the plain text. One prompt for all arms (`lc/read2.py: PROMPT`).
- **CER:** edit distance / reference length after collapsing white space to single spaces, capped at 1 per page, greedy generation, cap 410 tokens, batch 8, 8-bit PNG through the official processor. Secondary: without any spaces, because a line break inside a word is not a reading error.
- **Validation pages:** H is chosen on passages 0 to 99, checkpoints on 100 to 139, fresh validation numbers on 200 and up. **Test:** passages 0 to 119, read once.
- **Uncertainty:** 95% paired bootstrap over pages, 10,000 draws. **Gain:** mean plain-text tokens of the passage / 64.
- **Floors:** a blank page, and the page of another passage. **Capacity check:** pages of uniformly random signs. For S the 65,536-entry confusion matrix cannot be estimated from 30,000 signs, so bits per token use the Fano bound from the share of signs read exactly; for L the confusion matrix is used as well.
- **Training** (`lc/train2.py`): one bitmap per sign, 8-bit straight-through, jitter as in Night 001, Adam, learning rate 0.03 for L and S alike (no tuning for either), 4 pages per step, 70% passages and 30% random signs, same steps for L and S, checkpoint = lowest validation CER.
- **Order:** S256 seed 0, L seed 0, S256 seed 1, L seed 1, S512 seed 0.
- **Early check** at 25% of the steps: if S256 is above 60% CER and its loss is flat, grow the set from V = 128 instead.

| Verdict | Requires |
|---|---|
| `SIGNS WIN` | S256 has gain of at least 1.5 and CER of at most 5%, and beats both H and L with intervals that exclude zero, in both seeds. S512 is exploratory |
| `LETTERS SUFFICE` | L has CER of at most 5% with gain above 1, and is as good as or better than the signs |
| `STOP COMPRESSION` | No learned arm reaches CER of at most 5% with gain above 1 |
| `INCONCLUSIVE` | Anything else, naming the measurement that would settle it |

**Known before training, from token counts alone.** On 300 validation passages the 256 set holds 1.87 letters per sign and 474.5 characters per page, which is 90.3 text tokens: a gain of **1.41**, below the 1.5 that `SIGNS WIN` requires. That verdict is therefore out of reach on this text whatever the CER. The threshold is not moved. The passages are technical English, which this tokenizer packs well (5.24 characters per token). S512 has a gain of 1.76. Because all arms share the passage, H and L have the same gain of 1.41.
- **2026-12-28 13:25, addition before any English page was generated.** (1) Arm H gets a second search round with letter spacing and baselines on whole pixels (`lc/human3.py`, ideas of the Kiro review); the final choice is by CER on validation passages 40 to 99 over both rounds. (2) New arm **H512**: the best human setting on the longer S512 passages, chosen the same way. S512 is compared with it, paired.
- **2026-12-28 13:26, after a code review by Codex, before training.** (1) Validation every 250 steps instead of 300, for every arm, so that the early check falls on step 750. (2) A start font in which two signs look the same is skipped (Inter draws `I` and `l` alike). (3) Arm H also tries breaking lines inside words; lines are no longer cut at the top or left edge. (4) Capacity check: source entropy counts only the signs allowed at each place, and the same calculation is run on answers from other pages, because the alignment alone invents some bits; that floor is reported beside each number. (5) "As good as or better" in `LETTERS SUFFICE` means a mean CER not above the signs' in either seed. (6) The clean test refuses to run twice or with a missing arm.
- **Known difference between L and S.** Both use the same share of random pages, but a random page has 512 characters (393 answer tokens) for L and 515 characters (226 tokens) for S256, and S starts its 36 letters and digits from Night 001's learned shapes, as the contract asks. This favours S if anything.
- **2026-12-28 13:57, addition before the test (idea of Muse's review).** New check `words` in the stage `other`: the test passages with their words in random order, for H and seed 0 of L and S256. It is as dense as the passage but gives the language model little to guess from. Secondary; it does not enter the verdict.
- **2026-12-28 14:08, after audit 1 (`docs/agent_reports/AUDIT_1_codex.md`), before training.** (1) Capacity pages are drawn from the sign numbers; before, decoding and encoding again changed the signs. (2) Alignment-based bits stay a diagnostic, always shown beside the value that unrelated answers get. (3) The clean test reserves itself once, needs passages 0 to 119 and all arms (only S512 may be missing) and accepts only complete 3,000-step runs of the same code. (4) CER at the 5% line and ties are compared after rounding to 12 digits. (5) S256 stops by itself at step 750 if its validation CER is above 60%. (6) Last round for arm H (`lc/human4.py`): the audit's six settings and finalists that duplicates had pushed out, on validation passages 40 to 99.
- **2026-12-28 15:36, addition before the test (after S256 seed 0's validation at step 750; no test page read).** Secondary measures, which do not enter the verdict: the median CER, and the share of pages with CER above 50% ("lost pages": the model describes the page, loops or loses its place). Reason: at step 500 of S256 seed 0 the model answered all 40 validation pages with "The passage of English text is shown in the image." (CER 91%), and at step 750 two pages of 40 carry most of the mean. The mean stays the primary measure. The §5.4 control (direct vectors) runs only if more than 90 minutes remain after the test stages, as the contract says.
- **2026-12-28 16:59, change before the test (no test page read), because training fails at learning rate 0.03.** S256 seed 0 lost the ability to be read at step 426 and recovered by step 700; L seed 0 lost it at step 938 and never recovered (training loss 0.02 to 0.75 within ten steps, all 40 validation pages answered with one stock sentence from step 1000 to 3000). An L arm that fails for this reason would not answer the question. So the learning rate becomes a choice made on validation, with the same two tries for L and S:
  1. Seed 0 is trained again for each arm with learning rate 0.01, 2,400 steps, validation every 200 (13 looks, as before).
  2. For each arm the learning rate with the lower best validation CER of seed 0 is used. That run is the arm's seed 0. Seed 1 is trained with the arm's chosen setting (0.01 with 2,400 steps, or 0.03 with 3,000).
  3. All runs, also the ones not chosen, are reported. The decision table does not move.
  4. S512 is cut, the first thing the contract allows to cut. S256 seed 1 at 0.03 was stopped after 90 seconds.
- **2026-12-28 20:01, time limit lifted by Loc** ("no hurry, do it well"). The clean test and its verdict are final. The remaining stages run in the planned order (capacity, robust, other, bill), then a repeat of the blank-token finding on fresh validation pages with the second human font (`lc.blank 60 parts 300 1`), then the §5.4 control (`lc.direct`, S256 seed 0, validation only), because more than 90 minutes now remain. After the guard ends at 20:59 the queue is started again without it; the machine stays awake (NIGHT-002 section 2). S512 stays cut: it could not enter the clean test any more.
  Expectation for the repeat, written before it runs: in "bottom_from_another" the share of wrong letters equal to the donor's is at least 10% in rows 2 and 8 and at least three times that of the page not involved. Otherwise the finding is not repeated.
