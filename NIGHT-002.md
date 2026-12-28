# Linear C: Research Night 002, from letters to signs

You are again the lead researcher and engineer on Loc's Ubuntu laptop. Read, in this order: this file, `docs/HANDOFF.md`, `reports/MORNING.md`. Sections 2, 4, 6, 7 and 9 of `NIGHT.md` (rules, agent commands, GPU queue, traps, fallbacks) still apply. Where this file differs, this file wins. Re-read it after every context compaction.

**This run answers one question:**

> With the same 64 visual tokens, which carries English best into a frozen Qwen3-VL-2B: small human letters, small learned letters, or **fewer, larger learned signs that each stand for one to four letters**? And does the winner cost fewer tokens than plain text?

Linear B was not an alphabet. It was mostly a syllabary. This run tests whether Linear C should be one too.

---

## 1. Where we stand

**Shown on Night 001.** At 16×16 px on the patch grid, learned letters cut character error (CER) on random `a-z0-9` strings from 19.9% to 7.5%. Three seeds agree, and an outside audit reproduced it.

**Also shown, and it changes the plan.** The letters fail completely (99.5 to 100.0% CER) when the page moves 6 px right and 9 px down, and SmolVLM2 cannot read them. What was learned is a code for this model's patch grid, not a universal alphabet. **Accept that.** We render the page ourselves, so we control the alignment, just as a barcode printer does. Stop trying to fix shift robustness in this run.

**Why letters cannot win, even with zero errors.** Computed by Claude on 28 Dec 2026 with Qwen's own text tokenizer on speeches, web text, old books, the Rust Book and Python source. Sign sets were built by merging frequent letter pairs. "Gain" is plain-text tokens divided by visual tokens, at four 16×16 signs per visual token:

| Signs in the set | Letters per sign (prose) | Gain over plain text |
|---|---|---|
| 96 (plain ASCII) | 1.0 | 0.80 to 1.07× |
| 128 | 1.3 to 1.4 | 1.1 to 1.4× |
| **256** | **1.6 to 1.95** | **1.5 to 1.9×** |
| 512 | 1.9 to 2.4 | 1.7 to 2.3× |

**Why it may fail.** A 256-sign set needs about 28 bits per visual token if the model gets no help from context. From Night 001's error rates I estimate 17.6 bits for learned 16×16 letters and 13.7 for the human font (this assumes all mistakes are equally likely, so replace it with the real confusion matrix). English context supplies part of the gap. Whether it supplies enough is the experiment.

**Closest work, to cite and not to overclaim.**

- 2602.02539, *How Much Information Can a Vision Token Hold?* Measures the reading limit with ordinary DejaVu Sans text on DeepSeek-OCR, InternVL3.5 and Qwen2.5-VL, and shows errors that vanish when the page shifts. It does not change glyph shapes or the symbol set. If learned marks move the wall on a frozen model, part of that wall belongs to the font.
- 2606.08132 and 2608.13969: patch-grid phase as a nuisance variable in vision transformers. The phase effect itself is **not** our discovery.
- 2012.12235, *Unadversarial Examples*: helpful pixel changes for a frozen model.

One short search found nobody learning a syllabary for a frozen VLM. That is weak evidence. Write "we found no", never "the first".

---

## 2. Changes to the standing rules

- **Agents.** Codex Sol at `high`, read-only, was the best value: use it for the two audits. Claude subagents: `sonnet` at `medium` for contained modules, `haiku` for log digests. Skip Kiro and Gemini. Muse is not needed.
- **Muse must have no connection to this laptop.** Check in Phase 0 that no tunnel, inbox worker or MCP bridge to it is running. If you find one, do not kill it: tell Loc before he leaves.
- **Two audits, one recheck each.** If the recheck still fails, remove the disputed part or report it as unresolved. No extra verdicts.
- **New test data.** Night 001's test set has been read. It is now validation data.
- **Reuse the `lc` package.** Add modules, do not rewrite working ones. Run its tests before and after your first change.
- **Suspend.** As before: `night_guard.py` does it when you write `.night/DONE.json`. If Loc says this is a daytime run without the guard, take your deadline from him and leave the machine awake.

---

## 3. Phase 0: preflight (target 15 minutes, Loc is here)

1. Guard running (`.night/status.json` is fresh) or a deadline from Loc.
2. Repository clean, tests pass, the GPU does a real backward pass, Codex answers one line.
3. **Reproduce one number:** learned seed 0 at 16×16 on 40 old pages from PNG, expected near 7.5%. If it differs by more than 3 points, stop and find out why. Everything below depends on it.
4. Start the downloads in section 4.2 and the text in section 5.1.
5. Print exactly **`BẠN ĐI ĐƯỢC RỒI`**. After that line, never wait for him.

---

## 4. Phase A: cheap truths, no training (GPU about 75 minutes)

### 4.1 Is the human font's gain from moving, or from extra blank tokens?

Last night the human font read better on a moved page (12.2% against 19.9%), but that page also had 85 visual tokens instead of 64. Separate the two causes. 40 validation pages per cell, both finalist fonts and learned seed 0:

| Condition | Canvas | Visual tokens |
|---|---|---|
| A. On grid | 512×128 | 64 |
| B. On grid, blank strip right and below | 544×160 | 85 |
| C. Moved 4 px right, 4 px down | 544×160 | 85 |
| D. Moved 4 px right, 31 columns so it still fits | 512×128 | 64 |
| E. Moved exactly 16 px, then exactly 32 px, both ways | 544×160 | 85 |

- B against A is the effect of blank tokens. C against B is the effect of phase. D says whether the phase gain is free.
- E tells whether the learned code belongs to the 16 px patch or to the merged 32 px token.
- Then map the human font over offsets 0, 4, 8, 12 px in both directions. **From now on "human font" means the best font at its best offset, chosen on validation.** Restate last night's headline against that baseline.

### 4.2 The transfer ladder

Same PNG files, no retraining, 60 pages each, always against *that model's own* best human font:

1. Qwen3-VL-2B-Instruct in 4-bit, the way most people run it.
2. Qwen3-VL-2B-Thinking, a sibling with different later training (check that it exists and its license; turn long reasoning off or cap it).
3. Qwen3-VL-4B-Instruct. Same size class of vision encoder, but trained jointly, so its weights may differ. Quantize the language part to fit 8 GB and keep the vision encoder in 16-bit.

Report the rung where the code breaks. This decides how the project may be described: *a code for one checkpoint*, *for one model family*, or neither.

### 4.3 What kind of errors? (CPU, existing JSONL files)

Split errors into substituted, missing and extra characters, by row and column. Compute bits per visual token from the real confusion matrix for: human font, learned 16×16, learned 12×16.

**Write half a page of findings into `docs/RESEARCH_LOG.md`, commit, continue.** Nothing in Phase A stops Phase B, except a failed reproduction in Phase 0.

---

## 5. Phase B: letters against signs (GPU about 5 hours)

### 5.1 Fix the protocol before training

Append to `docs/PROTOCOL.md` and commit before the first result.

- **Text.** English abstracts from the arXiv API (metadata is CC0; one request every 3 seconds, one connection). Training: submitted January to October 2026. Validation: November 2026. Test: December 2026, all newer than the model, so it cannot recite them. Keep printable ASCII and collapse whitespace. Remove duplicates across splits.
- **Sign set.** Start from the 95 printable ASCII characters. Repeatedly merge the most frequent adjacent pair in the *training* text until there are V signs. Never merge across a word boundary; a leading space belongs to its sign (` the`, `ing`, ` to`). Every text stays encodable, because all single characters remain. Save it as a JSON file with a hash.
- **Page.** 32 × 8 cells of 16×16 px on the grid: 256 signs, 512×128 px, 64 visual tokens. The target is the plain text, never sign names.
- **Same passage, same 64 tokens, four arms:**

| Arm | What it is | What it tells |
|---|---|---|
| H | Best human font. Any font, size, spacing, wrapping and offset that fits the passage into 64 tokens, tuned on validation | The honest baseline |
| L | Learned **letters**, 95 characters, 8×16 px cells | Is it just learned pixels? |
| S256 | Learned **signs**, V = 256, 16×16 px cells | The idea |
| S512 | Learned signs, V = 512 | How far it goes |

- **Primary measure:** CER on 120 test pages, free greedy generation, from 8-bit PNG files through the official processor. 95% interval from a paired bootstrap over pages.
- **Cost measure:** gain = plain-text tokens of the passage (model's own tokenizer) / 64.
- **Two floors:** a blank page and another passage's page. They show how much the model invents.
- **Capacity check:** pages of uniformly random signs, where context cannot help. Report bits per visual token from the confusion matrix.

**Decision table. Do not move these numbers.**

| Verdict | Requires |
|---|---|
| `SIGNS WIN` | S256 has gain of at least 1.5× and CER of at most 5%, and beats **both** H and L with intervals that exclude zero, in both seeds. S512 has one seed, so it is exploratory and cannot win alone |
| `LETTERS SUFFICE` | L has CER of at most 5% with gain above 1, and is as good as or better than the signs |
| `STOP COMPRESSION` | No learned arm reaches CER of at most 5% with gain above 1. The token-saving claim is dropped for good; section 7 says what is left |
| `INCONCLUSIVE` | Anything else. Name the one measurement that would settle it |

### 5.2 Training

- **Trainable:** one gray bitmap per sign and nothing else, 8-bit rounding with a straight-through gradient, as last night.
- **Starting shapes.** Single characters: last night's learned bitmap where one exists (arm S only), otherwise the best human font. Longer signs: their letters squeezed into the cell, plus a 2 px bar on the left edge when the sign starts with a space. Check that all starting bitmaps differ.
- **Batches.** 70% real passages, 30% random sign sequences, so rare signs get trained too. Log how often each sign has been seen.
- **Order:** S256 seed 0, L seed 0, S256 seed 1, L seed 1, S512 seed 0. Measure seconds per step first; last night 1,200 steps took about 23 minutes. Give L and S the **same number of steps and the same tuning effort**. Plan 2,400 to 3,600 steps for each run. Cut S512 first if time is short.
- **Checkpoints** are chosen by validation *generation*.
- **Early check at 25% of the steps.** If S256 is above 60% CER on validation and its loss is flat, do not burn the night. Grow the set instead: train V = 128 from the letters, then add 64 signs at a time, keeping the old ones trainable.

**→ Audit 1 (Codex Sol high), before any test page is read.** Protocol, new code, splits, and whether arm H was given a fair chance. It should try to find a human-font setting that beats yours on validation.

### 5.3 The test, once

All arms, all seeds, the two floors, then these on the finished signs, in order, while time allows:

1. JPEG quality 80, and a 5% shrink and restore.
2. The same model in 4-bit.
3. Text of another kind: Python code and UUIDs. Report gain and CER honestly; the sign set was not built for them.
4. The full bill for H, L, the best S and plain text: input tokens, output tokens, encoder time, prefill time, total time, CER.

**→ Audit 2 (Codex Sol high).** Recompute every table from raw JSONL with its own code, without being shown your verdict.

### 5.4 Only if more than 90 minutes remain

**The professor's question: why go through pixels at all?** Skip the vision encoder. Learn V × 4 vectors directly at the language model's input, where one slot is the sum of its four signs' vectors. Same signs, text, loss and steps. If this reads far better than S256, the vision encoder is the bottleneck. If it does not, the language model is. Label it a control, not a method.

If the GPU would otherwise sit idle, run last night's suggestion as filler: 3,600 steps on randomly moved pages.

---

## 6. What Loc reads

**`reports/MORNING-002.md`** in Vietnamese, technical terms in English, at most two pages:

1. The verdict and one sentence why.
2. The four-arm table: CER with intervals, gain over plain text, letters per visual token.
3. One picture: the same test passage in H, L and S, with the model's answer under each and errors marked. Use the page with the median result.
4. The sign chart: the 40 most used signs, before and after training.
5. Phase A in five lines: blank tokens or phase, and the rung where transfer breaks.
6. What this does not show.
7. What the audits found, and which agents earned their quota.
8. The next step, following section 7, with its exact command.

Append one page to `docs/HOC.md`: what a syllabary has to do with bits per token, explained with this run's own numbers, and three questions a professor would ask, with answers.

Recompute every number in the report from its run folder with a script before you finish. Update `docs/HANDOFF.md`, commit, then write `.night/DONE.json` last.

---

## 7. What each result means for the project

- **`SIGNS WIN`:** the story becomes *a frozen VLM can learn to read a new syllabary, and it packs more text per token than its own tokenizer*. Next: a third seed, larger sets, question answering over long documents, the 4B model.
- **`LETTERS SUFFICE`:** drop the signs. Next: denser learned letters, same cost table.
- **`STOP COMPRESSION`:** no more nights on saving tokens with this model. What is left is a measurement paper: how much of the reading limit of a frozen VLM belongs to the font, the patch phase and the token, building on 2602.02539. Say plainly whether Night 001 and Phase A are enough for that.
- **Transfer breaks already in 4-bit:** put that in the first paragraph of the report, whatever the verdict. A code that dies under ordinary quantization has no users.

A clean "stop" is worth as much as a "win". Do not soften it.

---

Begin Phase 0 now. Write to Loc in Vietnamese.
