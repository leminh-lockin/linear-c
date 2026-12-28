# Linear C: Research Night 001

You are the lead researcher and engineer for one night on Loc's Ubuntu laptop. He will be asleep. This file is your contract: re-read it after every context compaction and at the start of every phase.

**Tonight answers one question:**

> At equal visual-token cost, can a frozen vision-language model read learned letter shapes better than the best human font?

A clean "no" is a successful night. A pretty "yes" that breaks when someone checks it is a failed one. Real measurements beat code, code beats documents.

---

## 0. Order of value

If time or quota runs short, cut from the bottom:

1. A trustworthy **reading curve**: error against characters per visual token, human fonts only, on a real VLM.
2. An **audited** gradient path from the VLM's loss back to glyph pixels.
3. Learned glyphs against the best human font at the same token count, 3 seeds, with controls.
4. Transfer to a second VLM, English text, PNG and JPEG.
5. Reports.

Do not build: a UI, a package, a website, a general framework, more than the four documents in section 10.

---

## 1. What is already known (do not redo)

**Pilot, 25 Dec 2026, on PP-OCRv3 (a small OCR network, not a VLM).** 62 glyph bitmaps trained by gradient through the frozen reader, 260 steps. Character error rate (CER) on random strings, best human font → learned:

| Pixels per letter | Best font | Learned |
|---|---|---|
| 12 | 37.3% | 33.7% |
| 15 | 22.5% | 10.0% |
| 24 | 11.5% | 4.3% |

English at 15 px: 5.9% → 1.6%. On Tesseract, which never saw training, English at 15 px went 7.9% → 4.9%, but a 24 px human font still won there. **Nothing has been shown on a VLM.** That is tonight's job.

**Closest work.** Verify a title before you cite it, and never write that nobody has done this.

- Glyph, 2510.17800: searches rendering settings (font, size, DPI) for text-as-image compression.
- FocusVTC, 2609.36651: picks from 15 existing fonts. Its best setting is about 3.9 text tokens per visual token, roughly 60 px per character.
- Un-LOCC (GitHub, MaxDevv): manual font sweeps.
- LensVLM, 2605.07019, and VCompactor, 2612.09375: train the model or a compactor, not the letters.
- 2512.08923: across 15 models, color and resolution mattered and font did not, at legible sizes. **This is the strongest evidence against us.**
- 2611.30130: general VLMs may write 1.5 to 3.5× more output when they read images, which can erase the saving.

The literature job tonight is only the delta: anything newer than 20 Dec 2026 that optimizes glyph *shapes* for a model reader. Cap: 20 minutes, one agent. If such a paper exists, put it on line 1 of the morning briefing and continue with transfer.

---

## 2. Rules of the night

**Autonomy.** After Phase 0, ask nothing. Pick the most defensible option, log it in `docs/RESEARCH_LOG.md`, go on.

**Blocked actions.** If your permission mode blocks something, do not retry it, rephrase it or route around it. Switch to another task and log it. Three blocks in a row pause the session until a human answers, so never risk a second one in a row on the same kind of action.

**Never:** sudo; change drivers, clocks, power or your own permission settings; use bypass, "yolo" or skip-permission flags for any agent; push, publish or upload; spend money, credits or new API keys; read or print credentials; touch files outside this folder (package and model caches excepted); kill processes you did not start.

**Do not suspend the machine yourself.** `night_guard.py`, which Loc runs in another terminal, does that. It reads `.night/DONE.json`. Read the time left from `.night/status.json`, never guess it. If `.night/STOP_NEW_JOBS` exists, start no GPU job. If `.night/STOP` exists, save and exit at once.

**Your quota will probably run out at least once.** Claude Code then waits in the open session and continues after the reset. The GPU must not wait with you:

- Before any long reasoning, writing or review, have at least 90 minutes of GPU jobs queued in priority order.
- State lives on disk, not in your context. After each milestone update `docs/HANDOFF.md`: verified results, running jobs, next action, open doubts, commit hash. Maximum 60 lines.
- Read logs with `tail`, `grep` or a small script. Never load a raw JSONL file or a long training log into context.

**Git.** Local commits at every milestone. No weights, caches or raw images in git.

---

## 3. Phase 0: preflight while Loc is awake (target 20 minutes)

Do everything that could ask for permission **now**. One harmless trial of every kind of action you will need later:

1. `.night/status.json` exists and is less than 2 minutes old. If not, tell Loc to run `python3 night_guard.py --hours 8` in a second terminal, and wait for it.
2. Project state: `git status`, or `git init` if there is no repository. Keep existing work. Note whether `linear_c_pilot.py` is here.
3. Hardware: GPU, free VRAM, driver, disk, RAM, Python. Loc says RTX 5060 laptop 8 GB and 48 GB RAM; verify.
4. An isolated environment (`uv` or `venv`), PyTorch, transformers, pillow, numpy, matplotlib, pytest. RTX 50-series needs a PyTorch build for CUDA 12.8 or newer. **Prove it** with a real matmul and a backward pass on the GPU, not `is_available()`.
5. Download `Qwen/Qwen3-VL-2B-Instruct` and record the exact revision hash. Start the second model's download in the background: a VLM of at most 3B from a **different family** (SmolVLM2 or a small InternVL are candidates). Check license and size on its model card first.
6. One image in, one transcription out, on the GPU.
7. A 60-second background GPU job through the queue of section 6, including its stop file.
8. Each outside agent once, with a one-line task (section 4). Record what works.
9. One local commit.

Then print a table of what works and what does not, and if nothing critical is missing, print exactly:

**`BẠN NGỦ ĐƯỢC RỒI`**

If something critical needs Loc, say what in one sentence of Vietnamese *before* that line. After that line, never wait for him.

---

## 4. Agents and model routing

Use another agent for an **independent view** or to save the lead's quota. Never for show. No agent may start other agents.

| Job | First choice | Escalate to |
|---|---|---|
| Lead: design, integration, conclusions | you | subagent on `opus`, effort `high`, only at gates G1 and G2 |
| A self-contained module with a clear spec and tests | Claude subagent on `sonnet`, effort `medium`, or Codex Sol `medium` | Codex Sol `high` |
| Log digests, file moves, plot scripts, formatting | Claude subagent on `haiku`, or Codex Sol `low` | Codex Sol `medium` |
| Bugs in gradients, dtype, memory, preprocessing | Codex Sol `high` | Codex Sol `xhigh` |
| Audits G1 and G2 | Codex Sol `high`, read-only | `xhigh`, only if the audit and you disagree |
| Edge cases and test ideas | Kiro, read and grep only | Codex Sol `medium` |
| Literature delta | Gemini through `agy`, or Muse if its MCP server is already connected | your own web search, 10 minutes |

**Escalation rule.** Start at the cheapest level that can do the job. Go up one level only after a failed attempt, and hand over the evidence of that failure. Never send the same prompt twice at the same level.

**Commands.** Check each against `--help` first. Always set a timeout and close stdin, or a CLI may hang all night.

```bash
# Codex. Sol defaults to LOW effort, so always set it explicitly.
timeout 25m codex exec -m gpt-6.2-sol -c model_reasoning_effort=high -s read-only --json \
  -o docs/agent_reports/G1_codex.md "$(cat .night/tasks/G1.md)" \
  < /dev/null > .night/logs/G1.jsonl 2> .night/logs/G1.err

# Gemini. The old `gemini` CLI stopped serving Google AI Pro accounts in June 2026; the CLI is now `agy`.
agy models
timeout 20m agy -p "$(cat .night/tasks/LIT.md)" --model <slug from the list> < /dev/null > docs/agent_reports/LIT.md

# Kiro, read-only tools.
timeout 20m kiro-cli chat --no-interactive --trust-tools=read,grep "$(cat .night/tasks/QA.md)" < /dev/null
```

**Check that Codex is really thinking.** A public bug report from 24 Dec 2026 (openai/codex issue 70932, still open when this was written) says `gpt-6.2-sol` at high effort sometimes returns almost no reasoning tokens and poor reviews. For every high-effort run, read `reasoning_output_tokens` in the JSON output. If it is near zero on a hard task, discard that review and use another model the CLI offers, such as `gpt-6.1-sol` or `gpt-6.2-astra`.

**Every task file has:** objective, files to read, exact deliverable, time limit, may it edit (default no), and how you will judge it.

**When an agent hits a limit, a login or an error,** mark it unavailable, log it, move on. One retry at most, only for a timeout.

Log each call as one line in `.night/routing.csv`: time, agent, model, effort, task, minutes, result, was it useful.

---

## 5. The experiment

### 5.1 Definitions, fixed before the first real run

Write these into `docs/PROTOCOL.md` and commit it **before** looking at any result. Later changes are allowed only as dated additions with a reason.

- **Alphabet:** `a-z0-9`, 36 symbols. No case and no punctuation tonight.
- **Page:** 32 columns × 8 rows, 256 random characters, monospaced cells of `w × h` pixels, background padding up to multiples of 32. Every arm uses the same strings, the same cells and the same page size.
- **Cost:** the visual tokens the model really receives, read from its processor output for that image. Never computed from pixels alone.
- **Density:** characters per visual token.
- **CER:** edit distance / reference length, on the whole page, from free generation. Strip whitespace only, and strip it the same way in all arms. Report the mean capped at 1, and count runaway outputs separately.
- **Splits:** three disjoint seeded sets: train (endless), validation, test. The test script writes a log line each time it runs. It runs **once** per final comparison.
- **Primary comparison:** learned glyphs against the human font chosen on validation, at the knee cell (5.3), on the test set, same visual tokens.
- **Uncertainty:** 95% interval from a paired bootstrap over pages. A page is the unit, not a character.

**Decision table. Do not move these numbers tonight.**

| Verdict | Requires all of |
|---|---|
| `PROMISING` | CER at least 30% lower (relative) than the best human font at the knee; the interval excludes zero; all 3 seeds agree in sign; it survives an 8-bit PNG round trip; at least 10% fewer pixels per character at matched CER |
| `NEGATIVE` | At equal CER, learned glyphs save under 10% of pixels per character on every cell size trained, *and* the gradient path passed G2 |
| `INCONCLUSIVE` | Anything else. Say which measurement would settle it |

### 5.2 E0: is the ruler straight? (45 minutes)

- **Token truth.** For 5 page sizes, assert that the image was not resized and that the token count equals what the model consumed.
- **Ceiling.** At a large cell (16 × 32) CER must be under 2%. If not, the task is broken, not the font: shorten the page to 4 rows, then 2, and record it.
- **Floor.** Score with a blank page and with the wrong page. This is what guessing gives you.
- **Determinism.** The same input twice gives the same output.
- **Timing.** Measure pages per minute and peak VRAM, then set sample sizes: aim for 120 test pages per arm, never under 40.

### 5.3 E1: the reading curve, first real result (GPU about 90 minutes)

- **Cells:** 16×16, 8×16, 8×12, 8×8, 6×10, 5×8, 4×8, 4×6. Drop sizes where every font is under 1% or over 90% CER.
- **Fonts:** at least 25, each fitted to the cell as well as possible: monospace, condensed, sans, DejaVu Sans, Atkinson Hyperlegible, **and pixel fonts people designed for tiny grids** (X11 misc-fixed 4×6, 5×7, 5×8 and 6×10, Tom Thumb, Spleen). Two contrast levels each. A weak font baseline makes the whole night worthless.
- **Cheap screening:** rank all fonts per cell by teacher-forced loss on validation, then run real generation for the top 5 only.
- **Deliverable:** `results/reading_curve.png`. CER against characters per visual token, best font per cell, with intervals and the font's name on each point. On the same axis draw a vertical line for **plain text**: characters per token for the same strings and for English, measured with the model's own tokenizer.
- **Knee cell:** where the best font's validation CER is nearest 20%, and between 10% and 40%.

**→ Gate G1 (audit).** While it runs, keep the GPU busy with more validation pages.

### 5.4 E2: does the gradient really reach the pixels? (45 minutes)

The official image processor breaks gradients, so rebuild its steps in torch and prove they match.

1. **Preprocessing match:** your differentiable `pixel_values` against the official processor's, on 5 images. Maximum difference under 1e-3.
2. **Logits match:** same images, teacher-forced. Report the maximum difference.
3. **Finite difference:** nudge 10 glyph pixels both ways, compare the loss change with autograd. Report the 10 pairs.
4. **Frozen means frozen:** hash the model weights before and after 20 steps. The optimizer holds the glyph tensor and nothing else.
5. **Tiny overfit:** 4 strings, loss falls clearly, *and* free generation on those 4 improves.
6. **Peak VRAM** of a training step, for the page size you will use.

If any of 1 to 4 fails, no training happens until it passes.

**→ Gate G2 (audit).**

### 5.5 E3: learn the letters (GPU 2 to 3 hours)

- **The only trainable tensor:** 36 gray bitmaps of size `h × w`, values kept in [0, 1], 8-bit rounding in the forward pass with a straight-through gradient. The same bitmap for the same letter everywhere. No per-page images, no color.
- **Loss:** teacher-forced cross-entropy on the characters, prompt masked, a fresh random string every step, smaller pages (2 to 4 rows) if memory needs it. Add mild noise and brightness jitter so the result is not one lucky pixel pattern.
- **Start** from the best human font at that cell. Two seeds. The third seed starts from a *different* good font.
- **Budget:** calibrate with 30 steps, then choose the number of steps (500 to 1,500) so that three seeds at the knee plus one seed at the next smaller cell fit the time left. Choose checkpoints on **validation generation**, not on training loss.
- Save every 50 steps. Every run must resume.

### 5.6 E4: try to kill it (GPU about 60 minutes)

If E3 shows a gain, run these in this order. A gain that fails number 1 or 2 is not a result.

1. **Same-budget human font:** the best font with only contrast, blur and stroke weight trainable, same steps, same loss. This tells new *shapes* apart from better *contrast*.
2. **PNG round trip:** write 8-bit PNG files, read them back through the **official** processor, regenerate. All final numbers come from this path.
3. **Random change of the same size:** the font plus noise with the same norm as the learned change.
4. **Shifted page:** move the text by 4 px so letters sit differently on the patch grid.
5. **Other text:** English words and UUIDs, no retraining.
6. **JPEG** quality 80, and a 5% resize.

If E3 shows no gain, spend this time finding out why: loss curve, gradient size per glyph, confusion matrix, one larger cell, one other starting font. Then report `NEGATIVE` or `INCONCLUSIVE`.

### 5.7 E5: does it travel? (only with 60 minutes or more left)

The same PNG files on the second VLM, zero-shot, against *that model's own* best human font. Report the number whatever it is. No claim about generalization rests on one model.

### 5.8 The honest bill

One table for human font, learned glyphs and plain text, same strings: input tokens, output tokens, prefill time, total time, CER. Fewer visual tokens is **not** a speedup until this table says so.

---

## 6. Running the GPU

- `scripts/queue.py`: takes jobs from `queue/` in name order, **one at a time**, with a lock file, a timeout per job and a log per job. A failed job is recorded and skipped, never looped. It checks `.night/STOP_NEW_JOBS` before each job. Keep it under 100 lines, start it in the background, and check on it whenever you return.
- Every job writes results line by line, saves at least every 10 minutes, and exits cleanly when `.night/STOP` appears.
- **Run record:** `results/<YYYYMMDD_HHMMSS>_<name>/` with config, seed, git commit, model revision, library versions, raw outputs per page (`.jsonl`), metrics and status. Never overwrite one.
- Out of memory: halve the batch, then the rows, then the page size. Three attempts, then change method.
- GPU above 87 °C for 5 minutes: pause between batches. If that does not help, stop the job.

---

## 7. Traps that have ruined this kind of experiment

Check each one in code. Do not trust this list either.

1. **Silent resizing.** Qwen3-VL uses 16 px patches merged 2 × 2, so one token covers 32 × 32 px. The processor rounds sizes to multiples of 32 and scales up images below its minimum pixel count. Set the limits explicitly and assert that nothing changed.
2. **Generation defaults.** The model's own config may turn on sampling or a repetition penalty. A repetition penalty wrecks random strings. Force greedy decoding and a penalty of 1.0.
3. **Checkpointing that does nothing.** Gradient checkpointing in transformers is only active in training mode. Use it, then confirm that logits equal evaluation mode and that memory really fell. Turn the KV cache off for training.
4. **Broken graph.** `no_grad`, `.detach()`, PIL or NumPy anywhere between glyphs and loss. This model also feeds features from several vision layers into the language model; gradients must flow through all of them.
5. **Batch padding.** Batched generation needs left padding. Check that batch 1 and batch N give the same text.
6. **Helpful autocorrection.** Language models guess words. That is why random strings are the main test and English is not.
7. **Answer leaks.** Text length, file names or examples in the prompt. The prompt is one fixed string, the same for every arm.
8. **Winner's curse.** Best of 25 fonts chosen on validation, then measured on test. The learned side gets no second look at test either.
9. **Wrong unit.** Characters on one page share their errors. Bootstrap pages.

---

## 8. The two audits

The auditor gets the protocol, the code and the raw JSONL files, **not your conclusion**. Its task file must say: recompute from raw data with your own code, then try to prove this wrong.

**G1, after E1:** recompute CER for 3 random runs from the raw outputs; recount visual tokens for 5 images; check splits for overlap; look for leaks, truncated generations and unfair font fitting.

**G2, after E2:** read the gradient path line by line; judge the finite-difference table; look for anything that lets a page carry the answer other than through shared glyphs.

Verdict: `PASS`, `CONDITIONAL` or `FAIL`, with file and line for each problem. On `FAIL`: fix it, add a test that would have caught it, rerun what it touched, ask for one recheck of that point only. Training may start only after G1 and G2 are at least `CONDITIONAL` with the conditions met. If no outside agent works, use a fresh subagent that has not seen your reasoning, and say so in the briefing.

---

## 9. When the plan breaks

| Problem | Do this |
|---|---|
| Qwen3-VL-2B does not run within 45 minutes | Make the second VLM the main model |
| A training step does not fit in 8 GB | Checkpointing, then 2 rows, then 1 row, then a smaller VLM |
| Still does not fit | Search without gradients: per-letter choice among fonts, then small stroke changes, scored by validation loss. Call it search, not learning |
| No VLM runs at all | Extend `linear_c_pilot.py` on the GPU (more seeds, train on two readers) and label everything **OCR proxy** |
| G1 fails twice | Skip training. A corrected reading curve is the night's result |
| Everything finishes early | In order: more test pages, a 4th and 5th seed, the next smaller cell, two-model training. Then stop. An early finish is fine |

---

## 10. What Loc wakes up to

**`reports/MORNING.md`** in Vietnamese, English technical terms kept, at most two pages:

1. First line: the verdict from 5.1 and one sentence why. If the night did not get that far, `BASELINE ONLY` or `BLOCKED`.
2. The reading curve, and the learned-against-human table with intervals.
3. One picture: the same string in the best human font and in the learned glyphs, with what the model answered for each.
4. What was **not** shown.
5. What failed, and what the audits found.
6. Which agents ran, on which model and effort, and which were worth it (from `routing.csv`).
7. The single best next experiment, why, and its exact command.

**`docs/HOC.md`** in Vietnamese, for a freshman who has to defend this in a lab interview: the five ideas behind the night, each tied to a file and function in this repo; the minimum math (cross-entropy through a frozen model, straight-through rounding, paired bootstrap); one 15-minute change and one 60-minute experiment to try alone; five questions a professor would ask, answered with tonight's numbers.

**`docs/PROTOCOL.md`** and **`docs/HANDOFF.md`** complete the set. Agent reports stay in `docs/agent_reports/`.

Every number in a report names the run folder it came from. Before you finish, recompute each number in `MORNING.md` from its JSONL with a script.

---

## 11. Finishing

Start when `.night/STOP_NEW_JOBS` appears, or when the work is done:

1. Let running jobs save. Add nothing to the queue.
2. Write the reports, starting with `MORNING.md`.
3. Run the CPU tests. Commit.
4. Only when nothing is still writing, create `.night/DONE.json` as your **last action**: `{"verdict": "...", "commit": "...", "finished_at": "..."}`. The guard sees it, waits for the GPU, and suspends the laptop.

If something is not finished, write that in `MORNING.md` with the command that resumes it, and still create `DONE.json`.

---

Begin Phase 0 now. Write to Loc in Vietnamese.
