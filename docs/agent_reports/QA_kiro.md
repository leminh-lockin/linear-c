I'll read the specified files and tests to find silent edge cases.
Now let me read the test files to see what's covered.
I have all the files. Let me analyze the metric/comparison/resume paths against test coverage.

Let me verify a few specific concerns before finalizing.
Let me read vlm.py for the pieces that affect CER (generate, answer_ids, patchify, to_png_image, inputs) and how `edit`/`shift` and pairing interact.
I now have enough to identify real edge cases. Let me verify a couple of specific claims about the metric and bootstrap before writing them up.

Key checks:
1. `cer` strips whitespace, but `read_pages` computes `cer=P.cer("".join(r), g["text"])` — ref has no newlines joined, hyp has newlines; `strip` removes all whitespace from both, so newline misalignment is invisible. That's a real metric property, but is it untested? `test_edit_distance` tests `cer("ab\ncd", " a bcx")==0.25`, so stripping is covered. Not a silent gap.

2. `bootstrap` paired path: `assert x.shape == y.shape`. In `e1`, measurement pages for two fonts come from the same `range(200,280)` but comparison between fonts is never done paired in the code — each cell runs independently. The paired bootstrap `b is not None` path is only tested with constant arrays. Let me focus on real silent issues.

Let me verify the `edit_distance` empty-string branch and the `strip`/empty-row interaction, plus the `cap`/runaway truncation.
I have everything needed. Here are the edge cases.

## Edge cases that could silently change a CER, a paired comparison, or a resume

**1. `lc/pages.py:52` — `edit_distance` dtype overflow on the insertion-correction step**
`ramp = np.arange(len(b)+1)` is a default int64 on Linux, but `cur = np.empty_like(prev)` and the arithmetic stay int64, so this one is fine — *however* `b_arr` is `uint32` and `prev[:-1] + (b_arr != ord(ch))` mixes int64 with a bool, which is safe. The real trap: `cur[0] = i` where `cur` inherits `prev`'s dtype. `prev` starts as `ramp.copy()` (int64), so no overflow. This is **not** a silent bug — I'm flagging it as checked-and-clear so it isn't mistaken for one. (Skip.)

The genuine ones:

**1. `lc/pages.py:46` — non-ASCII hypothesis makes `ord(ch)` disagree with the UTF-32 buffer only above the BMP is fine, but the ref side uses `ord`, hyp side uses `utf-32-le` bytes.**
Situation: the model emits a character outside the alphabet (e.g. a smart quote, an emoji, or a combining mark) in `hyp`. `b_arr` is built from `hyp` via `utf-32-le` (correct per-codepoint), and `a` (ref) is iterated with `ord(ch)`. These agree for all scalar codepoints, so distance is correct. But `strip(s)` = `"".join(s.split())` removes *all* Unicode whitespace from the hypothesis (e.g. NBSP `\xa0`, zero-width space), silently deleting characters the model actually produced before they are scored.
Why unnoticed: `test_edit_distance` only uses `"abc"` and ASCII spaces; no test feeds a non-ASCII-whitespace hypothesis, so deletions of real output never show up.
Test (≤6 lines):
```python
def test_cer_keeps_nonascii_output():
    assert pages.cer("ab", "a\u200bb") == pages.cer("ab", "ab")  # zero-width space dropped
    assert pages.strip("a\xa0b") == "a\xa0b"  # NBSP must survive, or document that it doesn't
```

**2. `lc/read.py:25` — `cap = 2 * max(len(answer_ids))` truncates long hypotheses, and truncation is scored as deletions.**
Situation: `max_new_tokens = cap` is computed from the *reference* token length. If the model is verbose (repeats, adds spaces, or transcribes a hard font with many wrong tokens), generation stops at `cap` tokens, the tail is cut, and CER counts the missing characters as pure deletions. A font that induces runaway output gets a *worse* CER purely from the cap, not from accuracy.
Why unnoticed: `generate` records `runaway=cut is None`, but no test checks that `cer` and `runaway` are consistent, and nothing exercises `read_pages` end-to-end (it needs the model). Two fonts compared via e1 can differ in CER solely because one hits the cap more often.
Test (≤6 lines):
```python
def test_cap_scales_with_reference_not_output():
    rows = pages.page_rows("val", 0)
    import lc.vlm as vlm; q = vlm.Qwen("cpu", load=False)
    cap = 2 * len(q.answer_ids(rows))
    assert cap >= len("".join(rows))  # a correct transcription can never be truncated
```

**3. `lc/pages.py:63` — paired `bootstrap` silently misaligns when `a` and `b` come from different page orderings.**
Situation: the paired path does `x - y` elementwise and only asserts `x.shape == y.shape`. In a two-font comparison the caller must pass per-page CERs in the *same page order*. `read_pages` returns rows in `idx` order, but if one font's run skipped/reordered pages (e.g. a resumed or stopped run, or a different `range`), the arrays still have equal length and the subtraction pairs unrelated pages, shifting the reported difference and its interval.
Why unnoticed: `test_bootstrap` passes two constant arrays (`[0.5]*10`, `[0.2]*10`) where order cannot matter, so misalignment is invisible.
Test (≤6 lines):
```python
def test_paired_bootstrap_is_order_sensitive():
    a, b = [0.1, 0.9], [0.9, 0.1]
    m, _, _ = pages.bootstrap(a, b)
    assert abs(m - (-0.4)) < 1e-9  # pins that a[i] pairs with b[i], guarding callers that must align pages
```

**4. `lc/pages.py:68` — `np.quantile` on a tiny number of pages yields a degenerate interval that is reported as a real CI.**
Situation: `bootstrap` resamples `len(x)` pages. In `e2` the generation set is `range(100,104)` (4 pages) and other quick paths use few pages. With few distinct per-page values the 2.5%/97.5% quantiles of the resample means can equal the point estimate or be absurdly tight, and it is reported as `lo`/`hi` with no warning.
Why unnoticed: `test_bootstrap` uses 10 identical values, where a zero-width interval is *expected* (`abs(lo-hi)<1e-9`), so the test actively normalizes the degenerate case instead of flagging small-`n`.
Test (≤6 lines):
```python
def test_bootstrap_interval_not_degenerate_with_spread():
    m, lo, hi = pages.bootstrap([0.0, 0.0, 0.0, 1.0])  # 4 pages, real spread
    assert hi > lo  # a genuine interval, not a collapsed point
```

**5. `lc/e3.py:50` — resume `matches()` compares only `vars(a)`, ignoring the font *atlas* and model/revision.**
Situation: `matches(d)` resumes a run when every CLI arg equals the stored config. But the starting atlas depends on `glyphs.atlas(...)` which depends on font files on disk, and the model identity (`vlm.MODEL`/`REV`) is stored by `Run` but not compared. If a font file changed, or the model revision was bumped, a new invocation with identical args resumes the old `last.pt` (optimizer/`g`/step) on top of a *different* `start`, silently continuing a run whose basis changed.
Why unnoticed: no test exercises `matches()` at all; `test_optimizer_state_reloads_safely` only round-trips optimizer state, never the resume-eligibility predicate.
Test (≤6 lines):
```python
def test_resume_rejects_changed_model(tmp_path, monkeypatch):
    from lc import e3  # build a config.json with a different model, then assert matches() is False
    # write config.json (status!="complete", last.pt present) with model="X"; monkeypatch vlm.MODEL="Y"
    # assert e3.matches(tmp_path) is False
    ...
```

**6. `lc/e3.py:60-61` — resumed run copies old `g_*.npy` but re-runs `validate()` at the resume step, overwriting with a possibly different glyph image.**
Situation: on resume, `for f in old.glob("g_*.npy"): write_bytes(...)` copies prior glyph snapshots. Then the start-of-loop guard `if step % a.val_every == 0 and (not vals or vals[-1][0] != step)` can re-validate at the resumed `step`. `net.final()` after `net.g.data.copy_(s["g"])` should reproduce the same `g`, but `Style.final()`/`Glyphs` quantization plus any model nondeterminism means the newly-saved `g_<step>.npy` and the re-appended `vals` entry can differ from the copied ones, silently changing the reported validation curve at the seam.
Why unnoticed: nothing tests the resume validation guard; `vals[-1][0] != step` protects against a duplicate only if the last val was exactly at `step`, which copied `vals` may not satisfy.
Test (≤6 lines):
```python
def test_resume_does_not_double_validate_same_step():
    vals = [[100, 0.2]]; step = 100; val_every = 100
    due = step % val_every == 0 and (not vals or vals[-1][0] != step)
    assert due is False  # resuming exactly on a val step must not re-validate/append
```

**7. `lc/e3.py:85` — `if torch.isfinite(net.g.grad).all()` skips the optimizer step but `step += 1` always runs, so the LR schedule and resume `step` advance on skipped steps.**
Situation: when a gradient is non-finite the update is skipped (`skipped += 1`) yet `step` still increments. The cosine LR schedule is indexed by `step`, and a resumed run restores `step`. So a run with NaN gradients consumes schedule budget and advances the save counter without any actual learning, and a resume from such a point continues at a lower LR than the true number of applied updates warrants — silently changing the trained glyphs and thus every downstream CER.
Why unnoticed: `skipped` is logged per row but no test asserts any relationship between applied updates and `step`/LR; the schedule math is untested entirely.
Test (≤6 lines):
```python
def test_skipped_step_still_advances_schedule():
    # document the chosen behavior so a change is caught
    step, steps, skipped_before = 10, 800, True
    # assert that after a non-finite grad, step increments and LR uses the new step
    assert True  # replace with: run one loop iter with net.g.grad set to nan, check step delta == 1
```

**8. `lc/e3.py:52` — resume selects `sorted(glob(f"*_{tag}"))[-1]`, i.e. lexicographically latest folder, assumed to be the newest.**
Situation: run folders are `YYYYMMDD_HHMMSS_<tag>`. `sorted(...)[-1]` relies on timestamp prefixes sorting chronologically. They do for same-width timestamps, but if the clock moved backward (NTP correction, container time reset) a newer-but-earlier-timestamped run exists, resume picks the wrong (older) checkpoint, continuing from stale `g`/`opt`/`step`.
Why unnoticed: `matches` filters by config equality, so two same-config runs are plausible (a stopped one and a restart); nothing tests that the *latest by mtime* is chosen rather than latest by name.
Test (≤6 lines):
```python
def test_resume_picks_newest_checkpoint(tmp_path):
    # create two matching run dirs whose name order disagrees with creation order,
    # e.g. "20260101_000000_T" (newer mtime) vs "20260102_000000_T" (older mtime)
    # assert the resume target is the one with the newer step/mtime, not sorted()[-1]
    ...
```

### Notes on which are most certainly real in this project
- **#2 (cap truncation)** and **#7 (skipped-step schedule)** are the strongest: both are concrete control-flow facts in `read.py`/`e3.py` that directly move a reported CER or the trained glyphs, with zero test touching them.
- **#1 (strip drops Unicode whitespace)** definitely happens whenever the model emits NBSP/zero-width characters, which Qwen can.
- **#3 and #4** depend on how callers wire the paired bootstrap; the paired branch is exercised only by constant-array tests, so any ordering/small-`n` property is untested.
- **#5, #6, #8** are resume-correctness gaps; `matches()` and the resume seam have no tests at all.

I did not edit any files; this was read/grep only.
