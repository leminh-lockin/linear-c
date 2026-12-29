# Handoff (2026-12-28 20:10): stopped by Loc, project set aside

**Run 002 verdict: STOP COMPRESSION** (table fixed in advance; clean test read once; Codex 2 reached the same verdict with its own code: `docs/agent_reports/AUDIT_2_codex.md`).

**Clean test** `results/*_test2_clean_test`, 120 passages, 64 visual tokens, mean CER: human font H 9.8%, learned letters L 9.5 / 9.0%, learned signs S256 8.4 / 7.6%, H512 (human font, longer text) 7.7%. Gain 1.44 (H512 1.76). No learned arm reaches 5%; every paired interval between arms includes 0.
**4-bit** `results/*_test2_fourbit_test`: H 9.5%, L 12.9 / 12.5%, S256 13.4 / 9.6%. Three of four learned sets are worse than H there. Not audited.
**Phase A** (validation, `docs/RESEARCH_LOG.md`): the human font gains from blank visual tokens, not from phase. Night 001's explanation was wrong; the correction is in `reports/MORNING.md`.
**Best lead**: blank tokens carry the page's letters (`lc/blank.py`, `lc/whose.py`, `results/*_blankwhose`, `*_blankparts`). Exploratory: one font, one model, 60 validation pages, not repeated.

**Not done**
- Test stages capacity (one of four arms read; the stage starts over), robust (JPEG, resize), other (shuffled words, code, UUID), bill (exists for 24 validation pages: `*_test2_bill_val`, with an L checkpoint that was not chosen).
- The repeat of the blank-token finding. Its pass mark is in `docs/PROTOCOL.md` (20:01).
- The section 5.4 control `lc.direct` (never run on the GPU). S512 was cut.
- Audit 2, part 2: task ready in `.night/tasks/AUDIT_2B.md` (local file, not in git).
- `reports/MORNING-002.md` and the new page of `docs/HOC.md`: only drafts, `reports/drafts/MORNING-002.md` and `HOC-002.md`. Placeholders `@@MISSING@@` and `@@AUDITB@@` are open.

**Resume**
1. The remaining jobs wait in `queue/*.json`. Remove the stop marks, then start the queue:
   `rm -f .night/STOP .night/STOP_NEW_JOBS && tmux new -d -s lc-queue '.venv/bin/python scripts/queue.py'`
   To repeat only the blank-token finding (about 4 minutes):
   `.venv/bin/python -m lc.blank 60 parts 300 1 && .venv/bin/python -m lc.whose parts`
2. Do not run `lc.test2 clean` again: it refuses (`results/test2_clean.reserved`), and the test passages are now seen.
3. Fill the two placeholders, move the drafts into `reports/src/` (append `HOC-002.md` to `HOC.md`), run `.venv/bin/python -m lc.report`.
4. Do not edit `lc/{train2,signs,render,read2,learn,vlm,e3}.py` before the test stages are done: `lc.test2` checks that all arms were trained with the same code.

**Checkpoints on this disk**: every training run `results/*_t2_*` keeps `last.pt` (resumable) and `g_*.npy` (the signs at each validation). Chosen: S256 s0 step 1750 and s1 step 2750 (rate 0.03), L s0 and s1 step 1200 (rate 0.01). Neither file type is in git (`.gitignore`): they exist only on this disk, so do not delete `results/` (57 MB).

**Loc**: the schedule `Muse Inbox worker` at muse.ai still runs every minute; only you can turn it off.
