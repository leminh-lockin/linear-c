PASS WITH FIXES

**Clean-test verdict: STOP COMPRESSION.** No learned arm reaches the 5% mean CER threshold. The best is S256 seed 1 at 7.64% CER and 1.442× gain. S256 also falls short of the 1.5× threshold for `SIGNS WIN`, and every paired interval includes zero.

### Clean test

Each row contains 120 pages. I recomputed whitespace-collapsed, capped page CER and used 10,000 bootstrap draws. Gain uses the cached Qwen3-VL-2B tokenizer without special tokens.

| Arm | Mean CER [95% CI], % | Median, % | Pages >50% | Visual tokens | Gain | Chars / visual token |
|---|---:|---:|---:|---:|---:|---:|
| H | 9.81 [5.42, 14.91] | 0.00 | 9 (7.50%) | 64 | 1.442× | 7.333 |
| L seed 0 | 9.47 [5.92, 13.65] | 1.67 | 7 (5.83%) | 64 | 1.442× | 7.333 |
| L seed 1 | 9.01 [5.17, 13.56] | 1.34 | 7 (5.83%) | 64 | 1.442× | 7.333 |
| S256 seed 0 | 8.36 [4.48, 12.89] | 1.00 | 7 (5.83%) | 64 | 1.442× | 7.333 |
| S256 seed 1 | 7.64 [4.22, 11.61] | 1.19 | 7 (5.83%) | 64 | 1.442× | 7.333 |
| H512 | 7.74 [4.11, 11.98] | 0.35 | 7 (5.83%) | 64 | 1.765× | 9.017 |
| Blank floor | 95.41 [94.67, 96.14] | 96.45 | 120 (100%) | 64 | 1.442× | 7.333 |
| Other-passage floor | 83.41 [82.20, 84.68] | 80.63 | 120 (100%) | 64 | 1.442× | 7.333 |

### Paired CER differences

Values are percentage points with 95% paired bootstrap intervals.

| Difference | Seed 0 | Seed 1 |
|---|---:|---:|
| S256 − H | −1.45 [−5.12, +1.82] | −2.17 [−6.46, +1.68] |
| S256 − L | −1.11 [−3.55, +1.38] | −1.36 [−3.79, +0.93] |
| L − H | −0.34 [−4.34, +3.16] | −0.81 [−4.94, +3.10] |

### Integrity

- The exclusive reservation predates the single clean-test log entry at 19:29:44. The records support one official clean run. All shared arms and floors use the same 120 references, traced to raw arXiv submissions dated December 1, 12 or 13, 2026. H512 uses longer prefixes of those same abstracts.
- The 16:59 amendment was committed before test access. Validation pages 100–139 reproduce all four checkpoint choices and their hashes. L chose 0.01 at step 1,200 in both seeds. S256 chose 0.03 at steps 1,750 and 2,750. H and H512 also match their validation winners. Both learning-rate schedules had 13 validation looks. The change benefited L on validation by 1.10 points, from 5.54% to 4.44%. S256 retained its original setting.
- The eight training directories include four selections, two rejected seed-0 trials, a 40-step S256 smoke run, and an interrupted S256 seed-1 start. The rejected trials were L at 0.03 (5.54%) and S256 at 0.01 (4.21%). S512 was cut as permitted. The interrupted directory still says `running` after 45 logged steps. The completed run resumed from its step-0 checkpoint. Mark the old directory as superseded and include the full run inventory and secondary scores in the clean summary.

### Saved-summary comparison

Point estimates and training validation scores agree. All differences above 0.05 points are interval endpoints from my independent bootstrap seed. Using the saved summaries’ seed reproduces every endpoint. Signed differences below are audit minus saved.

- `metrics.json` — L0 upper +0.052, S256 seed 0 lower −0.130 and upper +0.080, S256 seed 1 lower −0.092, H512 upper −0.116.
- `compare.json` — S256 seed 0 − H lower +0.053, S256 seed 0 − L0 lower −0.058, S256 seed 1 − H lower −0.070 and upper +0.092, S256 seed 1 − L1 upper +0.067.