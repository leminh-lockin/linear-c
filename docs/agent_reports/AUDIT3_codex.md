PASS

The frozen clean-page claim passes. At 16×16, all three primary learned seeds lose under both tested shifts.

Each arm entry gives **mean capped CER / paired gain [95% CI] / relative gain**. Positive gains favor the arm. I recomputed edit distances from the raw text and reselected the better human font in each of 10,000 paired page resamples. `human` won every full-sample comparison. Each row uses 120 pages.

| Cell and check | Human CER | s0 | s1 | s2 | s20 | Style |
|---|---:|---|---|---|---|---|
| 16×16 clean | .19867 | .07467 / +.12399 [.09551,.14502] / +62.4% | .07126 / +.12741 [.09941,.14798] / +64.1% | .07604 / +.12262 [.09398,.14333] / +61.7% | .25703 / −.05837 [−.12041,−.00980] / −29.4% | .18372 / +.01494 [−.01276,.03112] / +7.5% |
| 16×16 shift4 | .12214 | .53923 / −.41709 [−.47363,−.36527] / −341.5% | .41273 / −.29059 [−.33799,−.24652] / −237.9% | .47998 / −.35785 [−.41162,−.30511] / −293.0% | .10563 / +.01650 [.01055,.02210] / +13.5% | .12243 / −.00029 [−.00583,.00475] / −0.2% |
| 16×16 shift9x6 | .13939 | .99990 / −.86051 [−.86540,−.85563] / −617.4% | .99766 / −.85827 [−.86439,−.85140] / −615.7% | .99525 / −.85586 [−.86419,−.84391] / −614.0% | .11797 / +.02142 [.01507,.02757] / +15.4% | .14072 / −.00133 [−.00658,.00391] / −1.0% |
| 16×16 english | .02037 | .05072 / −.03035 [−.05247,−.01344] / −149.0% | .01773 / +.00265 [−.00566,.01103] / +13.0% | .03628 / −.01591 [−.02758,−.00515] / −78.1% | .05708 / −.03671 [−.04926,−.02493] / −180.2% | .04624 / −.02587 [−.04672,−.01170] / −127.0% |
| 16×16 uuid | .10088 | .04925 / +.05163 [.04121,.06243] / +51.2% | .04336 / +.05752 [.04697,.06895] / +57.0% | .04909 / +.05179 [.04199,.06244] / +51.3% | .11859 / −.01771 [−.04437,.00251] / −17.6% | .11156 / −.01068 [−.02301,−.00690] / −10.6% |
| 16×16 jpeg80 | .19837 | .07552 / +.12285 [.09801,.13695] / +61.9% | .07982 / +.11855 [.08737,.13591] / +59.8% | .07673 / +.12165 [.09655,.13558] / +61.3% | .22422 / −.02585 [−.07630,.00645] / −13.0% | .19632 / +.00205 [−.03385,.02155] / +1.0% |
| 16×16 resize95 | .19652 | .10586 / +.09066 [.06182,.10827] / +46.1% | .11540 / +.08112 [.04743,.10261] / +41.3% | .11758 / +.07894 [.04040,.10469] / +40.2% | .25322 / −.05671 [−.10915,−.02025] / −28.9% | .20745 / −.01094 [−.05000,.01188] / −5.6% |
| 12×16 clean | .23587 | .14176 / +.09411 [.08271,.10980] / +39.9% | | | | |
| 12×16 shift4 | .17129 | .15003 / +.02126 [.01533,.02695] / +12.4% | | | | |
| 12×16 jpeg80 | .24307 | .14264 / +.10042 [.08558,.11989] / +41.3% | | | | |
| Matched clean, 12×16 s0 vs 16×16 human | .19867 | .14176 / +.05690 [.02842,.07767] / +28.6% | | | | |

**Protocol verdict — PROMISING**

- **≥30% lower CER at equal cost** passes. Clean knee s0 gains 62.4% at 64 visual tokens per page. **CI excludes zero** passes. **Three seeds agree in sign** passes. **8-bit PNG** passes through the recorded evaluation path, and I independently verified a clean-page pixel round trip for every atlas. [PROTOCOL.md:20](/home/leminhloc/projects/linear-c/docs/PROTOCOL.md:20) · [read.py:24](/home/leminhloc/projects/linear-c/lc/read.py:24)
- **≥10% fewer pixels at matched CER** passes. The tested cell uses 192 versus 256 pixels per character and 48 versus 64 visual tokens. The 25% saving is fixed by geometry. The entire CER-gain interval favors the smaller learned cell. Excluding runaways from either human arm or s0 still gives +.02052 [.01411,.02685].
- **NEGATIVE** fails its under-10%-savings condition regardless of G2. The training code enforces eval mode with gradient checkpointing disabled, and the runs recorded zero skipped steps. **INCONCLUSIVE** does not apply. [PROTOCOL.md:21](/home/leminhloc/projects/linear-c/docs/PROTOCOL.md:21) · [e3.py:92](/home/leminhloc/projects/linear-c/lc/e3.py:92)

**Audit findings and limits**

- **Reproduction.** Zero disagreements above .001 across all 111 saved 16×16 entries, including merged and no-runaway results. The complete 12×16 run lacks `comparison.json`. All 11 arm/check summaries in its `metrics.json` reproduce. [16×16 comparison.json](/home/leminhloc/projects/linear-c/results/20261228_045735_e4_test_16x16/comparison.json:2) · [12×16 metrics.json](/home/leminhloc/projects/linear-c/results/20261228_061117_e4_test_12x16/metrics.json:2)
- **Access and overlap.** One logged run per size, with every planned arm/check/page scored once. The two sizes reuse the same 120 clean references. The log records run starts. I found zero exact page or row overlaps between 360 distinct test pages and 19,200 distinct main-training pages regenerated from the recorded schedules. [test_access.log:1](/home/leminhloc/projects/linear-c/results/test_access.log:1) · [e4.py:68](/home/leminhloc/projects/linear-c/lc/e4.py:68) · [e3.py:99](/home/leminhloc/projects/linear-c/lc/e3.py:99)
- **Checkpoint rule.** All six hashes match the plans and saved arm files. Raw validation minima select steps 1000, 1100, 1200, 1200 and 1200 for 16×16 s0, s1, s2, s20 and style, and 1200 for 12×16 s0. Style LR .01 won over .03 (.16768 vs .16826). The runner loads the files without enforcing the plan hashes. [plans.py:22](/home/leminhloc/projects/linear-c/lc/plans.py:22) · [e4.py:51](/home/leminhloc/projects/linear-c/lc/e4.py:51)
- **Placement and text.** At 16×16, s0 still loses shift4 by .22028 CER after excluding runaways and hits the cap on all 120 shift9x6 pages. Shift-trained s20 wins both shifts and loses clean. The 12×16 s0 retains a smaller shift4 gain. On the sampled English words, s1’s interval crosses zero and the other learned seeds lose. [e4.py:45](/home/leminhloc/projects/linear-c/lc/e4.py:45) · [e3_shift.py:16](/home/leminhloc/projects/linear-c/lc/e3_shift.py:16) · [pages.py:32](/home/leminhloc/projects/linear-c/lc/pages.py:32)
- **Controls.** At 16×16, s0 changes 96.0% of saved baseline pixels, with mean absolute change .267 on a 0–1 scale. Shuffle preserves each glyph’s histogram and perturbation norm but reaches 1.000 CER at 16×16 and .63291 at 12×16. Norm-matched noise reaches 1.000 at both sizes. Spatial arrangement matters, and these controls cannot identify which features help. The tuned style arm has four global parameters versus 9,216 learned pixel values, moves pixels by .027 on average, and trails s0 by .10905 CER [.08809,.13571]. Its scope is limited to those four adjustments. [e4.py:15](/home/leminhloc/projects/linear-c/lc/e4.py:15) · [e3.py:17](/home/leminhloc/projects/linear-c/lc/e3.py:17) · [learn.py:10](/home/leminhloc/projects/linear-c/lc/learn.py:10)

**Supported.** On held-out, clean, aligned random-character pages, frozen Qwen3-VL-2B read all three learned 16×16 alphabets better than the stronger frozen human baseline at equal visual-token cost, and the learned 12×16 alphabet beat the 16×16 human baseline using 25% fewer pixels per character.

**Unsupported.** These learned alphabets are generally more readable than human fonts across placements, natural-language text, or reader models.