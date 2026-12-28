PASS WITH FIXES

1. **Fixed.** Capacity draws original IDs. `lc/test2.py:33,149` · `tests/test_test2.py:35`
2. **Diagnostic only.** Reference alignment remains. Both unrelated-answer floors are reported as required. `lc/test2.py:81–88,149–153`
3. **Fixed.** Split, IDs, omissions and atomic reservation checked before passage reads. `lc/test2.py:108–116` · `tests/test_test2.py:42`
4. **Partial.** Default checks cover completion, schedule and hashes across runs. `--steps` bypasses 3,000. Validation IDs and checkpoint integrity go unverified. `lc/test2.py:16–24,108–117` · `lc/train2.py:61–70`
5. **Partial.** Arms, floors, IDs and tokens checked. Validation folders still qualify. `lc/compare2.py:32,44–49`
6. **Fixed.** Accurate sums and 12-digit rounding. `lc/compare2.py:27,33–36,46` · `tests/test_compare2.py:24–26`
7. **Partial.** Names a measurement, but another seed cannot resolve the gain shortfall. `lc/compare2.py:38–39,50`
8. **Fixed.** S256 stops above 60% before step 751, including on resume. `lc/train2.py:75,88` · `lc/e3.py:46–50`
9. **Fixed for these starts.** Collision rejection works. Four-finalist limit remains. `lc/train2.py:18–33` · `lc/human2.py:61`
10. **Selection fixed.** Original duplicate handling remains. `lc/human3.py:17,35–36` · `lc/human4.py:9–21`
11. **Fixed.** Shuffles preserve words. `lc/test2.py:57–65` · `tests/test_test2.py:30–32`
12. **Fixed.** Capped titles and alignment-sized lines. `lc/picture2.py:23–29`

**H got a fair chance.** I recomputed all 17 evaluations on identical passages 40–99. Frozen Lato won at **1.7823%** versus **3.0583%** previously. All six proposals ran. The displaced H finalist had already run in round one. `data/human_final.json:7–17`

**Verdict matches the table** on complete inputs. At 1.41 with both below 5%, `LETTERS SUFFICE` requires L to tie or beat S256 in both seeds. Otherwise `INCONCLUSIVE`. `lc/compare2.py:33–39`

**15:36 leaves no retrospective choice.** Median and lost pages stay secondary. The direct control retains §5.4’s strict >90-minute gate. `lc/report2.py:27–28,56` · `docs/PROTOCOL.md:86`