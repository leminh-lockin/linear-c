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
(none)
