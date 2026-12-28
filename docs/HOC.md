# How to defend this night in a lab interview

Read this with the code open. Every result below was filled in by `lc/report.py` from raw model outputs. Test runs: results/20261228_045735_e4_test_16x16 (16x16) and results/20261228_061117_e4_test_12x16 (12x16).

**The project in three sentences.** A vision-language model (VLM) reads a page of random letters from an image. We kept the model frozen and changed only the 36 letter pictures, using the gradient of the model's own reading error. On pages laid out as in training, error fell from 19.9% to 7.5%; when the page moved by 4 pixels, the learned letters scored 53.9% and the human font 12.2%.

**Words you need.** *Cell*: the pixel box of one letter, here 16x16. *Visual token*: one unit of image input; Qwen3-VL makes one token from 32x32 pixels, so four 16x16 letters. *CER* (character error rate): the insertions, deletions and substitutions needed to turn the model's answer into the true text, divided by the length of the true text.

## Five ideas, each with its place in the code

1. **Measure cost where the model pays it.** `Qwen.inputs` in `lc/vlm.py` counts the image tokens in the processor's output and stops if the image was resized. The default settings enlarge small images silently, which would have made small letters look better than they are.
2. **The letters are the parameters.** `Glyphs` in `lc/learn.py` holds one tensor of 36 x 16 x 16 = 9,216 gray values. `compose` in `lc/pages.py` places the same picture wherever a letter occurs, so a picture cannot carry the answer of one particular page.
3. **Rebuild the image path so gradients can pass.** The official processor works on image files, which have no gradient. `patchify` in `lc/vlm.py` repeats its steps in PyTorch. `lc/e2.py` shows that both give the same input and that the gradient agrees with nudging single pixels by hand.
4. **Choose on one set, report on another.** Fonts and checkpoints are chosen on validation pages (`lc/e1.py`, `lc/plans.py`). The test pages are read once (`lc/e4.py`). One example of why: the best human font scored 17.0% on the pages that chose it and 21.6% on new pages (`results/20261228_005141_e1deep_16x16`).
5. **Try to break your own result.** `CHECKS` in `lc/e4.py` moves the page, compresses it, resizes it and changes the text. `noise_like` and `shuffle_like` change the letters by the same amount without the learned pattern.

## The minimum math

**Cross-entropy through a frozen model.** For the true answer tokens y1...yn and an image built from letters g, the loss is

    L(g) = -(1/n) * sum over t of log p(y_t | image(g), y_1 ... y_(t-1))

The model's weights are constants. The chain rule gives dL/dg = (dL/dimage) * (dimage/dg). Because one letter appears many times on a page, its gradient is the sum over all its positions.

**Straight-through rounding.** An image file stores 256 gray levels. Rounding is flat almost everywhere, so its true gradient is 0 and nothing would learn. `quantize` returns `g + (round(255 g)/255 - g).detach()`: the forward pass sees the rounded value, the backward pass acts as if rounding were not there. It is an approximation, which is why every reported number comes from real 8-bit PNG images.

**Paired bootstrap.** Both alphabets are read on the same 120 pages. Take the 120 differences in error, draw 120 of them with replacement, and average; repeat 10,000 times. The middle 95% of those averages is the interval. Pages are drawn, not characters, because errors on one page depend on each other. We compared against two human fonts, so the better one is chosen again in every draw (`against_best` in `lc/final.py`).

## Try it yourself

Run these from the project folder.

**15 minutes: how much of the pattern is needed?** Mix the learned letters half and half with the human font and read 40 validation pages.

```bash
.venv/bin/python -m lc.mix 0.5      # writes the mixed letters and plans/mix.json
.venv/bin/python -m lc.e4 plans/mix.json
```

Write down your guess first. Then open `lc/mix.py`, change what is mixed (for example only the letters a to m), and run it again.

**60 minutes: can it go smaller?** Train 10x16 letters, which hold 6.4 characters per token instead of 4.

```bash
.venv/bin/python -m lc.e3 --cell 10x16 --font UbuntuMono --fit stretch --seed 0 --steps 1200 --lr 0.03
```

The best human font at that size makes 32.6% errors on validation (`results/20261228_003739_e1_10x16`). The last lines of the output show the learned letters' validation error. Beating 32.6% is the easy question. The hard one: is it below the human font at 16x16, about 20%?

## Five questions a professor would ask

**1. "Did you find a better alphabet, or an adversarial pattern for one model?"**
Closer to the second for the main result. The learned letters keep recognizable strokes, but most of the cell is dense gray texture. Shuffling the same pixel values inside each letter gives 100.0% error, so the exact pattern matters. Moving the page by 4 px takes the error from 7.5% to 53.9%. Letters trained on randomly moved pages score 10.6% there, against 12.2% for the best human font: a real but small gain. The 12x16 letters are less fragile (15.0% after the move, human font 17.1%). A likely reason, not tested: 12 px letters fall on the 16 px grid in four different ways, so training already saw several positions.

**2. "Was your human font any good?"**
52 typefaces and weights in several fits were ranked on validation, and the two finalists both went to the test. The better one counts: 19.9%. A font with trained contrast, blur and stroke weight reached 18.4%. The weak point: those are four settings for the whole font, not four per letter. A second one: the human font reads better when the page is moved off the patch grid (12.2%). (Correction from run 002: the cause is the blank tokens that a moved page brings, not the move.) Against that number the 16x16 gain shrinks from 62% to 39%, and the 12x16 letters no longer win.

**3. "How do you know the gradient is right?"**
The rebuilt input differs from the official one by at most 5.9e-8. Nudging 10 pixels by hand agreed with the computed gradient to within 1.8%. The model's weights had the same hash before and after 20 steps. All in `results/20261228_004241_e2_16x16`. An independent auditor first failed this step because of a memory-saving option we could not verify, so we removed that option.

**4. "How large is the effect, and how sure are you?"**
At 16x16 the gain is +12.4 [+9.6, +14.5] percentage points for seed 0, +12.7 [+9.9, +14.8] for seed 1 and +12.3 [+9.4, +14.3] for seed 2, which started from a different font. Brackets are 95% intervals over 120 pages. They describe page-to-page variation for this model, not how other models would behave.

**5. "Does it work on another model, and does it save anything?"**
On SmolVLM2-2.2B, which never saw training, the learned letters score 99.9%, 100.0% and 97.0% for the three seeds, against 21.6% for that model's own best human font (results/20261228_063522_e5_smolvlm2_16x16). The transfer numbers come from 60 pages. On cost, the image of a random page takes 64 visual tokens and the same characters as text take 191. Total time is the same, 4.3 s against 4.3 s, because writing the answer dominates (`results/20261228_062922_bill_16x16`). For ordinary English there is no saving at this size: plain text already packs 4.9 characters into a token, and the 16x16 page packs 4.0.
