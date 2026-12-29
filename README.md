# Linear C

**Can a frozen vision-language model read letters that were designed for it?**

A page of text can be sent to a vision-language model (VLM) as an image. If the letters are small enough, the image costs fewer tokens than the text. This project keeps Qwen3-VL-2B completely frozen, learns only the *pictures of the letters* by gradient descent through the model, and asks whether they beat an ordinary font.

![The 40 most used learned signs, before and after training](reports/run002_signs.png)

*Each pair: the starting shape (left) and the learned one (right). One sign can stand for one to four letters, as in a syllabary. The single lowercase letters start from shapes learned in the first experiment.*

## Short answer

**On random characters, yes. On English, we found no gain, so the token-saving idea is dropped for this model.** The rules were fixed before the test, and the test was read once.

| 120 unseen English passages, 64 visual tokens each | Character error, mean [95% interval] | Median | Token gain over plain text |
|---|---|---|---|
| Human font (Lato), no training | 9.8% [5.4, 14.9] | 0.0% | 1.44x |
| Learned letters, two seeds | 9.5% [5.9, 13.6] and 9.0% [5.2, 13.5] | 1.7%, 1.3% | 1.44x |
| Learned signs (256), two seeds | 8.4% [4.6, 12.8] and 7.6% [4.3, 11.6] | 1.0%, 1.2% | 1.44x |
| Human font, longer passages | 7.7% [4.1, 12.1] | 0.4% | **1.76x** |

- No learned set reaches the 5% error line set in advance, and every paired interval between learned and human letters includes zero. A small advantage of about two points is not ruled out.
- An ordinary font with more text on the page saves more tokens, without any training.
- With the model in 4-bit, three of the four learned sets read clearly worse than the human font.
- The means come from a few pages (7 to 9 of 120 per set) where the model falls into a loop, mostly passages with LaTeX. That last observation was made after the test.

![One passage in three writing systems, with the model's answers](reports/run002_passage.png)

*The passage with the median error, not a picked one. Green is correct, red is wrong.*

## What we learned on the way

**1. Learned letters are a code for one model's patch grid.** On pages of 256 random characters, learned letters cut the error from 19.9% to 7.1-7.6% (three seeds). Move the page by 4 pixels and the first seed fails on 53.9% of the characters. A different model, SmolVLM2, cannot read them at all.

**2. Blank space makes small text readable.** Adding an empty strip beside the same pixels cut the human font's error from 20.6% to 11.6% (40 validation pages). Shifting the text by 4 pixels as well added nothing.

**3. Blank image tokens carry the letters of the page.** We gave the model a page whose blank tokens came from *another* page:

| Blank tokens taken from | Character error |
|---|---|
| the same page | 11.1% |
| another page | 46.5% |
| an empty page | 73.3% |

With another page's blank tokens, 17.6% of the wrongly read letters were that page's letter at the same position, against 2.5% for a page that was not involved. The vision encoder seems to write readable text into the empty area next to it.

> This third result is **exploratory**: one font, one page shape, one model, 60 validation pages, not repeated yet. The closest work we found is [Not All Tokens Are Worth Seeing](https://arxiv.org/abs/2612.06293), on object information in background tokens.

## How it works

- **What is trained:** one small gray bitmap per letter or sign. The model's weights never change.
- **Gradient:** the image preprocessing is rebuilt in PyTorch and matches the official processor, so the reading loss reaches the pixels. Rounding to 8 bits uses a straight-through gradient.
- **Evaluation:** greedy generation from real 8-bit PNG files through the official processor. Error is edit distance divided by text length, capped at 100% per page.
- **Fair baseline:** the human font is searched too (typeface, size, spacing, page shape), on validation pages only.
- **Text:** arXiv abstracts from 2026, split by submission date (test: December).

## Run it

You need an NVIDIA GPU with 8 GB of memory, Python 3.12 and Linux. The model downloads on first use.

```bash
git clone https://github.com/leminh-lockin/linear-c && cd linear-c
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Try the blank-token result, about 15 minutes in total on an RTX 5060 Laptop:

```bash
.venv/bin/python -m lc.blank 60          # where the blank strip helps
.venv/bin/python -m lc.blank 60 whose    # blank tokens taken from another page
.venv/bin/python -m lc.whose             # which letters were read from them
```

Learn 16x16 letters, about 25 minutes:

```bash
.venv/bin/python -m lc.e3 --cell 16x16 --font UbuntuSansMono-300 --fit stretch2 --seed 0 --steps 1200 --lr 0.03
```

The human fonts come from the system, mainly Ubuntu's; a few small ones are in `fonts/`. Learned bitmaps and checkpoints are not in the repository, so the English experiment (`lc/train2.py`, `lc/test2.py`) first needs the text from `lc.arxiv` and the letters above; `S0` in `lc/train2.py` must point to them.

Run the tests on the CPU with `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q` once the model is downloaded. Tests that need the arXiv text or finished runs are skipped without them.

## Find your way

| Path | What is there |
|---|---|
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Rules fixed before each test, with dated changes |
| [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) | Everything that happened, including failures |
| [`reports/MORNING.md`](reports/MORNING.md) | Report on the random-character experiment |
| [`docs/HOC.md`](docs/HOC.md) | The ideas and the math, for students |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | Current state, open work, how to resume |
| `lc/` | Code: `vlm.py` (model and pixel path), `e3.py` and `train2.py` (training), `test2.py` (test), `blank.py` (blank tokens) |
| `results/` | Raw model answers behind the numbers above |

## Limits and status

- Set aside on 28 December 2026. Some checks were not finished: JPEG and resizing on English, other kinds of text, and learning vectors directly without the vision encoder.
- Pages are short, about 90 text tokens. Do not extend the result to long documents: [FICO](https://aclanthology.org/2026.findings-acl.1758/) reports 34% error for this same model on pages of about 1,600 tokens.
- That small text can save tokens was known before. Related work: [Text or Pixels?](https://arxiv.org/abs/2510.18279), [How Much Information Can a Vision Token Hold?](https://arxiv.org/abs/2602.02539), [Unadversarial Examples](https://arxiv.org/abs/2012.12235).
- The experiments were run largely by AI agents under written rules. A separate agent recomputed the main test from the raw answers with its own code and [reached the same verdict](docs/agent_reports/AUDIT_2_codex.md).
