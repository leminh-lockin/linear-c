# Muse, 2026-12-28 (browser side chat): blank tokens and learned signs. Short notes by the lead

Titles of the seven papers marked * were checked against the arXiv API. The numbers below were then checked by the lead in the arXiv full text (13:27).

**Finding A, blank tokens help reading.** No paper found that adds a blank strip with unchanged text pixels and reports better OCR.
- * 2506.08010 Vision Transformers Don't Need Trained Registers: a frozen-model register token; its OCRBench number did not improve (41.6 to 41.3).
- * 2309.16588 Vision Transformers Need Registers: background patches are reused as registers.
- * 2610.15855 Attention Sinks in VLMs Are Borrowed, Not Seen: studies Qwen3-VL-2B itself.
- * 2409.12191 Qwen2-VL, Table 7: OCR score rises with the number of image tokens.
- 2509.24884 filler tokens at inference in frozen language models (abstract only).
- Objection to expect: the strip changes the grid shape (16x4 to 17x5 merged tokens) and the position embeddings, not only the number of tokens.
- Suggested test: at a fixed 85-token canvas, strip on another side, and strip tokens hidden from the language model only or from the vision encoder only.

**Finding B, learned signs.** No learned syllabary for a frozen VLM found.
- * 2010.04402 learned glyphs, but the reader is trained with them. * 2611.26296 SKILL.PNG: pixels learned through frozen VLMs, one image per skill. * 2510.18234 DeepSeek-OCR: ordinary text, trained reader.
- 2510.18279 Text or Pixels? It Takes Half: ordinary text images save about half the tokens on frozen models. **The nearest rival of our human arm.**
- Suggested test: learned bitmaps against ordinary letters squeezed into the same cell, and frequency merges against random merges.

**Checked in the full text:** 2506.08010 Table 6 (OCRBench 41.6 to 41.3); 2409.12191 Table 7 (OCRBench 572 at 64 tokens, 828 at 576); 2010.04402 (99.80% at 4 symbols, 87.84 +- 18.47% at 512, fails with a frozen MobileNet); 2610.15855 (sinks take 12% of in-image attention in Qwen3-VL-2B, 73% in the 4B); 2510.18279 ("nearly half", without fine-tuning); 2509.24884 (up to 12.372 points, in SmolLM2-1.7B-Instruct).
**What Muse left out or underplayed:** (1) in Qwen2-VL Table 7 the OCR score falls again with more tokens (824 at 1600, 786 at 3136), and that table rescales the image, so it does not isolate blank tokens. (2) SKILL.PNG says its pixels transfer across models when trained on several; our letters did not transfer to SmolVLM2, but they were trained on one model only.
