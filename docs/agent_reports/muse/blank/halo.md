# Muse, third search (15:07): do blank tokens carry information?
Checked by script in the full texts (arXiv HTML):
- **Not All Tokens Are Worth Seeing** (2612.06293), Qwen3-VL-8B and InternVL3.5-8B, video reasoning, models fine-tuned on each token subset. The encoder writes information about an object into the tokens around it. Halo tokens alone find 61.0% of violations, 7.2% if the objects are blanked before encoding; objects only 80.0%, objects plus halo 86.9%. All four numbers confirmed in the text. Closest published relative of our "encoder sees the strip, tokens dropped" result.
- **Vision Transformers Need Registers** (2309.16588): outlier token 79.1% against 17.1% (Aircraft probe). Confirmed.
- Against a simple "registers help reading" story: 2506.08010 Table 6, OCRBench 41.6 to 41.3 with a test-time register (checked earlier).
- Muse found no paper in which blank padding improves OCR of a frozen VLM.
Muse's reading ("the encoder offloads letter information into the blank tokens") is a hypothesis; `lc.blank 60 whose` tests it.
