**The swap transfers readable donor text, concentrated in particular rows.** The evidence supports “In frozen Qwen3-VL-2B, features at blank border positions carry enough page-specific information for the model to reproduce stretches of donor text in the corresponding output rows.” Exact character-by-character spatial correspondence remains unproven. [Model and intervention](lc/vlm.py) [Swap](lc/blank.py)

I recomputed Levenshtein distance and backtracked with diagonal, deletion, then insertion priority. CER is the mean per page, capped at 100%. Match rates count substitutions only, after removing whitespace. The unrelated control is 20 pages ahead, wrapping around. [Scoring](lc/blank.py) [Alignment](lc/confusion.py) [Control](lc/whose.py)

| Blank features | CER | Donor match | Unrelated match |
|---|---:|---:|---:|
| Original | 11.15% | 20/918 (2.18%) | 25/918 (2.72%) |
| Other page | 46.49% | 799/4,547 (17.57%) | 112/4,547 (2.46%) |
| Empty page | 73.31% | 65/2,613 (2.49%) | 62/2,613 (2.37%) |

All table values and output counts below come from [blankwhose/pages.jsonl](results/20261228_151844_blankwhose/pages.jsonl). The original-strip records match [blank/pages.jsonl](results/20261228_145845_blank/pages.jsonl) exactly.

**Where the text appears.** Of 799 donor hits, 397 fell in row 2 and 263 in row 8. All 32 columns had hits, with 196 in columns 1–3 and 38 in column 32. Only 156 hits were isolated. No complete donor line appeared verbatim. Page 241’s second line was just 5 edits from the donor’s second line.

**Alignment and inserted lines.** Among answers with exactly 8 lines, comparing only 32-character lines directly by column gave 188/722 donor matches versus 20/722 unrelated. Exact donor stretches of at least 8 characters appeared in the corresponding output line on 13 pages for row 2 and 14 for row 8. Extra lines are unnecessary to explain the effect.

**Mechanism.** Batch order checks out. The donor is the preceding page within each batch, wrapping even in the final partial batch. The swap replaces both pooled and DeepStack features at fixed positions. Either pathway could carry the signal. The first right-edge token is a plausible source for row 2, and the bottom edge for row 8. The corner remains ambiguous. Right-only and below-only CERs of 10.92% and 12.62% measure benefits with different padding geometries. [Swap](lc/blank.py) [Patch order](lc/vlm.py) [Geometry](lc/phase.py) [Blank results](results/20261228_145845_blank/pages.jsonl)

**One extra condition.** Within each batch, use distinct donor rolls for the right column, bottom row and corner, reindexing the existing encoded features in both pathways. This requires one generation pass. Check which donor each output row follows. The entire original run took about 3.3 minutes by [config](results/20261228_151844_blankwhose/config.json) and [output](results/20261228_151844_blankwhose/pages.jsonl) timestamps.