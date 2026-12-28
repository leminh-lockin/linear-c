I'll read the files first.
Now let me look at the `_face` function and glyph loading to ground the typographic suggestions in what the code actually does.
I have enough to ground every suggestion in the actual `render.page`/`cell` code. The `page` path is what `human2.draw` uses (the 475-char / 64-token passage). Letter width ≈ 8 px means `s * squeeze ≈ 8`.

## (1) Typographic settings the code cannot express now, ranked

At s·squeeze ≈ 8 px, the limits are stroke contrast after BOX downsampling, letter disambiguation, and vertical packing. `page()` currently exposes only `squeeze, pitch, dark, by, dx, dy`. Changes below are to `lc/render.py`.

1. **Font weight / stroke boldening.** At 8 px a BOX-downsampled regular stem is ~1 px of gray; a heavier axis survives resampling. `page` hardcodes the regular face via `_face(font, round(s*K))`, ignoring variable weight. Change: add `weight=None` param; in `page` set `f = _face(font, round(s*K))` then `if weight: f.set_variation_by_axes([weight])`. (`_face` already parses `@` weight but `page` can't request one.)

2. **Tracking / inter-letter spacing.** Touching glyphs at 8 px merge into blobs. No letterspacing control exists. Change: add `track=0.0` (em); in the draw loop replace `d.text(...)` with per-char advance: iterate chars accumulating `x += (width(font,c)+track)*squeeze*s*K`, drawing each with `anchor="ls"`. Also add `track` into `wrap`'s width sum and the fit test.

3. **Per-glyph minimum-width (disambiguate i/l/1, I/l).** `squeeze` is global, so thin glyphs shrink below 1 px. Change: add `floor_px` param; after computing `s`, when a glyph's `width(font,c)*squeeze*s < floor_px`, locally widen by drawing it at reduced squeeze (compute per-char squeeze `max(squeeze, floor_px/(width*s))`) in the same per-char draw loop as #2.

4. **Gamma / ink curve instead of linear `dark`.** `dark` is a linear multiply then clip; it crushes antialiased edges. Change: add `gamma=1.0`; replace `np.clip(np.asarray(ink)/255*dark,0,1)` with `np.clip((np.asarray(ink)/255)**gamma*dark,0,1)`.

5. **Hinting / pixel snapping of the baseline.** Baseline `dy + s*(up+...)` is fractional, so rows of text land on sub-pixel boundaries and blur. Change: add `snap=False`; when set, round the y origin to the K-grid: `y = round((dy+s*(up+i*pitch*tall)))*K` before passing to `d.text`.

6. **Ragged vs. justified / per-line squeeze.** One global `squeeze` wastes the short last line's width. Change: add `justify=False`; in `page`, after `wrap`, give each line its own `squeeze_i = min(squeeze_cap, room_em/line_em)` and render lines independently (loop already per-line; pass a per-line x-scale into the per-char draw).

7. **Asymmetric vertical metrics (cap-height fit, not font bbox).** `extent` uses `ASCII[1:]` extremes incl. descenders/`j`, so lines are spaced for rare glyphs, shrinking `s`. Change: add `metric="ascii"|"xcap"`; compute `up,down` from only the glyphs actually present in `text` (restrict the bbox set in `extent(font)` to `set(text)`).

8. **Trailing-whitespace trim affecting fit measurement.** `wrap` keeps the leading space of words (`by="word"`), inflating line em on wrapped lines whose leading space is invisible. Change: add `drop_leading_space=True`; in the fit `max(...)` use `l.lstrip()` width for continuation lines, and draw those lines at `x` offset 0 rather than carrying the space.

## (2) Real bugs / untested edge cases with a failing input

1. **`render.page` with `by="char"` and a char wider than `room` loops forever-ish / empties no line but overflows.** `wrap` only breaks `if cur and n+bare>room`; a single char wider than `room` is appended, so the width test `max(...) <= W-dx` fails for all `s` and `page` returns `(None,None)`. Failing input: `render.page("M"*1, "Verdana", W=4, H=128, by="char")` → `(None, None)` though text trivially fits at small `s`; the `s` loop floors at 5 px/em and never goes smaller. Untested: `by="char"` is never exercised in `tests/`.

2. **`render.cell` crashes on a string of only spaces longer than 1.** `text = string.strip(" ")` → `""` returns early, fine; but `string[0]==" "` with `len>1` sets `bar=3`, then `if not text: return ones` — the bar is silently dropped for `"  "`, and for a single `" "` (`len==1`) `bar=0` so the space-bar marker is lost. Failing input: `render.cell("  ", "UbuntuSansMono", 16, 16)` returns a blank cell with no bar, contradicting the "space signs have a bar" contract tested only for `" the"`.

3. **`render.page` divides by zero / negative width when `dx >= W`.** `room = (W-dx)/(s*squeeze)` and `im` width `round((W-dx)/squeeze*K)+8*K`; with `dx>=W` the room is ≤0, `wrap` puts everything on overflowing lines, and the resize `box=(0,0,(W-dx)/squeeze*K,H*K)` gets a non-positive width → PIL raises. Failing input: `render.page("hello world", "Verdana", W=512, dx=512)`. No test covers nonzero `dx`/`dy`.

I did not edit any files.
