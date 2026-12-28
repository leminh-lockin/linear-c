1. **MUST-FIX-BEFORE-TRAINING** — `lc/human2.py:55–64`, `lc/train2.py:18–25`. Inter renders `I` and `l` identically at 8×16 at both darkness settings. If selected, L aborts. Exclude duplicate atlases before ranking and preflight all three `start()` calls. Across all 43 faces, only Inter collided for L. The S512 starts passed.

2. **MUST-FIX-BEFORE-TRAINING** — `lc/train2.py:39,61–80`, `lc/e3.py:46`. The 25% decision falls at step 750, between validations at 600 and 900. Training continues automatically. Add a step-750 validation and pause for the specified S256 CER/loss check. Keep checkpoint eligibility identical across arms.

3. **CAN-WAIT** — `lc/test2.py:62–73,110–113`. Reference-guided edit alignment manufactures apparent information. On eight independent random outputs using `random_page(n,"independent-check",i,cells)` against validation IDs 0–7, Fano reported **0.278, 0.237, 0.172 bits/token** for L, S256, S512. L confusion reported **8.20**. Keep `sign_errors` as an edit diagnostic. For information estimates, decode positions from output alone, count missing positions as errors, and use independent-output controls. S needs explicit sign boundaries or a fixed output-only decoder.

4. **CAN-WAIT** — `lc/signs.py:96–102`, `lc/test2.py:62,112`. The Fano formula is correct for uniform symbols. Rejection excludes 62 S256 and 177 S512 signs at the first position and after a lone space. Actual page entropy per visual token is 31.987 and 35.986 bits. Use the sum of conditional log₂ allowed-set sizes for source entropy and subtract the Fano error term.

5. **CAN-WAIT** — `lc/test2.py:16–23,76–95`. An empty checkpoint set still produces a “complete” clean run. A typo in the stage still opens the test split. An H512 fit failure occurs after shared arms have generated. Validate stage, planned arm/seed set, checkpoint hashes and shapes first. Preflight every image before generation and reject duplicate clean access.

6. **CAN-WAIT** — `lc/test2.py:86–95`, `lc/pages.py:87–95`. The summary gives individual intervals only. Compute paired differences from saved rows after checking page IDs and references. Use H and same-seed L against S256, and H512 against S512 under the protocol’s 13:25 addition. `lc/final.py:18` strips spaces, so use `read2.score` for the primary CER.

7. **CAN-WAIT** — `lc/render.py:35–47`. Snapped baselines can crop the top. Lato-Medium, 1024×64, pitch 0.85, `snap=True` clipped validation pages 2, 16, 65, 75 and 94 at 18.75 px. Verdana at default settings clipped the left of `judgments` on page 58. Fit actual ink bounds at the rendered size and reserve overhang before rounding baselines.

8. **CAN-WAIT** — `lc/human2.py:38–43`, `lc/human3.py:21–35`. Both searches inherit word wrapping. Lato at squeeze 0.85 fits page 29 at 18 px with character wrapping versus 16.75 px by word. Try `by="char"` and small offsets on validation. Preserve word breaks where possible. I measured fit only, without GPU inference.

9. **CAN-WAIT** — `lc/render.py:56–60`. The 200 px metrics underestimate some 128 px cell extents. Verdana `g` loses one source row, about 14.8 fully inked pixels. Compute ascent and descent at 128 px before resizing. This affects human initialization.

10. **CAN-WAIT** — `lc/train2.py:29–34,73`, `lc/vlm.py:78–79`. Seed 0 random targets averaged **512/515/715 characters** and **393/226/249 answer tokens** for L/S256/S512. Per-character loss therefore weights about **0.768/0.440/0.348 tokens per character**. Keep the prescribed mix and report this difference alongside the S-only 36-glyph warm start. A matched-text control would isolate the sign-set effect.

11. **CAN-WAIT** — `lc/train2.py:42–53`, `lc/test2.py:16–23`. Resume checks omit corpus hashes, library versions and L’s 256-sign passage vocabulary. A changed corpus can silently mix old and new validation scores. Pin those inputs and verify the same manifest during checkpoint selection. Ordinary resume scheduling and earliest-minimum tie handling checked out.

12. **CAN-WAIT** — `lc/test2.py:31–33,95,117–129`. The other-page floor becomes the same page with `--pages 1`. Require at least two distinct references. The bill’s `prefill_s` includes vision encoding and first-token generation. Label it time to first token and report encoder time separately.

**Checked and sound.** Both seeds matched L/S256 English text and starts across all 12,000 slots each. S512 used the same starts with longer prefixes. Regenerated merges matched both saved vocabularies. All 1,804 validation passages round-tripped. Layout, padding, gradients, 64-token processing, capped CER and gain checked out. Validation gain reproduced at 1.412 and 1.757.

Train and validation shared no IDs, exact texts or normalized 200-character prefixes. The split code prioritizes later splits. I left the test file untouched, so December overlap remains unverified.