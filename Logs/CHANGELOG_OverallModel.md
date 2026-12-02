# CHANGELOG: models/OverallModel.py (MultimodalModel)

## Round 1 -- output budget, optional router swap, state carry, token memory, `createEducationalAgent` (2026-10-18)

All changes are opt-in or leave the default behaviour untouched.
- **`max_output_len=256`** replaces the hard-coded `max_seq_len=20` of the `text_output` expert (training scripts pass `max_length` themselves and never used it; the assembled model cut every answer at 20 tokens).
- **`router_type="learned"|"fixed_sequence"`** (default `"learned"`): `"fixed_sequence"` uses `Logic.FixedSequenceRouter` (`CHANGELOG_Logic.md` Round 2). `_configure_router()` lets a router that owns the selection rule set up the registry after the experts are registered and again in `add_expert` / `remove_expert`; it does nothing for the learned router.
- **`forward`**: a router that declares `takes_turn` receives the step index, and one that declares `carries_state` receives the previous expert's output state from the second step on (the learned router keeps the original call, `self.router(combinedEnc)` at every step, which re-reads the unchanged latents and so discards a previous expert's refined state; recorded here, not changed). `T2T_DECODER_TOKEN_MEMORY=1` attaches the encoder's token-level output to the state for the text decoder.
- **`respond(text, ocr_image=None, vision_image=None)`**: one answer string.
- **`createEducationalAgent(dim, with_ocr=True, max_reasoning_steps=4)`**: `MultimodalModel(text_only=True, router_type="fixed_sequence")` plus the reasoning expert and, optionally, the OCR encoder; its registry is `[eos, text_output, reasoning]`, the same names and order as a `reasoning_to_text.py` run with `R2T_SELECTOR=fixed`, whose checkpoints therefore load into it.
**Verified**: `test_fixed_sequence.py` (25 tests; see `CHANGELOG_Logic.md` Round 2).
