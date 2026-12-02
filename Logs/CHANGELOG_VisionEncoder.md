# Changelog: models/Encoders/VisionEncoder.py

## Round 1 -- context residual scale (default unchanged)

**Why**: the untrained spatial-context blocks collapse the image features. Measured on 16 real
images, the image-mean cosine of the patch features goes from 0.34 after the stem to 0.82 after
the three `RoPEEncoderLayer` blocks (see `CHANGELOG_enc_pre.md`, Round 12). The CLS token then
carries no image-specific information at initialization. A full ReZero start (zeroing every
block's residual output) restores the patch diversity (0.61) but makes the CLS identical across
images (cosine 1.0), so it is not the fix alone.

**Change**:
- `RoPEEncoderLayer(..., resid_scale=1.0)`: each block computes `x + resid_scale * attn(...)`
  and `x + resid_scale * mlp(...)`. The scale is a plain float attribute, not a parameter, so the
  state-dict keys are unchanged.
- `RoPETransformerEncoder(..., resid_scale=None)`: `None` reads `ENC_PRE_CONTEXT_RESID_SCALE`,
  default 1.0. The default reproduces the existing forward pass exactly, since `1.0 * x` is exact
  in float.
- `import os` added (used only for that environment read).

**Verified**: `test_vision_resid.py` (MLenv), 7 of 7 OK:
- the default is 1.0, and the environment variable is read when the argument is None;
- an explicit argument overrides the environment;
- the state-dict keys are identical for scale 0 and 1;
- scale 0 gives an exact identity through the block stack;
- scale 1.0 matches the original formula exactly (`x + attn(norm1(x))`, then `x + mlp(norm2(x))`);
- a smaller scale moves the features less.

**Not verified**: whether a scale between 0 and 1 keeps the CLS informative during training. That
is what the residual-scale arms test (`test_sinkhorn_eps.sh`, `ENC_PRE_CONTEXT_RESID_SCALE`).
