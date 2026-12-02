# Stage gates (2026-11-16)

A gate is a recorded acceptance test: a script measures the property the NEXT stage relies on, with a control that must fail when the property is absent, and writes `Logs/gates/<name>.json` (numbers, thresholds, the weights file it judged, by name and size). The next stage calls `stage_gates.require(...)` before it loads anything and stops with the command to run if the record is missing, failed, or for other weights. `STAGE_GATES=warn|off` for tests and mocks. Why: the first OCR encoder was accepted on its training loss; its output did not depend on the page (CHANGELOG_ocr_to_text.md Round 10).

| gate | measured by | property and threshold | control that must fail | enforced by |
|---|---|---|---|---|
| `ocr_encoder` | `ocr_read_pretrain.py` (end of the run; `--gate-only`) | output tokens vs a white page, relative L2 >= 0.20; same layout other letters >= 0.10; region CER <= 0.30 at >= 14 px (profile 10-24 px recorded); real pages >= 0.15 | CER with a white page or another page's tokens >= 0.80; a constant encoder fails (test) | `ocr_to_text.py`, `reasoning_to_text.py` (OCR phases) |
| `ocr_stage` | `eval_ocr_docvqa.py --stage-prefix P` | reads_pages (real page beats a white and a shuffled page by >= 0.03 ANLS, CI above 0, CE gap >= 0.15) and ocr_training_helped | the blank and shuffled pages ARE the controls | `reasoning_to_text.py` (`ocr_reason`: `_load_aligned`) |
| `reasoning_text` | `eval_reasoning_text.py` | reasoning helps: the better arm beats `cb` by >= 0.01 macro reward, paired CI above 0; names the chosen architecture | `cb` (no reasoning) is the control; a tie keeps TRM | `reasoning_to_text.py` (phases after the arms) |
| in-run: page gap | `ocr_to_text.py` (`PageTripwire`) | answer CE with the page vs a white page; stops (exit 4) at the 3rd evaluation if the gap < 0.05 nats | the white page | the stage itself |
| in-run: pretraining tripwire | `ocr_read_pretrain.py` | exit 3 after `--sanity-at` steps if the gap < 0.05 and the output moves < 0.02 | the white page | the pretraining itself |

Not built yet: `vision_encoder` (page-against-blank probe of the frozen image encoder), the image stage's controls, the RL phases' before / after check, the text encoder's input-sensitivity gate. The thresholds are mine and were fixed before any result.
