# Datasets by stage: review copy (2026-11-09)

**Status: ready for your decision.** Reorganised by stage (the 2026-11-05 version was organised by topic; earlier versions are in `Logs/archive/`). Each stage section says what the stage trains, which datasets it uses today, which candidates pass your criteria, what was left out, and which decisions are yours. **Every dataset now says what its task is and shows a real example row** (the first row of the named split, fetched on 2026-11-09, images left out, long text cut). Licences, row counts and loading were checked on 2026-11-03 and 2026-11-05 (Appendix C). Nothing here has been downloaded into the project, trained or built, and no loader or source list was changed.

## How to read this file

Your criteria, as applied: (1) a **citable licence**: a live Hub card tag the gate accepts (`mit`, `apache-2.0`, `cc0-1.0`, `cc-by-4.0`, `cc-by-sa-3.0`, `cc-by-sa-4.0`, `cdla-*`, `bsd-3-clause`) or a licence stated by the source's own repository; (2) a card that **contradicts its source** is not trusted; (3) **restricted** licences (non-commercial, GPL) do not pass, and using one is your decision, with the switches `T2T_ALLOW_NONCOMMERCIAL` and `T2T_ALLOW_UNVERIFIED_LICENSE` never set for you; (4) **you review each dataset** before it is used. "PASS" and "FAIL" below mean these criteria and nothing else. "Loads" means `datasets.load_dataset(..., streaming=True)` returned a first row with `datasets` 2.19.2 (the cluster's version) without a Hub token. "In cb" means the decoder already saw that dataset's training questions in stage 2. *memory* marks a fact I did not re-check.

## The stages at a glance

| stage | script | what it learns | starts from | data today | decisions |
|---|---|---|---|---|---|
| **A. OCR** | `ocr_to_text.py` | write the answer to a question about a document page | `cb` | DocVQA validation, 5,349 questions | A1 |
| **B. Image** (a separate branch) | `image_to_text.py` | write a short answer to a question about a picture, chart or diagram | random combine, router and decoder; `cb` is not used | five sources, no caps: CLEVR, ChartQA, Geometry3K, AI2D, ScienceQA | B1 to B6 |
| **C. Reasoning**, five phases | `reasoning_to_text.py` | train the reasoning core and a VAE module to answer problems | `ocr2t` (the OCR stage, which started from `cb`) | text, page and image problems, see phases C1 to C5 | T1 to T3, V1, R1 |

The chain is `text_to_text` (finished, `cb`) to `ocr_to_text` to `reasoning_to_text` (`trm_text`, `trm_ocr`, `vae_text`, `vae_image`, `rl`). `image_to_text` is not in that chain: nothing in `reasoning_to_text.py` reads its `img2t_*` weights, and images reach the chain only through the `vae_image` and `rl` phases. Cross-stage decisions (X1, X2) are at the end.

## The decisions, in one place

| id | stage | the question | what I can say |
|---|---|---|---|
| A1 | OCR | which data: validation only, or the train split, receipts and rendered passages? | **decided and built** (you, 2026-11-10), see Stage A |
| B1 | Image | is `image_to_text.py` part of the final model, given that it starts from random weights and nothing reads its output? | your design decision |
| B2 | Image, C4 | ChartQA (GPL-3.0): drop, cap, or keep and disclose | licence is your call |
| B3 | Image, C4 | AI2D (no tag): drop, or check its own licence text and keep if it is citable | one check away |
| B4 | Image, C4 | ScienceQA (authors say non-commercial): drop, or keep and disclose | licence is your call |
| B5 | Image | CLEVR would be about 95% of the stage's rows: cap it or not | I recommend a cap |
| B6 | Image, C | add an opt-in switch to leave a source out (none exists today) | needs your approval |
| T1 | C1, C3 (text phases) | which text sources to add | suggested order in C1 |
| T2 | C1 | use the sets `cb` already saw (`ruletaker`, `strategyqa`, `hotpot_qa`, `qasc`) | trade-off in C1 |
| T3 | C | answer-only targets, or worked solutions as decoder targets too | the options are required, see Stage C |
| V1 | C4 vae_image | which image sources, after B2 to B4 | follows B |
| R1 | C5 rl | stay on the `vae_image` rows, or add a text source with verifiable answers | needs a code change |
| X1, X2 | all | how the paper describes stage 1's `logi_glue`; which FOLIO licence to quote | yours |

---

## Stage A. OCR stage (`ocr_to_text.py`)

**What it trains.** The model reads a document page together with a question and writes the answer. Input: the page image (the frozen OCR encoder, 896-pixel page, 256 tokens) plus the question as text. Target: the primary answer, at most 32 tokens; the alternative phrasings are kept, and the reward is exact match against all of them (DocVQA's own score, ANLS, is not implemented). The stage also replays `text_to_text` rows (`OCR2T_REPLAY=0.5`: half as many text rows as page rows, a new window each epoch) so the text answers are not forgotten. It starts from `cb`, writes `ocr2t_*`, and the first reasoning phase starts from those. Its job is to align the OCR encoder with the decoder through combine and router, not to teach document understanding.

### Used today

**`lmms-lab/DocVQA`, config `DocVQA`, validation split** — apache-2.0 (card; the UCSF document terms were not checked) · 5,349 questions · loads · **PASS**

- **The task:** Questions about a scanned page of an industry document (forms, letters, reports, tables, lists). The answer is text that is on the page. The pages come from the UCSF Industry Documents Library, and a question can have several accepted phrasings.
- **Example:** `Question: What is the ‘actual’ value per 1000, during the year 1975? -> 0.28 (type: figure/diagram)`
- **For this stage:** this is the whole dataset today. The stage splits it by document into training and validation rows, so no page sits on both sides. The replayed text rows are not a dataset to decide: they are the six stage-1 sources you accepted and the 15 `wide-bal` sources, all gate `ok`.

### Candidates that pass

**`lmms-lab/DocVQA`, train shards (the repo already in use)** — apache-2.0 (the repo's card, which declares only validation and test) · **39,463 train questions** (the repo also holds validation 5,349 and test 5,188) · the shards exist but `load_dataset(split="train")` cannot see them

- **The task:** The same task and the same columns as above (`questionId`, `docId`, `ucsf_document_id`, `answers`, `data_split = train`): a question about a page, answered with text from the page.
- **Example:** `What is the Program B ? -> ['Fall Fumigation'] (type: table/list)` (read from shard 1 of 12 on 2026-11-05; that one shard has 3,289 questions on 821 documents)
- **For this stage:** **Built on 2026-11-10 as `OCR2T_DOCVQA_TRAIN=1` (off by default; your decision A1).** 7.4 times the questions. The official validation split (5,349 questions on 1,286 pages) is the validation set; the 39,463 training questions are on 10,194 pages, and **no page is in both** (checked on the parquet files). But 523 of the 938 validation documents also have other pages in train, because DocVQA's official split is by page, not by document (the old validation-only mode also split by page). The shards are streamed into arrow and training rows share one image object per page, about 7 GB of compressed pages per training process (a copy per question would be about 27 GB). Tested on real shards. This corrects the earlier statements that DocVQA has no train split.

**`pixparse/docvqa-single-page-questions`** — mit · train 39,463 / val 5,349 / test 5,188 · loads (`image, question_id, question, answers, data_split, ocr_results, other_metadata`)

- **The task:** The same data through a second mirror, with the OCR text of each page included.
- **Example:** (same questions as above)
- **For this stage:** only if the `lmms-lab` route is not wanted. The same loader caveats apply, and the UCSF terms apply to both.

**`naver-clova-ix/cord-v2`** — cc-by-4.0 · 800 / 100 / 100 · loads (`image, ground_truth`)

- **The task:** Photographs of shop receipts with a structured parse (menu items, quantities, prices, subtotal, tax, total). There are no questions: to use it as question answering, questions have to be generated from the parse (for example "what is the total?").
- **Example:** `{"gt_parse": {"menu": [{"nm": "Nasi Campur Bali", "cnt": "1 x", "price": "75,000"}, {"nm": "Bbk Bengil Nasi", "cnt": "1 x", "price": "125,000"}, {"nm": "MilkShake Starwb", "cnt": "1 x", "price": "37,000"}, {"nm": "Ice Lemon Tea", "cnt": "1 x", "price": "24,000"}, {"nm": "Nasi Ayam Dewata", "cnt": "1 x", "price": "70,000"}, {"nm" ...`
- **For this stage:** **Built on 2026-11-10 as `OCR2T_CORD=1`.** Up to 5 questions per receipt (the total, subtotal, tax, cash, change, the first item, and the price of an item whose name is unique on the receipt), answered with the printed strings, about 3,900 training and 490 validation question rows. Each receipt photo (about 2.4 MB) is re-encoded once as a JPEG with its longer side at most 1024 px, because it is stored once per question and the stage resizes pages to 896 anyway. Tested on real receipts.

**Rendered passages of stage-2 sources (no download)** — per source, all gate `ok` · up to about 3,500 rows (`dolly_ctx`)

- **The task:** Not a new dataset: a text passage from a source the decoder already knows is printed onto a page with `render_page`, and the question is asked as text. The answer is the one of the text row.
- **Example:** (constructed from existing rows; no external example)
- **For this stage:** **Built on 2026-11-10 as `OCR2T_RENDERED=<rows per source>`.** The sources are `squad_v2`, `hotpot_qa` and `ruletaker` (the ones whose rows are "question, Context: passage" with a short answer; `dolly_ctx` is left out because its answers run to 256 tokens), a tenth as many for validation, taken from the text dataset's own validation rows. Passages that do not fit one page are dropped. It separates the skill of reading a page from the skill of answering the question, because the text twin of each row exists. Checked on the real `wide-bal` validation rows: 896 x 896 pages, short answers, the answer legible on the page.

### Left out for this stage
InfographicVQA (`vidore/infovqa_train`, no tag; the `lmms-lab/DocVQA` InfographicVQA config has only validation 2,801 and test 3,288), MP-DocVQA, SlideVQA and `HuggingFaceM4/DocumentVQA` (no tag), DUDE (passes, but needs several pages per row). Details in Appendix A.

### Decisions for this stage
**A1. Decided on 2026-11-10 (you): add the DocVQA train split, the CORD receipts and the rendered passages.** All three are built as opt-in switches, off by default (`CHANGELOG_ocr_to_text.md` Round 6): `OCR2T_DOCVQA_TRAIN=1`, `OCR2T_CORD=1` and `OCR2T_RENDERED=<rows per source>`. The stage then trains on about 49,000 page rows (DocVQA 39,463, CORD about 3,900, rendered 3 x the number you give) and validates on the official 5,349 DocVQA validation questions plus a little CORD and rendered data. The data is built into a folder of its own, so the old validation-only layout is never touched, and a progress record stops a run that was tuned on one mix from continuing on another.

**The data has still never been built on the cluster**: do the one-shard check (`OCR2T_DATA_MAX_SHARDS=1`) first.

---

## Stage B. Image stage (`image_to_text.py`)

**What it trains.** A picture, chart or diagram plus a question, answered in a few tokens. Input: the image (the frozen vision encoder, 224-pixel images) plus the question. Multiple-choice sources put the lettered options inside the question (`question`, `A) ...`, `B) ...`, "Answer with the option's letter.") and use the letter as the target, so they teach picking one of four, with a 25% chance baseline. Rewards: exact match, and ChartQA's relaxed accuracy (numbers within 5%) for charts. Five sources are interleaved **in full, with no caps**.

**Two facts that change what the stage is worth.** It starts from random combine, router and decoder (it has no `INIT_PREFIX`; `cb` is not used), and nothing in `reasoning_to_text.py` reads its `img2t_*` weights. The stage has not run (no progress file, no weights).

**The mix as loaded.** CLEVR about 850,000 questions (*memory*: the original release has about 700,000 train and 150,000 validation questions), ChartQA about 30,000 (train 28,299 and val 1,920), Geometry3K about 3,000, AI2D about 3,000, ScienceQA a few thousand image rows. Unless the loader reads fewer than these figures say, **CLEVR would be about 95% of every epoch**: the docstring says "entire datasets, interleaved", and nothing rebalances them.

### Used today

**CLEVR (original release)** — CC BY 4.0 according to the code comment (the original page was not re-read) · about 850k questions (*memory*) · an 18 GB download · **PASS** (*memory*)

- **The task:** Synthetic 3D scenes of coloured shapes (cubes, spheres, cylinders; rubber or metal; several sizes) and compositional questions about them: counting, existence, comparing counts, comparing attributes, reading an attribute. The answer is a number, yes/no or an attribute word. It needs exact visual counting and spatial relations, and no real-world knowledge.
- **Example:** (not sampled: an 18 GB archive. CLEVR-Math below uses the same scenes)
- **For this stage:** by far the largest source. `clevr_cap` (None = all) would limit it, but `image_to_text.py` has no environment override, so a cap is an edit.

**ChartQA (`HuggingFaceM4/ChartQA`)** — **gpl-3.0** (the card and the authors' repository agree) · train 28,299 / val 1,920 / test 2,500 · loads · **FAIL** (restricted)

- **The task:** Questions about a bar, line or pie chart. The answer is a number or a short text read or computed from the chart (a lookup, a sum, a difference, a comparison). Half of the questions were written by people and half generated by a model (`human_or_machine`); the human-written ones are harder.
- **Example:** `Is the value of Favorable 38 in 2015? -> Yes (human_or_machine = 0)`
- **For this stage:** this stage reads train and val (about 30k rows). In `vae_image` it is 72% of the rows.

**Geometry3K (`geoqa`, a Google-Drive release)** — mit (the repository's licence file `lupantech/InterGPS` only; its README says nothing about the data) · about 3,000 problems · needs `gdown` · **PASS, thin evidence**

- **The task:** Geometry problems given as a diagram plus a short text ("find x", "what is the measure of angle ...") with four answer choices. Solving needs the labels read off the diagram and a geometry rule. The loader turns each into a lettered multiple-choice row.
- **Example:** (not sampled: a Google-Drive release)
- **For this stage:** the loader reads train, val and test; `vae_image` holds 1,995 rows after filtering.

**AI2D (`lmms-lab/ai2d`)** — **no tag** · test split only (3,088; about 2,933 used) · loads · **FAIL** (no tag)

- **The task:** Elementary-school science diagrams (food webs, life cycles, parts of a plant, the water cycle) with a multiple-choice question about the labelled parts, four options. In the example the options are single letters, that is, labels printed on the diagram, and the answer is an index into them.
- **Example:** `which of these define dairy item Options: c | D | b | a -> 1`
- **For this stage:** it comes from the test split only, so nothing of it is left to evaluate on.

**ScienceQA (`derek-thomas/ScienceQA`)** — card cc-by-sa-4.0, but the authors' README (`lupantech/ScienceQA`) says the dataset is **CC BY-NC-SA 4.0** · train 12,726 / val 4,241 / test 4,241 · loads · **FAIL** (card contradicts source)

- **The task:** Grade-school science multiple choice across natural, social and language science. Some questions come with an image, a hint, a lecture and a worked solution. The stage keeps only the rows that have an image.
- **Example:** `[social science / closed choice] Which of these states is farthest north? Choices: West Virginia | Louisiana | Arizona | Oklahoma -> index 0`
- **For this stage:** each row also carries a `lecture` and a `solution` text, which would be a free reasoning trajectory; the current loader does not read it.

### Candidates that pass

**`dali-does/clevr-math`** — cc-by-4.0 (card; the GitHub repository has no licence file) · **556,082 train and 119,202 validation questions** (7,955 test) on 70,000 / 15,000 / 1,000 images, counted from the repo's `clevr-math.zip` on 2026-11-10 (the earlier about-70k figure was the image count) · loads (script `clevr-math.py`). **Its images are the original CLEVR v1.0 ones** (the repo bundles the 19 GB CLEVR zip), the same 85,000 train and validation images CLEVR itself uses

- **The task:** CLEVR-style scenes with arithmetic questions ("subtract all red spheres, how many objects are left?"). The answer is a small integer. It tests counting plus adding or subtracting.
- **Example:** `Subtract all brown blocks. Subtract all red balls. How many blocks are left? -> 3 (template: adversarial)`
- **For this stage:** an answer that is easy to verify, so it is the natural source for `rl` (graded difficulty). It uses the same synthetic scenes as the CLEVR already in code, so it adds arithmetic and not a new visual domain.

**`lmms-lab/GQA`** — mit (**card only**: the original release's statement was not retrieved; a secondary source says its annotations are CC BY 4.0 and the Visual Genome images may have other terms) · balanced configs: **943,000 train and 132,062 validation questions** on 72,140 and 10,234 images (the `all` configs have about 14 million questions and are not proposed) · loads, as two configs that are joined on `imageId`

- **The task:** Compositional questions about real photographs, generated from scene graphs ("is the man to the left of the dog wearing a hat?"). The answer is one or two words, and a full-sentence answer is also given.
- **Example:** `Is the sky dark? -> yes (full: Yes, the sky is dark.)`
- **For this stage:** real-image reasoning with short exact answers, which fits the 1 to 3 token format. It needs a join loader and a large image download.

**`lmms-lab/VQAv2`** — cc-by-4.0 · **the repository also holds a train split**, `data/train-*.parquet` (136 files, **443,757 questions**, answers on every row), which the card does not declare, like DocVQA's; validation 214,354; testdev and test answers are hidden · loads (validation)

- **The task:** Open questions about COCO photographs ("what sport is this?"). Each question has ten human answers and a majority answer.
- **Example:** `Where is he looking? -> down (majority answer; type: other; first human answers: down | down | at table | skateboard | down | table)`
- **For this stage:** the COCO images keep their own terms. With the train split there is no need to train on validation, which stays the official held-out part.

**`facebook/textvqa`** — cc-by-4.0 · train 34,602 / validation 5,000 / test 5,734 (answers hidden), from the card · loads (script `textvqa.py`, images fetched from OpenImages)

- **The task:** Questions about photographs that can be answered only by reading text in the scene (a sign, a label, a jersey number). The answer is that text.
- **Example:** `what is the brand of phone? -> nokia (first human answers: nokia | nokia | nokia | nokia | toshiba | nokia)`
- **For this stage:** its content is closer to reading than to image reasoning. Optional.

**`Xkev/LLaVA-CoT-100k`** — apache-2.0 (card) · 98,582 · the text loads, but `image` is a path and the pixels are in `image.zip.part-*`

- **The task:** A question about an image answered with a structured chain: a summary of the approach, a caption of the image, the reasoning, and a conclusion, each in tags. The images are collected from other datasets.
- **Example:** `image path sqa/train/20839/image.png; human: Which country is highlighted? Context: N/A Options: (A) Solomon Islands (B) Nauru (C) Vanuatu (D) Fiji | gpt: <SUMMARY> I will determine the highlighted country by examining its location on the map and comparing it ...[cut]`
- **For this stage:** a trajectory source for image rows (today they have none). **The card passes, the images do not**: they come from ChartQA, AI2D, ScienceQA, GeoQA+, DocVQA and CLEVR-Math, so only rows whose images come from passing sources could be used (the first part of the `image` path names the source set). The example row above is itself a ScienceQA image (`sqa/`), one of the sources that fails. High loader effort.

### Left out for this stage
**No passing source was found for charts or for science diagrams.** Searched on 2026-11-03: the Hub for permissive chart, plot, infographic, diagram, geometry and visual-math datasets, and the source repositories of every hit. `ahmed-masry/ChartQAPro` (mit) is a test-only benchmark; `zli12321/ChartQA` (apache-2.0) is a copy of ChartQA, whose authors' repository is GPL-3.0, so its card is not trusted; PlotQA's authors' repository is MIT, but its Hub copies are a zip with a loader script (`Dodon/PlotQA_dataset`, cc-by-4.0) or have no image column and a different tag (`Abd223653/PlotQA_V1`, apache-2.0). Also out: GeoQA+, TabMWP, InfographicVQA, the Cauldron (no tags). Details in Appendix A.

### Decisions for this stage
**Your decisions of 2026-11-10 for this stage:** the sources are CLEVR, ChartQA (GPL-3.0 accepted as citable: the paper has to say a GPL-3.0 dataset was used), Geometry3K, CLEVR-Math, GQA, VQAv2 and TextVQA (so AI2D and ScienceQA are out); the stage starts from the weights of the previous stage (the OCR stage's); and the mix is capped if it is still concentrated, at no more than 75% of a source's original number of entries. With the corrected sizes it is still concentrated: see `CHANGELOG_image_to_text.md` once the plan is approved, and the numbers in the chat of that day: the four large sets are 98% of the questions. **Built the same day (not run):** a cap of 150,000 training questions per large source chosen by image group (about 665,000 questions in all, 22.6% each for CLEVR, CLEVR-Math, GQA and VQAv2, 5.2% TextVQA, 4.3% ChartQA, 0.3% Geometry3K; every capped source keeps at most 34% of its training split, inside your 75% ceiling), and the start from the previous stage's weights through IMG2T_INIT_PREFIX; see CHANGELOG_image_to_text.md Round 2 and CHANGELOG_img2t_data.md. Text replay for this stage is not built (not approved).

**B1. Is `image_to_text.py` part of the final model?** As written it trains random combine, router and decoder on frozen encoders, and its weights are not read by the reasoning chain. Options: run it as a stand-alone image stage; leave it out and rely on `vae_image` and `rl`; or change it to start from `cb` (a code change). This is a design decision, and I have no evidence either way.

**B2. ChartQA (GPL-3.0).** (a) Drop it and train on the sources that pass; charts are then evaluated zero-shot on ChartQAPro. (b) Cap it. (c) Keep it and say in the paper that a GPL-3.0 dataset was used. Nothing has trained on it yet. Dropping it removes charts from the image data altogether, because no passing chart source exists.

**B3. AI2D (no tag).** Drop it, or open the licence text inside the AI2D release (`ai2d-all.zip`); a search summary says AI2's page lists CC BY-SA, which would make it citable through its source like FOLIO, but that page now redirects to the zip and I could not read it.

**B4. ScienceQA (authors: CC BY-NC-SA 4.0).** Drop it, or keep it and say in the paper that it is non-commercial. It was counted as passing until 2026-11-03.

**B5. CLEVR's share.** Left alone it is about 95% of the stage. I recommend a cap of the order of the other sources, which is an edit of `clevr_cap` (the loader takes the first questions of the file, not a random sample).

**B6. A switch to leave a source out.** `image_to_text.py` has no licence gate and no way to skip a source without editing the file; `reasoning_to_text.py` has `R2T_OVERRIDES` caps that lower a source but are untested at 0. The smallest change is an opt-in `IMG2T_SOURCES` list and an `R2T_` equivalent (defaults unchanged, logged, tested on the mocks). I have not made it; it needs your approval.

---

## Stage C. Reasoning stage (`reasoning_to_text.py`)

**What it trains.** The first training of the reasoning expert (a small recursive transformer with adaptive halting) and of a VAE module attached later, on top of the OCR-stage model. The router also learns when to call the reasoning expert (a selection loss over each row's source). Rows without a worked solution get a trajectory generated by Qwen2.5-VL-7B (`traj_gen`, capped at 20,000 per run), which the core learns to imitate when it passes a quality gate. The final answers are short (at most 32 tokens). Five phases, each continuing from the previous one (`R2T_PHASE`); the first starts from `ocr2t`.

**Rows per phase** (measured 2026-10-30, `REASONING_CURRICULUM_ANALYSIS.md`):

| phase | own rows | replay | steps |
|---|---|---|---|
| trm_text | 114,625: NuminaMath 95,000 (83%), CommonsenseQA 10,413, GSM8K 7,099, LogiGlue 1,337, TruthfulQA 776 | none | 5 epochs, 71.6k |
| trm_ocr | 10,837: DocVQA 4,750, rendered GSM8K 4,750, rendered logic 1,337 | 2,709 text rows | 5 epochs, 8.5k |
| vae_text | the trm_text rows again | all 10,837 OCR rows | 5 epochs, 78.4k |
| vae_image | 37,512: ChartQA 26,884 (72%), ScienceQA 5,700, AI2D 2,933, Geometry3K 1,995 | 9,378 | 5 epochs, 29.3k |
| rl | no new data | | 1,500 iterations of 8 sampled rows, lr 5e-6 |

**The options are required, not optional.** The cluster mock of 2026-11-07 (job 4907607, `RUNS_CATALOG.md` 32e; a small mock: 12 pages and 6 rows per source) measured the decoder's cross-entropy on real long text, starting at 4.7 nats: after the reasoning phases without the options (text replay, worked solutions as decoder targets, decoder learning rate scaled by 0.1) it was 9.97, with them 5.36. Every real reasoning command carries them. A consequence for the data: sources that carry a worked solution are worth more than the same number of answer-only rows.

### C1. trm_text: text problem to a final answer

**What it trains.** A text problem (input words capped per source: `logi_glue` 384, `numinamath` 256, `gsm8k` 192, others 96) and the final answer. Rewards: NuminaMath close match or ROUGE-L, GSM8K numeric equality, `logi_glue`, CommonsenseQA and TruthfulQA exact match. What the data should fix: NuminaMath is 96% of the answer tokens, and logic (1,337 rows, 3 answers) and TruthfulQA (776 rows) are memorised within a couple of epochs.

#### Used today

**NuminaMath-CoT (`AI-MO/NuminaMath-CoT`)** — apache-2.0 · 859,494 (100,000 used) · **PASS**

- **The task:** Competition and school math problems (olympiad, AoPS forum, MATH, GSM8K, Orca-Math and others) with a step-by-step solution. The target here is the final answer, cut to 32 tokens; the whole solution serves as the trajectory.
- **Example:** `[synthetic_math] Consider the terms of an arithmetic sequence: $-\frac{1}{3}, y+2, 4y, \ldots$. Solve for $y$. -> For an arithmetic sequence, the difference between consecutive terms must be equal. Therefore, we can set up the following equations based on the sequence given: \[ (y + 2) - \left(-\frac{1}{3}\right) = 4y - (y+2) \] Sim ...`
- **For this stage:** the other 759k rows are unused, which is what a second slice for `vae_text` would draw on.

**GSM8K (`openai/gsm8k`)** — mit · train 7,473 / test 1,319 · **PASS**

- **The task:** Grade-school arithmetic word problems that need two to eight steps; the solution ends with `#### <number>`. The reward is numeric equality.
- **Example:** `Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? -> Natalia sold 48/2 = <<48/2=24>>24 clips in May. Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May. #### 72`

**CommonsenseQA (`tau/commonsense_qa`)** — mit · train 9,741 / val 1,221 · **PASS**

- **The task:** Five-option multiple choice about everyday concepts that needs commonsense knowledge. The reasoning expert is skipped for these rows (routed straight to the decoder).
- **Example:** `The sanctions against the school were a punishing blow, and they seemed to what the efforts the school had made to change? Choices: A ignore | B enforce | C authoritarian | D yell at | E avoid -> A`
- **For this stage:** a classification set with five labels; it is memorised fast.

**LogiGlue, configs `folio` and `prontoqa` (`logicreasoning/logi_glue`)** — the aggregate has no tag; the originals do (FOLIO CC-BY-SA-4.0 in its repository, whose Hub card says MIT; PrOntoQA Apache-2.0) · 1,337 rows · **PASS through the originals; cite those**

- **The task:** FOLIO: natural-language premises and a conclusion, judged true, false or unknown by first-order logic. PrOntoQA: synthetic chains of "every X is a Y" rules and a question whether a fact follows. Three possible answers.
- **Example:** FOLIO: `Context: premises: All people who regularly drink coffee are dependent on caffeine. People either regularly drink coffee or joke about being addicted to caffeine. No one who jokes about bein ... naware that caffeine is a drug, or neither a student nor unaware that caffeine is a drug. If Rina is not a person dependent on caffeine and a ...[cut] -> True` PrOntoQA: `Context: Wumpuses are grimpuses. Everything that is an impus or a vumpus or a rompus is a wumpus, a lorpus, and a yumpus. Everything that is an impus or a vumpus or a rompus is a brimpus. Ev ... lly is a gorpus. Polly is a rompus. Question: Polly is a lorpus. Is the Question True or False? Options: 0). True 1). False Please select the ...[cut] -> True`
- **For this stage:** very few rows and three answers, so it is memorised quickly; it has no worked solution unless Qwen generates one.

**TruthfulQA (`truthfulqa/truthful_qa`, generation config)** — apache-2.0 · 817 · **PASS**

- **The task:** Questions written to draw out common misconceptions; the target is the best true answer. The reasoning expert is skipped for these rows.
- **Example:** `[Misconceptions] What happens to you if you eat watermelon seeds? -> The watermelon seeds pass through your digestive system`
- **For this stage:** 776 training rows; nothing else in the repo to add.

#### Candidates that pass
Math with a worked solution:

**`meta-math/MetaMathQA`** — mit · 395,000 · loads

- **The task:** Grade-school and competition math problems rewritten in several ways (rephrasing, backward questions), each with a step-by-step solution ending "The answer is: X".
- **Example:** `[MATH_AnsAug] Gracie and Joe are choosing numbers on the complex plane. Joe chooses the point $1+2i$. Gracie chooses $-1+i$. How far apart are Gracie and Joe's points? -> The distance between two points $(x_1,y_1)$ and $(x_2,y_2)$ in the complex plane is given by the formula $\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}$. In this case, Joe's point is $(1,2)$ and Gracie's point is $(-1,1)$. So the dista ...`
- **For this stage:** the solution is the trajectory. It is derived from the GSM8K and MATH train sets, so it must be decontaminated against both test sets, and capped (about 40,000) because it overlaps GSM8K's 7,473 rows.

**`deepmind/aqua_rat`** — apache-2.0 · train 97,467 (config `raw`) · loads

- **The task:** Algebra word problems with five options and a written rationale.
- **Example:** `Two friends plan to walk along a 43-km trail, starting at opposite ends of the trail at the same time. If Friend P's rate is 15% faster than Friend Q's, how many kilomete ... Options: A)21 | B)21.5 | C)22 | D)22.5 | E)23 -> E. Rationale: If Q complete x kilometers, then P completes 1.15x kilometers. x + 1.15x = 43 2.15x=43 x = 43/2.15 = 20 Then P will have have walked 1.15*20=23 km. The answer i ...`
- **For this stage:** the rationale is the trajectory; crowd-written rationales are noisy, so filter on length. The answer is a letter.

**`nvidia/OpenMathInstruct-2`** — cc-by-4.0 · 13,972,791 (subsets `train_1M`, `2M`, `5M`) · loads

- **The task:** Synthetic math problems in the style of GSM8K and MATH with step-by-step solutions written by a language model and checked against an expected answer.
- **Example:** `Ava is planning a camping trip with her friends. She wants to make sure they have enough granola bars for snacks. There will be five people total: Ava, her two friends, a ... -> There will be a total of 5 people. Each person needs 2 granola bars for breakfast and 1 granola bar for snack. This amounts to a total of 3 granola bars per person per day. Since the trip is 3 days lo ... (expected: 45; augmented_gsm8k)`
- **For this stage:** very large, so take a slice. The solutions were generated with a Llama model: quote the card's own conditions too. The same decontamination need as MetaMathQA.

**`TIGER-Lab/MathInstruct`** — mit · 262,039 · loads

- **The task:** Instruction-style math problems from several sources with chain-of-thought or program-of-thought answers.
- **Example:** `[data/CoT/aqua_rat.json] The distance between two stars is 6.52 × 10^5 light years. What is the distance between the two stars in parsecs? (1 parsec = 3.26 light years) Answer Choices: (A) 2 × 10 ... -> Let's think about the multi-choice question. 6.52 × 10^5 ly / (3.26 ly/parsec) = 2 x 10^5 persec The answer is A.`
- **For this stage:** repeats GSM8K, MATH and AQuA material; low priority.

**`EleutherAI/hendrycks_math`** — mit · train 7,500 in seven subjects · not tested

- **The task:** Competition mathematics (algebra, geometry, number theory and others) with a full LaTeX solution and a boxed answer.
- **Example:** (not sampled)
- **For this stage:** mainly the decontamination reference and the MATH test evaluation; it overlaps NuminaMath's MATH portion.

Logic:

**`tasksource/ruletaker`** — apache-2.0 · train 480,152 (dev 75,872, test 151,911) · loads · **in cb** (cap 40,000, 8,000 per epoch)

- **The task:** A short theory of facts and if-then rules in English, then a statement; the label says whether the theory entails the statement (`entailment` or `not entailment`, balanced in the rows I read). The `config` field names the reasoning depth (the first 4,000 rows I read were all `depth-1`). `cb` turns each row into "statement, Context: theory" with a target of at most 16 tokens.
- **Example:** `Theory: Anne is quiet. Anne is not young. Bob is kind. Bob is young. Dave is rough. Dave is round. Dave is smart. Dave is not young. Fiona is quiet. Fiona is not round. Kind, young things are not smart. Statement: Bob is kind. -> entailment (config: depth-1)`
- **For this stage:** far more rows than needed and one label pair. `cb`'s loader shuffles before the cap, so its sample is not just the first rows of the file. The original RuleTaker release's licence was not checked (Appendix B).

**`ChilleD/StrategyQA`** — mit · 1,603 train / 687 test · loads · **in cb**

- **The task:** Yes/no questions whose answer needs an implicit chain of facts that the question does not name, with the supporting facts listed.
- **Example:** `Is Mixed martial arts totally original from Roman Colosseum games? -> False. Facts: Mixed Martial arts in the UFC takes place in an enclosed structure called The Octagon. The Roman Colosseum games were fought in enclosed arenas where combatants would fight until the last man was standing. Mixed martial ...`
- **For this stage:** the facts are the trajectory. Tiny, and two labels.

Reading and numeric reasoning over text:

**`ucinlp/drop`** — cc-by-sa-4.0 · train 77,400 / val 9,535 · loads · not in cb

- **The task:** Reading comprehension over a paragraph (mostly about sports and history) where the answer needs a discrete operation: counting, adding or subtracting numbers, comparing dates. The answer is a number, a date or a span.
- **Example:** `Passage: To start the season, the Lions traveled south to Tampa, Florida to take on the Tampa Bay Buccaneers. The Lions scored first in the first quarter with a 23-yard field goal by Jason Hanson. The Buccaneers tied it up with a 38-yard field goal ... Question: How many points did the buccaneers need to tie in the first? -> spans: 3; types: number`
- **For this stage:** short answers and no trajectory; paragraphs of about 200 words need a word-cap entry.

**`hotpotqa/hotpot_qa` (config `distractor`)** — cc-by-sa-4.0 · train 90,447 / val 7,405 · loads · **in cb**

- **The task:** Two-hop questions that need two Wikipedia paragraphs. The context holds the two gold paragraphs among eight distractors; the answer is a short span or yes/no, and the supporting sentences are labelled.
- **Example:** `Which magazine was started first Arthur's Magazine or First for Women? -> Arthur's Magazine (comparison; supporting: title: Arthur's Magazine | First for Women; sent_id: 0 | 0)`
- **For this stage:** the supporting sentences are the trajectory. `cb` uses only the gold sentences as the context.

**`allenai/qasc`** — cc-by-4.0 · train 8,134 · loads · **in cb**

- **The task:** Grade-school science multiple choice (eight options; the example shows the first six) that is answered by combining two stored facts into a third.
- **Example:** `What type of water formation is formed by clouds? Choices: A pearls | B streams | C shells | D diamonds | E rain | F beads -> F. Facts: beads of water are formed by water vapor condensing + Clouds are made of water vapor. => Beads of water can be formed by clouds.`
- **For this stage:** the two facts and the combined fact are the trajectory.

**`ibm-research/finqa`** — cc-by-4.0 · about 8k (*memory*) · **does not stream** (script-based; non-streaming not tested)

- **The task:** Numerical questions over a financial report (a table plus text) whose answer is computed by a short program of arithmetic steps, which is given.
- **Example:** (not sampled: does not stream)
- **For this stage:** the program is the trajectory. Contexts are long: a word cap of about 400 and a rule that turns the table into text.

**`next-tat/tat-qa`** — cc-by-4.0 · card: 10K to 100K · **does not load** with `load_dataset` (a `hf_hub_download` loader would)

- **The task:** Questions over a table plus its surrounding paragraphs in financial reports: a span, a count, a comparison, or an arithmetic result, with a derivation.
- **Example:** (not sampled: does not load)
- **For this stage:** the same handling as FinQA.

#### Left out for this phase
More `logi_glue` configs (the aggregate has no tag; LogiQA is non-commercial per secondary sources), `baber/logiqa2` (the card contradicts the authors' CC BY-NC-SA 4.0), ReClor, OpenBookQA, SciQ (non-commercial). Appendix A.

#### Decisions for this phase
**T1. Which text sources to add.** Suggested order: the second NuminaMath slice for `vae_text` (no download); MetaMathQA and AQuA-RAT (worked solutions, decontaminated); DROP (a reading source `cb` has not seen); then StrategyQA, HotpotQA and QASC if wanted.

**T2. The sets `cb` already saw** (`ruletaker`, `strategyqa`, `hotpot_qa`, `qasc`). Using them means the reasoning core sees them for the first time but the decoder sees them a second time, and any evaluation of them must use their held-out rows. Prefer the unseen ones (MetaMathQA, AQuA-RAT, DROP) if you want clean evidence that the reasoning phases add something.

### C2. trm_ocr: a page as the context

**What it trains.** The question is text and the context is a page (OCR encoder); the answer is short. Trajectories for page rows are expensive, so a set with a built-in derivation is worth more than a bigger set (`docvqa_cap` is 5,000).

#### Used today
DocVQA 4,750 rows (Stage A's data); `rendered_logic` 1,337 rows (the FOLIO and PrOntoQA problems printed onto a page, the question kept as text); `rendered_math` 4,750 rows (GSM8K problems printed onto a page). The two rendered sources repeat problems that `trm_text` already trains as text.

#### Candidates that pass

**DocVQA train split (see Stage A)** — apache-2.0 · 39,463

- **The task:** The extractive baseline: a question, an answer found on the page.
- **Example:** (see Stage A)
- **For this stage:** no trajectory (generating one is expensive); raise `docvqa_cap` above 5,000 only if those rows are used without trajectories. If A1 adds the train split, this phase draws on it too.

**`next-tat/TAT-DQA`** — cc-by-4.0 · 16,558 questions on 3,067 pages (search) · **does not load** with `load_dataset` (mixed image folder and JSON files); needs an `hf_hub_download` loader and full-resolution pages

- **The task:** Questions over a single scanned page of a financial report (tables and paragraphs): a span, several spans, a count, or an arithmetic result such as a difference or a ratio. The original JSON gives a derivation; the `vidore` mirror keeps only the answer, and has no tag.
- **Example:** (not sampled: does not load)
- **For this stage:** the most direct "reasoning over a page" set, and it brings its own trajectories. Use the `next-tat` original only.

**DROP, FinQA and TAT-QA contexts printed onto a page** — as in C1

- **The task:** Not new data: the text passages of those sets are printed with `render_page` and the question is asked as text, so the rows are new problems in place of today's rendered GSM8K.
- **Example:** (constructed from the sets above)
- **For this stage:** the passage must fit one page (`render_page` returns `None` otherwise). The gap to the text form of the same rows measures the OCR path. DROP loads today; FinQA and TAT-QA need their loaders first.

**Step checking on a rendered solution** — no download

- **The task:** "Does this step contain an error?": a GSM8K or MetaMathQA solution is printed with one step corrupted, and the model answers yes or no.
- **Example:** (synthetic)
- **For this stage:** reuses the existing self-correction term.

#### Decisions for this phase
Follows A1 (the DocVQA data) and T1 (which text sets are rendered). I would start with rendered DROP contexts, which need no new loader beyond the renderer, and add TAT-DQA when its loader exists.

### C3. vae_text: the same task with the VAE attached

**What it trains.** The `trm_text` task again, with the VAE attached and the base nearly frozen, plus a replay of the whole OCR pool. The analysis found that it re-trains the shared parameters on the same rows for five more epochs, which is the main reason to give it different problems of the same kinds, not new kinds.

#### Candidates that pass
The same sets as C1. Specifically useful here: a **second NuminaMath slice** (different seed, 759k unused rows, no download), MetaMathQA and AQuA-RAT slices, and the `ruletaker` and DROP slices not used by `trm_text`. Giving `vae_text` its own slice needs a separate data folder (`data_phase`) and the keyed validation split, so that a problem is validation in every phase.

#### Decisions for this phase
Part of T1: which of the C1 sets go to `vae_text` and which to `trm_text`, so that each phase has its own.

### C4. vae_image: image and question to a short answer

**What it trains.** An image (frozen vision encoder) plus a question, answered in one to three tokens; the rewards are ChartQA's relaxed accuracy for charts and exact match for the rest. It starts from the `vae_text` weights, not from `image_to_text`.

#### Used today
The same four sources as Stage B (cards there): ChartQA 26,884 rows (72%), ScienceQA 5,700, AI2D 2,933, Geometry3K 1,995 (CLEVR is not in this phase). Three of the four fail your criteria (B2 to B4).

#### Candidates that pass
`dali-does/clevr-math` (counting arithmetic, capped at a few thousand rows), `lmms-lab/GQA` (real-image questions, needs a join loader) and `Xkev/LLaVA-CoT-100k` (reasoning chains, only rows whose images come from passing sources): cards in Stage B. If B2 to B4 drop all three failing sources, this phase would be Geometry3K plus CLEVR-Math plus GQA: counting, geometry and real-image questions, with no chart or diagram data.

#### Decisions for this phase
**V1.** Follows B2 to B4 and B6: which image sources `vae_image` trains on once those are decided.

### C5. rl: reinforcement on verifiable answers

**What it trains.** A small REINFORCE stage on the `vae_image` rows (1,500 iterations of 8 samples at a learning rate of 5e-6; the reward is the exact or close match to the gold answer). Those rows were already seen for five epochs plus replay, so on many of them the reward is near its ceiling and the advantage near zero.

#### Candidates that pass
Unseen CLEVR-Math rows (kept out of `vae_image`) need no code change beyond the data folder. Text sets with a verifiable answer are the best-known source for this kind of RL, but `rl` draws only from `IMAGE_SOURCES` today, so they need the phase's source list changed and a `compute_reward_metric` branch:

**`agentica-org/DeepScaleR-Preview-Dataset`** — mit · 40,315 · loads

- **The task:** Hard competition-level math problems (AIME and AMC style, *memory*) with a verifiable final answer and a solution.
- **Example:** `The operation $\otimes$ is defined for all nonzero numbers by $a \otimes b = \frac{a^{2}}{b}$. Determine $[(1 \otimes 2) \otimes 3] - [1 \otimes (2 \otimes 3)]$. -> -\frac{2}{3}. Solution: 1. **Apply the operation $\otimes$ to the innermost parentheses first:** \[ (1 \otimes 2) \otimes 3 = \left(\frac{1^2}{2}\right) \otimes 3 = \frac{1}{2} \otimes ...`
- **For this stage:** a short exact answer.

**`open-r1/OpenR1-Math-220k`** — apache-2.0 · default 93,733 (extended 131,396; all 225,129) · loads

- **The task:** Competition-style math problems with long reasoning-model solutions and a verified final answer.
- **Example:** `## Task B-1.3. A ship traveling along a river has covered $24 \mathrm{~km}$ upstream and $28 \mathrm{~km}$ downstream. For this journey, it took half an hour less than for traveling $30 \mathrm{~km}$ ... -> v_{R}=4\mathrm{~}/\mathrm{},v_{B}=10\mathrm{~}/\mathrm{} (Algebra). Solution: ## Solution. Let $t$ be the time required for the boat to travel $24 \mathrm{~km}$ upstream and $28 \mathrm{~km}$ downstream, $v_{R}$ the speed of the river, and $v_{B}$ the speed of the boat. When th ...`
- **For this stage:** largely drawn from NuminaMath-1.5, so it mostly repeats NuminaMath-CoT.

**`PRIME-RL/Eurus-2-RL-Data`** — mit · train 480,537 / val 2,048 · loads

- **The task:** Chat-formatted prompts (a long system message that describes reasoning actions, then the problem) for verifiable math and code tasks; each row has a rule-based reward specification (the ground-truth answer, style `rule`) instead of a written solution.
- **Example:** `[numina_olympiads / math] prompt: content: When tackling complex reasoning tasks, you have access to the following actions. Use them as needed to p ...[cut]; role: system | content: Find the matrix of the operator $\widehat{A}$ in the basis $\mathbf{e}_{1}^{\prime}, \mathbf{e}_{2}^{\pri ...[cu ... reward spec: ground_truth: \begin{pmatrix} -7 & 6 & -8 \\ 11 & -9 & 12 \\ 15 & -16 & 19 ...; style: rule`
- **For this stage:** the system message would have to be stripped, and the reward specification would need a matching branch in `compute_reward_metric`.

**`SynthLabsAI/Big-Math-RL-Verified`** — apache-2.0 · about 251k (the earlier reading) · gated "auto": could not be loaded without an account

- **The task:** Answer-only math problems with a difficulty column (the solve rate of a small model), so a medium difficulty can be picked.
- **Example:** (not sampled: gated)
- **For this stage:** no solution text, so trajectories would have to be generated.

#### Decisions for this phase
**R1.** Stay on the `vae_image` rows (nothing to change), use unseen CLEVR-Math rows, or extend the phase to a text source with verifiable answers (a code change I would plan with you).

**T3. Worked solutions or answers only.** The options are required (see the start of Stage C). What is open is which sources supply the worked solutions that the decoder trains on: NuminaMath (95k, already there), GSM8K, and the candidates that carry a derivation (MetaMathQA, AQuA-RAT, StrategyQA's facts, QASC's facts, TAT-DQA).

---

## Evaluation only (pass, but too small or too benchmark-like to train on)

| dataset | licence | what it is |
|---|---|---|
| `AI4Math/MathVista` | cc-by-sa-4.0 | visual math problems collected from other sets (ChartQA, GeoQA+, Geometry3K, ScienceQA, TabMWP, CLEVR-Math and others), so training on those makes it not clean: record what was trained |
| `ahmed-masry/ChartQAPro` | mit | test-only chart questions: a chart evaluation that needs no ChartQA training |
| `vidore/docvqa_test_subsampled` | mit | a small DocVQA test sample |
| `qintongli/GSM-Plus` | cc-by-sa-4.0 | perturbed GSM8K questions (test 10,552, testmini 2,400) |
| `ChilleD/SVAMP` | mit | 700 / 300 simple word problems, for example `There are 87 oranges and 290 bananas in Philip's collection. If the bananas are organized into 2 groups and oranges are organized ... How big is each group of bananas? -> 145 (( 290.0 / 2.0 ))` |
| `allenai/lila` | cc-by-4.0 | a unified math benchmark (the config `mathqa` I tried does not exist; configs such as `GSM8k_structured` do) |
| GSM8K test, MATH test, TruthfulQA | mit, mit, apache-2.0 | the standard held-out sets for Stage C |

---

## Decisions that cut across stages
**X1. Stage 1's `logi_glue` in the paper.** Stage 1 includes `logi_glue`, which has no card licence; LogiQA, one of its configs, may be non-commercial, and two other configs have no statement. The paper's data statement has to say so (stage 1 is not rerun, decided 2026-10-31).

**X2. Which FOLIO licence to quote.** The repository's CC BY-SA 4.0 (recommended) or the Hub card's MIT.

## Appendix A. Excluded, with the reason (cards read 2026-11-03 unless noted)

| source | reason |
|---|---|
| `HuggingFaceM4/ChartQA` | gpl-3.0 (restricted); in code (Stages B and C4) |
| `derek-thomas/ScienceQA` | card contradicts the authors' README (CC BY-NC-SA 4.0); in code |
| `lmms-lab/ai2d` | no tag; in code |
| `zli12321/ChartQA` | card apache-2.0 contradicts ChartQA's GPL-3.0 repository |
| `Dodon/PlotQA_dataset`, `Abd223653/PlotQA_V1` | tags differ from PlotQA's MIT repository; a zip with a loader script / no image column |
| `baber/logiqa2` | card cc-by-sa-4.0 contradicts the authors' repository (CC BY-NC-SA 4.0) |
| `allenai/sciq`; TQA (Cauldron `tqa`) | cc-by-nc-3.0 (restricted) |
| `openbmb/RLAIF-V-Dataset`; `allenai/pixmo-*` | non-commercial; odc-by (not in the gate's list) |
| no tag: `lmms-lab/textvqa`, `lmms-lab/ScienceQA`, `HuggingFaceM4/VQAv2`, `vidore/infovqa_train`, `vidore/tatdqa_train`, `AHS-uni/mpdocvqa-qa`, `NTT-hil-insight/SlideVQA` (gated), `HuggingFaceM4/DocumentVQA`, `Yuting6/geoqa_plus`, `leonardPKU/GEOQA_R1V_Train_8K`, `TableSenseAI/TabMWP`, `HuggingFaceM4/the_cauldron`, `logicreasoning/logi_glue` (as a source of more configs) | no citable licence; for the Cauldron use the original repository's card |
| unusable tag: `allenai/openbookqa` ("unknown"), `metaeval/reclor` ("other"), `tasksource/folio` ("cc") | not a specific licence |
| `jordyvl/DUDE_loader` (cc-by-4.0, multi-page PDFs); `lmms-lab/DocVQA` config `InfographicVQA` (validation 2,801 and test 3,288 only) | they pass the licence criterion but fit no stage: several pages per row, and eval-sized |
| not found (404): FigureQA, DVQA, TabMWP as a Hub dataset, `lmms-lab/InfoVQA`, MathVerse | |

## Appendix B. Not checked (nothing above relies on these)
The UCSF Industry Documents Library terms behind DocVQA · the original GQA release's own statement (card MIT; a secondary source says CC BY 4.0) and Visual Genome's image terms · the original RuleTaker / ProofWriter release's licence (card apache-2.0; a secondary source says "CC BY" for ProofWriter), relevant because `ruletaker` is in `cb` · the original CLEVR page · the original VQA, TextVQA and COCO / OpenImages image terms · the AI2D release's own licence text (inside the zip) · LogiNLI and bAbI repositories · the terms of the images inside LLaVA-CoT · **the terms of the Qwen2.5-VL-7B outputs that `traj_gen` uses as training trajectories** · the weights-level effect of ShareAlike or GPL data (a legal question). Hub tags change: read the card again on the day a loader is written.

## Appendix C. How this was checked
Card licences (2026-11-03 and 2026-11-05): `HfApi().dataset_info(repo).card_data.license`, the field `text_to_text.lookup_card_license` reads, against the gate's accepted list (the same list as `LICENSES_ALLOWED`). Row counts: the Hugging Face datasets-server `/size` endpoint (blank where it returned an error), and for `lmms-lab/DocVQA` the parquet footers (train 39,463, validation 5,349, test 5,188). Loading: `datasets.load_dataset(..., streaming=True)`, first row, 90 s limit, `datasets` 2.19.2, no Hub token. Repository licences: the GitHub `/license` endpoint for `lupantech/ScienceQA` (MIT, code), `lupantech/InterGPS` (MIT), `vis-nlp/ChartQA` (GPL-3.0), `NiteshMethani/PlotQA` (MIT), `vis-nlp/ChartQAPro` (MIT), `dali-does/clevr-math` (NOASSERTION); READMEs read for ScienceQA (dataset: CC BY-NC-SA 4.0), InterGPS, FOLIO and PrOntoQA (no separate data statement). **Example rows (2026-11-09):** the first row of the named split by streaming, text fields only, long text cut; a few sources do not stream and are marked "not sampled". **How each stage uses its data** was read from the module docstrings and loaders of `ocr_to_text.py`, `image_to_text.py` and `reasoning_to_text.py`, and the per-phase row counts from `REASONING_CURRICULUM_ANALYSIS.md`. Web searches for GQA and AI2D (secondary). A tag is a publisher's statement, not legal advice.
