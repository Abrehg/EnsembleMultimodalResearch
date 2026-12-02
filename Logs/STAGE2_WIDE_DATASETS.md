# The wider text_to_text stage 2: sources, licenses, filters (2026-10-24)

Written for `CHANGELOG_text_to_text.md` Round 28. Everything below was read from the live Hugging Face cards and rows on 2026-10-24 (field names, `card_data.license`), not from memory; a secondary website's claim is called out where it disagrees with the card. Licenses are recorded again, per build, in `compiled_<tag>.meta.json` (`licenses`), because the cards can change.

**Where this stands (updated 2026-11-02).** The dataset the next stage-2 run (`cb`) uses is **`wide-bal`**, the balanced mix: the last addendum of this file describes it and, under "The iterations the dataset mix took", lists the six mixes that came before it and what each one taught. The sections between here and that addendum describe the sources and filters as they were built in Rounds 28 to 39; they are still true of those sources. `wide-bal` is `wide-clean` without `cnn_dailymail` plus eight new sources; math is 14.4% of each epoch's rows (it was 59.1% in `cc`). **Decision of 2026-11-03 (the user): `cb` (`t2t_stage2_wide-bal_cb`, best epoch 16) is the text decoder for every later stage and is treated as the ground truth unless something is found that can still improve it; the text_to_text sequence is finished** (target date 2026-11-03). The OCR stage starts from it with `OCR2T_INIT_PREFIX=t2t_stage2_wide-bal_cb` and `OCR2T_REPLAY_TAG=wide-bal`; `text_to_text.py` / `.sh` now live in `training_scripts/`.

## Why these sources
Targets that can be DERIVED from the input (a worked solution to a stated problem, an answer found in a given passage, a summary, a reason for a label) teach the decoder to read the state. Closed-book targets (a trivia answer, an asqa paragraph) mostly teach memorization, which is what overfits. The reasoning stage will ask the decoder to write its own train of thought, so multi-sentence, input-grounded text is the skill that is missing: the final stage 2 saw only short answers apart from asqa.

## Sources
| source | what | rows (cap) | target | card license | gate |
|---|---|---|---|---|---|
| `gsm8k` (`openai/gsm8k`, main, train) | grade-school word problems | 7,473 | worked solution on one line (`<<..>>` calculator notes removed, steps joined with full stops), then "The answer is N." | MIT | allowed |
| `orca_math` (`microsoft/orca-math-word-problems-200k`) | synthetic word problems, GPT-4 solutions | 40,000 of 200,035 (shuffled, filtered) | the solution text | MIT | allowed |
| `math_l1_3` (`EleutherAI/hendrycks_math`, 7 subjects, train, levels 1 to 3) | competition problems with LaTeX solutions (the main user of the escape layer) | up to 3,000 (about 1,000 to 2,000 fit the token cap) | the solution | MIT | allowed |
| `dolly_ctx` (`databricks/databricks-dolly-15k`) | closed QA, information extraction, summarization over a given passage | about 4,470 with a context, 3,552 kept in the live test | the human-written response | CC BY-SA 3.0 | allowed |
| `sciq` (`allenai/sciq`) | science question + support passage | up to 11,000 of 11,679 | the correct answer (a short phrase) | **CC BY-NC 3.0** | `T2T_ALLOW_NONCOMMERCIAL=1` |
| `arc` (`allenai/ai2_arc`, Challenge + Easy, train) | science multiple choice, options listed in the input | 3,363 | the text of the right option | CC BY-SA 4.0 | allowed |
| `ecqa` (`tasksource/ecqa`) | commonsense question + options with a human explanation | 7,330 | "answer. explanation" | CDLA-Sharing 1.0 | allowed |
| `esnli_expl` (`esnli/esnli`, script dataset) | NLI pair with a human explanation | up to 15,000 | "label, because explanation" | **none on the card** | name it in `T2T_ALLOW_UNVERIFIED_LICENSE` |
| `xsum` (`EdinburghNLP/xsum`) | BBC article -> one-sentence summary | up to 10,000 | the summary | **"unknown" on the card** (a mirror's CC BY-SA claim is not on it) | name it in `T2T_ALLOW_UNVERIFIED_LICENSE` |

Kept from the base dataset (`long`, split unchanged): the stage-1 sources (logi_glue, trivia_qa, nq_open: the replay and the retention check), asqa, minerva_math, and deepmind_math reduced to 11,400 training rows (it was about 90% of stage 2). Roughly 115,000 stage-2 rows in all, about four times the old 28,140; the exact counts are in the meta after the build.

Not included: OpenBookQA (card "unknown"), ASDiv (the EleutherAI copy is CC BY-NC), CoQA (card "other"), SAMSum (no-derivatives clause, from memory), DialogSum and SNLI-based sets other than the one above (cards not verified). MetaMathQA (MIT, 395k) was checked and left out: it is an augmentation of the GSM8K / MATH training sets and would add repeated problems, not new ones.

## Filters (what the build does to every wide source)
- Input word caps (`WIDE_INPUT_LENS`): gsm8k 180, orca_math 120, math_l1_3 160, dolly_ctx 160, sciq 140, arc 100, ecqa 100, esnli_expl 80, xsum 220. The worked-solution sources DROP a row whose question is over the cap (the question is the last sentence; cutting it leaves an unanswerable problem); the others cut the passage.
- Target token caps (`WIDE_TARGET_CAPS`): gsm8k 160, orca_math 192, math_l1_3 192, dolly_ctx 128, ecqa 128, esnli_expl 48, xsum 48, sciq 32, arc 32. A target that does not fit is DROPPED, never truncated (a truncated target teaches a false early stop). Measured: GSM8K solutions median 66 tokens (97% fit 160); Orca-Math answers median 153 (64% fit 192, 39% would have fit the plan's 128); MATH levels 1 to 3 median 114 (84% fit 192). In the live test: dolly 513 of 4,467 too long, ecqa 268 of 7,598, math_l1_3 102 of 302, orca 831 too long among 1,261 examined.
- A row that still holds an unknown token after the escape layer is dropped (IPA pronunciations in Dolly passages account for most: 402 of 4,467; Orca answers use "approx" signs and euro signs, now spelled out; a handful of XSum articles). The rule is judged on the plainly escaped form, so the escaped, raw and digit-split datasets keep the same rows.
- Contamination: Orca-Math rows whose question matches (normalized, exact or 13-word gram) a GSM8K train or test question or a MATH test problem are dropped (13,792 reference questions); the final benchmarks are never trained on. The check loads those splits and stops the build if it cannot, rather than skipping.
- Multi-line solutions and explanations are joined with full stops (the tokenizer would turn newlines into spaces and run the steps together).

## Licenses: what is yours to decide
The build refuses, and says which variable to set, for the three sources whose cards are not clearly open:
1. `sciq` is CC BY-NC 3.0: non-commercial. `T2T_ALLOW_NONCOMMERCIAL=1` is a statement that this is research use.
2. `esnli_expl`: the card states no license (the underlying SNLI is CC BY-SA 4.0; the explanations' terms are not on the card).
3. `xsum`: the card says "unknown" (BBC articles).
`T2T_WIDE_SOURCES=gsm8k,orca_math,math_l1_3,dolly_ctx,arc,ecqa` builds without any of the three. Nothing sets these for you.

## Building and using (cluster; the user submits)
    # dry run, then one job per arm (about an hour each; same rows, different text handling)
    DRY_RUN=1 ./build_wide_dataset.sh
    T2T_ALLOW_NONCOMMERCIAL=1 T2T_ALLOW_UNVERIFIED_LICENSE=esnli_expl,xsum sbatch build_wide_dataset.sh          # ARM=escape -> tag wide
    ARM=raw T2T_ALLOW_NONCOMMERCIAL=1 T2T_ALLOW_UNVERIFIED_LICENSE=esnli_expl,xsum sbatch build_wide_dataset.sh  # tag wide-raw
    ARM=digits T2T_ALLOW_NONCOMMERCIAL=1 T2T_ALLOW_UNVERIFIED_LICENSE=esnli_expl,xsum sbatch build_wide_dataset.sh # tag wide-dig
Then the stage-2 jobs need only the tag (see `text_to_text.sh`'s header and `submit_stage2_variants.sh`).

## Live test of the build (2026-10-24, scratchpad only)
`text_to_text.py --prepare_data_only` with `T2T_EXTEND_FROM=long T2T_TEXT_ESCAPE=1`, against the real Hugging Face rows and a 6 MB / 1 MB sample of the real `train_long.csv` / `val_long.csv`, with small caps, exited 0 in a temporary folder: all nine sources built, licenses recorded, the base split kept (base train 11,145 after 368 deepmind rows dropped, base val 1,952 intact), 16,045 new rows split into train and validation. Sample rows looked right (annotations removed, options listed, LaTeX escaped as `@bfrac@o..@e`). The run showed that joining lines without full stops ran GSM8K and Orca steps together, which led to the `_join_lines` rule, and which Unicode symbols were costing rows, which led to the additions to the text layer.

## Addendum (2026-10-27): what the first builds actually contained, and the full-data build (`ARM=full`, tag `wide-full`)
**Correction.** The tags `wide`, `wide-raw` and `wide-dig` were NOT built from all rows of each source. Read from `compiled_wide.meta.json` (`per_source`, `dropped`):

| source | rows in the source | rows kept | why not more |
|---|---|---|---|
| orca_math | 200,035 | 40,000 | row cap `data.orca_math_cap` 40,000; of the 131,106 rows examined before the cap was reached, 88,610 (68%) were dropped for a target over the 192-token cap, 2,417 for a question over the input cap, 79 for an unknown token |
| xsum | 204,045 | 10,000 | row cap `data.xsum_cap` 10,000 |
| gsm8k | 7,473 train | 7,230 | 240 solutions over the 160-token cap |
| math_l1_3 | levels 1 to 3 only | 2,351 | 1,143 over the 192-token cap |
| dolly_ctx / sciq / arc / ecqa | whole sources | 3,570 / 11,000 / 3,363 / 7,330 | the sciq 11,000 is its row cap |

Two earlier statements were wrong and are corrected here: (1) "Orca-Math answers median 153 (64% fit 192)" in Round 28 and above came from a partial sample; on the build only about 32% of Orca-Math rows fit the 192-token cap, so even without the row cap that cap would have kept about 64,000 rows, not 120,000 (my earlier "40k to 120k" estimate); (2) the three tags were described as using "every wide source", which is true of the sources but not of their rows.

**The full-data build.** `build_wide_dataset.sh ARM=full` (tag `wide-full`; `T2T_WIDE_FULL=1`, escape layer on) keeps every row that fits, with caps chosen from the measured length distributions instead of the first guess:
- no row caps (`orca_math_cap`, `xsum_cap`, `sciq_cap`, `gsm8k_cap`, `math_l1_3_cap`, ... are set to none);
- target token caps `FULL_TARGET_CAPS`: gsm8k 256, orca_math 512, math_l1_3 384, dolly_ctx 256, ecqa 256, esnli_expl 48, xsum 64, sciq 32, arc 32. A row whose target does not fit is still dropped, never truncated. These caps are written to the dataset meta (`target_caps`) and adopted by every later stage;
- MATH levels 1 to 5 (`T2T_MATH_LEVELS`, default 1,2,3,4,5 in full mode, 1,2,3 otherwise);
- everything else as before: input caps, decontamination of Orca against GSM8K and MATH test, license gate, unknown-token rule.
Expected size (projections from the token-length measurements, the build prints the real counts into `compiled_wide-full.meta.json`: `per_source`, `dropped`): Orca-Math about 179,000 rows (about 90% fit 512), XSum about 200,000, MATH levels 1 to 5 about 5,700, in all about 430,000 stage-2 training rows and about 50 million target tokens, against about 85,000 rows and 6 million in `wide`.

**Epoch windows.** XSum alone would be nearly half of every epoch (and its summaries are the weakest-signal rows: reward 0.05 to 0.08 in the w1 run). `T2T_EPOCH_WINDOWS='{"xsum": 60000}'` (`WINDOWS=` in `submit_stage2_variants.sh`) makes an oversized source contribute a window of that many rows to each epoch, consecutive windows of one fixed shuffled order that wraps, so all rows are used (XSum is complete after four epochs) before any is repeated; the validation share of the source is kept whole. The number of rows per epoch is the same in every epoch, a resumed run rebuilds the same window from the epoch number, and sources smaller than their window are not affected.

Commands (the user submits; license switches are the user's decision): see `CHANGELOG_text_to_text.md` Round 29.


## Addendum (2026-10-30): the license-clean build (`ARM=clean`, tag `wide-clean`; CHANGELOG_text_to_text.md Round 39)
Why: `compiled_wide-full.meta.json` records `sciq` as "noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)" and `xsum` as "unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)", so `cf` and the weights built on it were trained on sources a paper cannot cite
(the results are for a major conference). `wide-clean` takes the same recipe on sources whose cards carry a license the gate accepts with no switch. The full audit of every training repo is `LICENSE_AUDIT.md`.

| source | what | rows | target | card license (live Hub API, 2026-10-30) | stands in for |
|---|---|---|---|---|---|
| `qasc` (`allenai/qasc`, train) | 8-way science multiple choice; each question was made by chaining two facts | 8,134 (all kept in the real pipeline) | the text of the right option (median 2 tokens, cap 32) | **CC BY 4.0** | `sciq` (input: `question Context: fact1. Fact2. Options: A) ...`) |
| `cnn_dailymail` (`abisee/cnn_dailymail`, 3.0.0, train) | news article -> its bullet highlights as one summary | 287,113 (about 94% kept) | the highlights, bullets joined (median 59 tokens, cap 128) | **Apache-2.0** | `xsum` |

Measured on real rows (the Hub's datasets server, 600 CNN/DM rows at six offsets and 400 QASC rows; the project's tokenizer and escape layer; `scratchpad`, 2026-10-30):
- CNN/DM highlights: median 59 tokens, p95 111; **98.3% fit 128 tokens** (XSum's 64 would keep 57.7%, 96 keeps 91.2%). 4% of the articles have 220 words or fewer (median 634), so the input is the first 220 words, as XSum's was.
- The real pipeline (`build_cnn_dailymail_row` + `collect_wide_rows`, escape layer on, full-build caps) kept 563 of 600 CNN/DM rows (10 targets too long, 27 with an unknown token) and 400 of 400 QASC rows. All 27 unknown-token drops are one character, `»` (U+00BB, web furniture such as "Watch the report »"); the escape layer is not changed for it (its character space is recorded in existing weights).
- A third of the sampled articles (the Daily Mail ones: 196 of 600) open with a byline and time stamps ("By . Leon Watson . PUBLISHED: . 10:31 EST, 26 November 2013 . | . UPDATED: ..."); `clean_cnn_article` removes exactly that leading pattern (all 196 `By . ` openings of the sample match; 98 had a stamp, 98 a byline only). The highlights carry a space before each full stop (` .`, a corpus artefact in 595 of 600 rows) which `clean_cnn_highlights` removes; article bodies already use `word.`.
- The real loaders, run against the live Hub with `datasets` 2.19.2 (the cluster's version), no license switch set: QASC 8,134 rows, CNN/DM a 400-row sample, both license decisions `ok`.
- Epoch window: `{"cnn_dailymail": 60000}` (XSum's was 60,000 rows too). CNN/DM targets are longer than XSum's one-sentence summaries (median 59 tokens; XSum's were not measured here, my estimate is 25 to 30), so a window of 60,000 rows adds about 4.5 million target tokens per epoch against an estimated 1.5 to 2 million for XSum's (roughly a tenth of an epoch's 45 to 50 million target tokens).

Candidates read and not used (card license on 2026-10-30): `knkarthick/dialogsum` CC BY-NC-SA 4.0 (earlier notes calling it CC BY-SA were wrong); `allenai/scitldr` unknown, `Yale-LILY/aeslc` unknown, `ccdv/*-summarization` no tag, `alexfabbri/multi_news` other; `GEM/xsum` is tagged CC BY-SA 4.0 but it is the same BBC text behind a loading script (not used as a way around xsum); `FiscalNote/billsum` CC0 but bills run to thousands of words; `allenai/openbookqa` unknown, `allenai/scitail` no tag, `allenai/quartz` CC BY 4.0 but only about 2,700 train rows.
Caution for the text of CNN/DM: the Apache-2.0 tag is the dataset publisher's statement and is what the gate and a citation use; the articles themselves are news-publisher text. If the underlying text matters more than the tag, leave `cnn_dailymail` out (`T2T_WIDE_SOURCES` without it): `dolly_ctx` already carries summarization rows under CC BY-SA 3.0.

Build (the user submits): `ARM=clean sbatch --time=08:00:00 build_wide_dataset.sh`. The arm clears `T2T_ALLOW_NONCOMMERCIAL` and `T2T_ALLOW_UNVERIFIED_LICENSE`, builds `gsm8k,orca_math,math_l1_3,dolly_ctx,qasc,arc,ecqa,cnn_dailymail`, and finishes with `check_wide_licenses.py` (a per-source license table in the log; the job fails with exit 3 unless every decision is `ok`).
The same table for any tag: `python3 check_wide_licenses.py $CLUSTER_SCRATCH/text_to_text_data wide-clean`.


## Addendum (2026-11-02): the balanced mix (`ARM=bal`, tag `wide-bal`; CHANGELOG_text_to_text.md Round 44)

### Why
`cc`'s epoch was 59.1% math by rows (66% of its long-form rows and 88% of its target tokens), and the first fix (`co`: drop `cnn_dailymail`, replay `logi_glue`) made it worse, 71.7% (97% of the tokens, `orca_math` alone 93%), because `cnn_dailymail` had been the only large non-math long-form source (60,000 of 75,000 such rows per epoch). The user asked for an even split with math the minority and for other datasets to be added to make that possible. Loss weight is per row (`compute_task_loss` takes the token-mean cross-entropy of each row and the rows are averaged), so the row share is the weight; the long-form share is what the decoder sees of writing.

### The mix (rows per epoch, 24 epochs, `chain_ce_runs.sh` run `cb`)
| group | share | sources: rows per epoch |
|---|---|---|
| math and worked solutions | **14.4%** (18,259), the smallest | `orca_math` 8,000 (window; 135,884 in the pool), `gsm8k` 4,000 (window of 7,088), `math_l1_3` 3,000 (window of 5,389), `deepmind_math` 3,000 (window of 11,400), `minerva_math` 259 |
| logic | 15.4% (19,509) | `logi_glue` replay 10,009, `ruletaker` 8,000 (window of about 38,000), `strategyqa` about 1,500 |
| factual QA | 15.8% (20,018) | `trivia_qa` and `nq_open` replay, 10,009 each |
| reading and long-form QA | 15.9% (20,136) | `asqa` 4,136, `squad_v2` 8,000 (window of about 38,000), `hotpot_qa` 8,000 (window of about 38,000) |
| science and commonsense QA | 16.6% (21,042) | `ecqa` 7,219, `qasc` 7,728, `arc` 3,195, `quartz` about 2,900 |
| instruction following and writing | 22.0% (27,924) | `dolly_ctx` 3,674, `dolly_open` about 9,300, `oasst1` about 2,950, `ultrachat` 12,000 (window of about 95,000) |

About 126,900 rows per epoch against `cc`'s 270,569 (stage rows 96,861, replay 0.31 of them split over three sources). 24 epochs are about the number of training samples of `cc`'s 12; the estimate of the run time is 4 to 6 hours (`cc` took 24 minutes per epoch; the new epoch is 47% of it by rows, more per row for the long `ultrachat` targets). Windows (`T2T_EPOCH_WINDOWS`) give a new slice of a big source every epoch, cycling through its shuffled pool, and do nothing for a source smaller than its window. The counts for the old sources are exact (the `wide-clean` build and the `cc` log); the pools of the new sources are estimates from the loaders' measured yield until the build prints the real ones into `compiled_wide-bal.meta.json`. By target tokens math is roughly a third (`orca_math` alone about a fifth); that is my estimate from mean target lengths (`orca_math` 249 tokens, `gsm8k` 74, `math_l1_3` 175, `ultrachat` about 300, `oasst1` about 230), not a count.

### The eight new sources (cards read on 2026-11-02; every one passes the gate with no license switch; real loaders run against the live Hub with `datasets` 2.19.2, the cluster's version)
| source | group | license (card) | origin | pool kept (of the source) | target cap (tokens) / input cap (words) | measured fit (300 to 400 rows each) |
|---|---|---|---|---|---|---|
| `dolly_open` (`databricks/databricks-dolly-15k`, rows with NO context) | instruction | CC BY-SA 3.0 (already accepted for `dolly_ctx`) | human | about 9,800 of 10,500 | 256 / 160 | real loader: 300 kept of 321 rows without a context (21 targets over 256 tokens), no unknown token |
| `oasst1` (`OpenAssistant/oasst1`: English, rank 0, the first exchange, not deleted) | instruction | Apache-2.0 | human volunteers | about 3,100 of 3,470 pairs | 512 / 200 | real loader: 300 kept of 335 scanned (29 targets over 512 tokens, 6 with an unknown token) |
| `ultrachat` (`HuggingFaceH4/ultrachat_200k`, `train_sft`, first exchange) | instruction | MIT | generated by ChatGPT | capped at 100,000 of about 123,000 usable | 512 / 220 | real loader: 300 kept of 505 scanned: 22% dropped as too long (over 512 tokens), 18% for an input over 220 words, 0.6% unknown token |
| `quartz` (`allenai/quartz`, train and validation) | science | CC BY 4.0 | human | 3,080 | 32 / 160 | none of the 300 rows of the test run was dropped |
| `squad_v2` (`rajpurkar/squad_v2`, answerable, read from its parquet file) | reading | CC BY-SA 4.0 | human | capped at 40,000 of about 79,000 | 32 / 220 | real loader: 300 kept of 329 scanned (11 with an unknown token, 18 with an input over 220 words); answers of 1 to 3 words |
| `hotpot_qa` (`hotpotqa/hotpot_qa`, distractor, the gold sentences as the context) | reading | CC BY-SA 4.0 | human | capped at 40,000 of about 86,000 | 32 / 200 | real loader: 300 kept of 315 scanned (14 with an unknown token, names with diacritics; 1 target too long) |
| `ruletaker` (`tasksource/ruletaker`) | logic | Apache-2.0 | rule-generated | capped at 40,000 of 480,152 | 16 / 200 | real loader: 300 kept of 305 scanned (5 with an input over 200 words); labels `entailment` / `not entailment` |
| `strategyqa` (`ChilleD/StrategyQA`, train, answers as yes / no) | logic | MIT | human | about 1,600 | 16 / 120 | real loader: 300 of 301 scanned kept (1 with an unknown token) |

- **Rows whose input is over the cap are dropped, never cut** (the answer depends on the end of the passage or the prompt), as for the worked-solution sources; targets over the cap are dropped, never truncated.
- **`squad_v2` is read from its parquet file** (`hf_hub_download` + `pyarrow`): `load_dataset("rajpurkar/squad_v2")` fails on its feature metadata with `datasets` 2.19.2, with and without streaming, and the same version runs on the cluster. This was found by running the real loader, not by the fixtures.
- The generated source is the user's decision (taken for `ultrachat`; the card says MIT and the replies are ChatGPT output, so the provider's terms apply as well as the card's, as they already do for `orca_math`, which is GPT-4 output under an MIT card). It is a small share of the rows (9.5%).
- The loaders are registered in `WIDE_LOADERS` but are **not** in the default of `T2T_WIDE_SOURCES` (`DEFAULT_WIDE_SOURCES` is still the eleven of Rounds 28 to 39), so no earlier arm builds anything different; `build_wide_dataset.sh ARM=bal` names them.
- `diagnose_decoder.py` lists them in its default sources, and `dolly_open`, `oasst1` and `ultrachat` among the long-target ones (loop rate, first-token tests).

### How `wide-bal` is built
One job (`ARM=bal`): (1) the eight sources are built alone as the tag `wide-newsrc` (downloads; skipped if it exists), (2) `derive_wide_dataset.py wide-clean wide-bal --drop cnn_dailymail --add-from wide-newsrc` writes the new tag, (3) `check_wide_licenses.py` (exit 3 unless all fifteen sources are `ok`). Step 2 is a filter plus an append, not a second build, because the splitter walks the sources with one random generator in alphabetical order: building again would re-split `dolly_ctx`, `ecqa`, `gsm8k`, `math_l1_3`, `orca_math` and `qasc`, and rows `cc` trained on would become validation rows of the new tag (the leak that made `cf` and `cc` incomparable on the small sources, `RUNS_CATALOG.md` 30b). With the append every old row, its split and its order are `wide-clean`'s, so `cc` and `cb` are measured on the same validation rows, and the new sources bring their own held-out rows.

### Running it (the user submits)
    cd $PROJECT_DIR
    DRY_RUN=1 RUNS="cb" ./chain_ce_runs.sh        # shows the build, the run and the diagnosis; submits nothing
    RUNS="cb" ./chain_ce_runs.sh                  # submits build_wide_bal (ARM=bal, 8 h limit), cb (waits for it, 24 h limit) and diagnose_ce_bal (waits for cb)
The chain refuses if `compiled_wide-clean.csv` is missing, if a `build_wide*` job is queued (it names `AFTER=<job id>`), or if a `t2t_s2_*` job is queued (`FORCE=1` overrides). Afterwards, the comparison with `cc` on rows neither trained on:

    D=$CLUSTER_SCRATCH/text_to_text_data
    EVAL_OUT=eval_bal_vs_cc.json T2T_RUN_TAG=wide-bal T2T_DECODER_LAYERS=1 sbatch eval_clean_val.sh \
      --ckpt cb=t2t_stage2_wide-bal_cb:best --ckpt cc=t2t_stage2_wide-clean_cc:best \
      --train-csv $D/train_wide-clean.csv,$D/train_wide-bal.csv --n-per-source 200 --free-run 60

Reading of `cb`, thresholds mine and written before the results (also in the chain header): (1) the mix costs nothing on the old sources if, over the shared sources other than `logi_glue`, the mean accuracy is within 0.01 of `cc`'s and the mean cross-entropy within 0.05; (2) the `logi_glue` replay fixed the forgetting if `cb`'s cross-entropy on `logi_glue` is at most 2.2 (`cc` 2.41, `cf` 1.97) with accuracy not below `cc`'s 0.465; (3) the non-math long-form text improved if, on held-out rows of `dolly_open`, `oasst1` and `ultrachat`, `cb`'s free-run loop rate is clearly below `cc`'s (which never trained on them) and its reward is not lower; (4) math is not hurt much if the teacher-forced cross-entropy of `gsm8k`, `orca_math` and `math_l1_3` stays within 0.15 of `cc`'s. If (1) fails the mix lost something `cc` had: keep `cc` and look at which source; if (3) fails the extra data did not help the writing, and the loops are not a data-mix problem.

### The iterations the dataset mix took
| # | tag (run) | date | what changed | what it did to the mix | what it taught |
|---|---|---|---|---|---|
| 0 | `long` (`p1`) | before 2026-10-24 | stage 2 on `asqa`, `deepmind_math`, `minerva_math` only (28,140 rows) | `deepmind_math` was about 90% of the rows | the decoder wrote only short answers except `asqa`; the reasoning stage needs it to write its own train of thought |
| 1 | `wide`, `wide-raw`, `wide-dig` (`w1` to `w4`, `cw`) | 2026-10-24 (Round 28) | eight sources added, capped (40,000 of `orca_math`'s 200,035, 10,000 of `xsum`'s 204,045, `sciq` 11,000); `deepmind_math` cut to 11,400; the escape layer (A/B against raw and digit-split text) | about 85,000 rows and 6 million target tokens; the three tags kept the same rows | the decoders wrote input-related, target-length text, but 80% to 84% of long outputs looped and no arm cleared the retention gate; the three tags were found to hold a fraction of each big source, not all of it (corrected in the 2026-10-27 addendum) |
| 2 | `wide-full` (`cf`, `cx`, `cxtm`) | 2026-10-27 (Round 29) | every row that fits, longer target caps (`orca_math` 512), MATH levels 1 to 5, `xsum` as a 60,000-row window | about 430,000 rows and 50 million target tokens; `orca_math` and `xsum` the biggest sources | token memory gave nothing three times; **2026-10-30: `cf` had been trained on `sciq` (CC BY-NC) and `xsum` (no license tag), so a paper cannot cite it** |
| 3 | `wide-clean` (`cc`, `cctm`) | 2026-10-30 (Round 39) | `qasc` replaces `sciq`, `cnn_dailymail` replaces `xsum`, both with tags the gate accepts; no license switch | 270,569 rows per epoch: **math 59.1%**, `cnn_dailymail` 22.2% (a 60,000-row window), replay of `trivia_qa` / `nq_open` 9.1% | on rows neither dataset trained on `cc` is level with `cf`; `cnn_dailymail` lowered its own cross-entropy but gave no free-run gain and 55% of its outputs looped; `logi_glue` (in neither stage 2's sources nor the replay) was forgotten (cross-entropy 2.41 against `cf`'s 1.97); loops unchanged; the validation rows of the small sources are shared between tags, so the first comparison with `cf` was leaked |
| 3a | `wide-core` (`co`, on hold, never run) | 2026-10-31 to 11-01 (Rounds 41, 42) | `cnn_dailymail` dropped (by filtering `wide-clean`, not rebuilding), `logi_glue` added to the replay (0.2 over three sources) | 223,166 rows: **math 71.7%**, 97% of the target tokens | **a mistake of mine**: dropping the only large non-math long-form source without a replacement made the mix more math-heavy, not less; the user rejected it before it ran |
| 4 | **`wide-bal`** (`cb`) | 2026-11-02 (Round 44) | `cnn_dailymail` out; eight sources in (section above); math windowed; replay 0.31 over `trivia_qa`, `nq_open`, `logi_glue`; the new data appended to the filtered `wide-clean`, old validation rows untouched | about 126,900 rows: **math 14.4%, the smallest of six groups**, the others 15.4% to 22.0% | measured 2026-11-03 (`RUNS_CATALOG.md` 32a). `logi_glue` retention fixed (cross-entropy 2.36 to 1.18); the new short-answer and logic sources learned; text as long as the targets and higher reward on held-out chat and instruction rows; **but** `orca_math` lost its skill (cross-entropy 1.14 to 1.99, accuracy 0.66 to 0.43: 1.4 passes instead of 12), `dolly_ctx` worsened, and the loops are unchanged (0.56 against 0.54 from BOS on the diagnosis rows): they are not a data-mix problem. The build took 12 minutes, the run 4.4 hours, early stop at epoch 18 (best 16) |

How option C was chosen (2026-11-02). Three mixes were computed from the exact counts: **A** existing data only (math windows; math 28.6%, but the non-math long-form text stays at 15,000 rows: a stopgap), **B** balanced from human-written and already-accepted sources (math 18.1%, 117,000 rows) and **C** = B plus `ultrachat_200k` (math 16.5%, 129,000 rows). The user chose C ("the dataset being large enough is a bigger concern than a small amount of generated text"). **Correction made while building it:** my proposal said C makes math the smallest group; with `orca_math` at 11,000 rows per epoch math was 16.4%, fifth of six (logic 15.0%, factual 15.4%, reading 15.5%, science 16.2%). The window was lowered to 8,000, which makes math the smallest group (14.4%), and the replay was raised from 0.30 to 0.31 to keep 10,000 rows per replayed source; if 11,000 is wanted back, it is the one number in the `cb` line of `chain_ce_runs.sh` (with the replay at 0.30).

Candidates read and not used (cards read on 2026-11-02): `HuggingFaceTB/smoltalk`, ELI5 (`sentence-transformers/eli5`, `vblagoje/lfqa`), HellaSwag, WinoGrande, `allenai/social_i_qa`, `ccdv/arxiv-summarization` have no license tag; `HuggingFaceTB/cosmopedia` (Apache-2.0) has targets of 500 to 1,400 tokens (0% to 24% fit 512); `nvidia/HelpSteer2` (CC BY 4.0) only 39% fit 256 tokens; `Open-Orca/SlimOrca` (MIT, GPT-4 output) 6% of the rows have an unknown token and the inputs are long; `yahma/alpaca-cleaned` (CC BY 4.0, `text-davinci-003` output; 83% fit 256 tokens) is the alternative generated source if `ultrachat` is not wanted; `FiscalNote/billsum` (CC0) has legislative inputs far over the input caps; `roneneldan/TinyStories` (CDLA-Sharing 1.0) passes the gate but its vocabulary is deliberately narrow (not measured).
