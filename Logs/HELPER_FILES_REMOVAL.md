# Removal of dataset helper files (2026-10-18): method, evidence, and how to rebuild

Requested by the user: remove the helper files for datasets that are already initialized locally, and log the overall methodology. Nothing was removed on a guess: each file had to pass the same four checks, and everything that did not pass was kept.

## 1. Method

A file was removed only if all four hold:
1. **Purpose**: it exists only to create or verify a local copy of a dataset (a build job, a materialization script, a manifest used to check a copy), not to train, evaluate, test code, or fetch data that other scripts fetch themselves.
2. **The dataset exists, is complete and was used**: checked on scratch (`$CLUSTER_SCRATCH`), not assumed.
3. **Nothing depends on it**: no import, no launcher or test that calls it, no job in the queue that runs it. Checked with a search over every `.py`, `.sh` and `.md` of the project (the runs directory excluded). The only hits were documentation.
4. **It can be recovered**: the files were untracked in git, so a git history could not restore them. Before deleting, they were archived and the archive was checked byte for byte.

Steps taken: inventory of the project root and subfolders by name and by a search for dataset-fetching calls (`load_dataset`, `snapshot_download`, `gdown`, `wget`, `curl`, `save_to_disk`, `tarfile`) -> classification (below) -> verification against scratch -> archive -> delete -> update the documents that mention the files -> this note.

## 2. What was removed

| file | what it did | dataset it served | evidence that the dataset is initialized and complete |
|---|---|---|---|
| `build_inaturalist_pool.sh` | a CPU-only SLURM job (1 node, 4 CPUs, 16 GB, 12 h) that built the iNaturalist SSL pool once, so the GPU training jobs did not build it on rank 0 while every other rank waited at a barrier. It called `enc_pre._materialize_inaturalist_pool(HYPERPARAMS["ssl"]["inaturalist_pool_cap"], "ssl_pool_inaturalist")` (the same function the training job uses, so the training job cache-hits), pointed every Hugging Face cache at scratch because the home filesystem was over quota, logged the quota state, and exited at once if `ssl_pool_inaturalist/dataset_info.json` already existed | `scratch/enc_pre_data/ssl_pool_inaturalist`, built from `scratch/inaturalist/train_mini` (the 44.6 GB iNaturalist mini train archive, still on scratch) | the pool directory holds 90 Arrow shards of about 500 MB (about 45 GB, the size the script predicted) plus its metadata; the encoder chain's `test_sinkhorn_eps.sh` preflight requires `dataset_info.json` in all four pools and passed, and `chain_1` (job 4874501) logged `ssl_pool_inaturalist: found existing local pool` and trained from it |
| `materialize_imagenet21k_local.py` | built the imagenet21k SSL pool on a laptop because the cluster's stream of `zeyuanyin/imagenet-21k-p` failed (`unexpected end of data`, then HTTP 429; slurm-4829151). Design: raw JPEG bytes kept (`Image(decode=False)`) so the pool stays about 13 GB instead of the several-times-larger decoded re-encode; work in fixed 20,000-row chunks, each saved to its own directory, so a crash resumes from the last finished chunk; one open stream across chunks, re-opened (skipping to the chunk's start offset) only after an error or when the position no longer matches; five retries with a 30 s back-off per chunk; at the end the chunks are concatenated and saved as `ssl_pool_imagenet21k` with one `image` column, then re-opened and checked | `scratch/enc_pre_data/ssl_pool_imagenet21k` (480,000 rows) | 22 Arrow shards + `dataset_info.json` + `state.json`: every one of the 24 files has exactly the size listed in the manifest (total 10.72 GB); the preflight requires 22 shards and passed; `chain_1` trained from it |
| `pool_imagenet21k_480k_manifest.txt` | the expected file names and byte sizes of the 480k imagenet21k pool, used to verify the copy from the laptop to scratch (`POOL_FAULT_LOG.md` section A) | same | compared with scratch just before deletion: 24 of 24 files present with identical sizes, no extra files; its sizes are reproduced in section 4 below |

The two other SSL pools (`ssl_pool_imagenet1k`, 143 shards; `ssl_pool_pass`, 60 shards, each with `dataset_info.json`) are built by `enc_pre.py` itself at the start of a job and have no helper file.

## 3. What was deliberately kept, and why
- `test_ssl_pool_setup.py`, `test_inat_pool_cache.py`: tests of `enc_pre.py`'s pool-setup code (rank 0 builds, the other ranks read the cache; the iNaturalist cache hit). That code runs at the start of every training job, so the tests still guard something live. They are tests, not dataset initializers.
- `training_scripts/test_datasets.py` / `.sh`: a checker that the remote sources of the `*_to_text.py` scripts are reachable and have the expected schema. It is not tied to one local dataset and is useful for every new source (for example the candidates in `REASONING_DATASET_CANDIDATES.md`).
- The loaders inside `enc_pre.py`, `text_to_text.py`, `image_to_text.py`, `ocr_to_text.py` and `reasoning_to_text.py`: they are the code that trains, and each script re-uses its local data when it is there.
- `DATASET_LOADERS.md`, `POOL_FAULT_LOG.md` and the changelog entries that mention the removed files: history and reference (only the sentences naming the removed files were annotated).
- The raw sources on scratch (`scratch/inaturalist/train_mini` and the other `*_raw` folders) and every dataset itself: the request was about helper files; the raw sources are the input from which a pool would be rebuilt.
- `bench/` (1.2 GB of benchmark checkpoints of the first stage-1 run, untracked): not a dataset helper; noted here only because the disk quota is tight.

## 4. Archive and how to rebuild
- **Archive**: `$CLUSTER_SCRATCH/removed_helper_files_20261018.tar.gz` (3.9 KB: the three files exactly as they were). It was extracted into a temporary folder and compared byte for byte with the originals before they were deleted. It sits on scratch, which is periodically purged; copy it elsewhere if it should survive a purge.
- **Rebuild the iNaturalist pool** (no helper needed): `python -c "import enc_pre; enc_pre._materialize_inaturalist_pool(enc_pre.HYPERPARAMS['ssl']['inaturalist_pool_cap'], 'ssl_pool_inaturalist')"` from the project folder with `HF_HOME` and `HF_DATASETS_CACHE` set to `scratch/enc_pre_data/hf_cache` (the home filesystem is over quota), on a CPU node (1 node, 4 CPUs, 16 GB, about 12 h), with about 2 x 45 GB free on scratch during the build (intermediate cache plus the saved pool) and `scratch/inaturalist/train_mini` present. The training job does the same on rank 0 if the pool is missing.
- **Rebuild the imagenet21k pool**: it needs the design in section 2 (chunked, resumable, raw JPEG bytes, one stream with skip-ahead and retries); the original is in the archive. Expected result: 22 Arrow shards of these sizes (bytes), plus `dataset_info.json` (141) and `state.json` (1,499):
  489,960,168; 492,963,672; 522,922,496; 494,492,408; 494,362,864; 451,310,488; 502,415,752; 473,464,944; 483,033,728; 487,589,400; 485,037,968; 499,307,128; 535,371,912; 507,228,336; 446,378,176; 511,675,112; 479,484,000; 451,727,968; 450,146,600; 483,511,144; 508,514,256; 472,658,640.
- **Open item that depended on the script** (`POOL_FAULT_LOG.md` section B): the pool has 480,000 rows, not the 500,000 intended, because the upstream stream fails with `tarfile.ReadError: unexpected end of data` at offset 480,000 on every attempt. Topping it up needs a different source range or a re-downloaded tar shard, not a rerun of the script, and the pool is already in use at 480k. The open item is unchanged; if it is picked up, restore the script from the archive.

## 5. Documents updated
`DATASET_LOADERS.md` and `POOL_FAULT_LOG.md` (the sentences naming the removed files now point here), `CLEANUP_LOG.md` (eleventh pass). `CHANGELOG_enc_pre.md` keeps its historical mentions unchanged.
