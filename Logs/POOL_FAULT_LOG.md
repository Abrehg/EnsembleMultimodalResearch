# Pool fault log: imagenet21k (zeyuanyin/imagenet-21k-p)

Faults found while building and copying the imagenet21k pool, kept here so they can be
reprocessed later. The pool is the 480,000-row version in `enc_pre_data/ssl_pool_imagenet21k`.
Its expected file sizes were in `pool_imagenet21k_480k_manifest.txt` (removed on 2026-10-18 after the pool matched it exactly; the sizes are reproduced in `HELPER_FILES_REMOVAL.md`).

## A. Copy-side faults (resolved)

The first copy to scratch was stopped for machine sleep at about 9.1 GB of 10 GB. Three shards
were damaged by that stop.

| shard | state when stopped | expected size (bytes) | resolution |
|---|---|---|---|
| `data-00004-of-00022.arrow` | missing | 494,362,864 | re-synced with rsync `--size-only` |
| `data-00011-of-00022.arrow` | truncated at 203,423,744 | 499,307,128 | re-synced with rsync `--size-only` |
| `data-00019-of-00022.arrow` | missing | 483,511,144 | re-synced with rsync `--size-only` |

Also removed: 22 macOS `._*` AppleDouble metadata files that the mount copy created. They are
not part of the pool.

Verification: the file listing and every file size match the local source. The three
re-synced shards are byte-identical to the source (`cmp`). The other 19 shards were copied by
`cp` and checked by size only. A byte comparison of all 22 shards would take hours over the
mount, so it was not done. If an unexplained load error appears, byte-compare those 19 first.

## B. Source-side faults (open, needs reprocessing)

- **Range:** stream rows 480,000 to 500,000 of `zeyuanyin/imagenet-21k-p`. These 20,000 images
  are missing from the pool.
- **Symptom:** `tarfile.ReadError: unexpected end of data` at stream offset 480,000, on all five
  attempts. Timestamps from `~/local_pools/materialize_imagenet21k.log`: 17:21:55, 17:35:43,
  18:00:07, 18:15:02, 18:27:09.
- **Same class of error on the cluster:** `enc_pre_slurm-4829151` (also HTTP 429) and the
  sharpness arms' `sharpness_ab_slurm-4830354` / `-4830355` all show `unexpected end of data`
  on this source.
- **Exact shard unknown:** we know the stream offset, not the tar shard filename. Next time,
  find the tar shard that contains offset 480,000 and check that file directly.
- **To reprocess:** either fetch rows past 500,000 (if the dataset has them), or re-download
  the affected tar shard(s) on their own. Append the 20,000 rows, then check the new pool
  against the manifest format.

## C. Where the good data is

- Scratch (used by the cluster): `enc_pre_data/ssl_pool_imagenet21k` (480k rows, 22 Arrow shards).
- Local source of the same bytes: `~/local_pools/ssl_pool_imagenet21k_480k`, with its sizes in the manifest.
- Local chunk directories: `~/local_pools/ssl_pool_imagenet21k_chunks` (24 chunks, the first 480k rows).

## D. Update (2026-10-18)
`materialize_imagenet21k_local.py`, `build_inaturalist_pool.sh` and the manifest were removed from the project folder at the user's request, after the pools were verified; they are archived at `scratch/removed_helper_files_20261018.tar.gz`. Section B (the missing 20,000 rows) is unchanged and still open; restore the script from the archive if it is picked up. Method and evidence: `HELPER_FILES_REMOVAL.md`.
