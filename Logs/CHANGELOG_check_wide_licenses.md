# CHANGELOG -- check_wide_licenses.py (the license record of a text_to_text dataset tag)

Rule of this folder: every modification is logged here (module changelogs), with the reason and what was verified.

## Round 1 -- the module, its tests and its first user (2026-10-30)
Request: "Can you replace sciq and xsum with ones that have Commercial and Verified licenses? ... I'm submitting this to a popular conference so I don't want to take chances", after the user's own check of `compiled_wide-full.meta.json` showed `sciq` ("noncommercial (allowed by T2T_ALLOW_NONCOMMERCIAL=1)") and `xsum` ("unverified (allowed by T2T_ALLOW_UNVERIFIED_LICENSE)") in `cf`'s data.

New standard-library module `check_wide_licenses.py` (imports `t2t_replay` for `meta_for`): `python3 check_wide_licenses.py <data dir> <tag>` prints each wide source of the tag with the card license recorded when the dataset was built and the gate's decision, and exits 0 when every decision is `ok`, 3 when any is not (or has no record), 2 when the meta file is missing or lists no wide sources. Read-only.
- Used by `build_wide_dataset.sh ARM=clean` after the build (so the job fails closed and the per-source license table lands in the slurm log), and runnable by hand on any tag (the existing `wide-full` prints `NOT CLEAN: ['sciq', 'xsum']`).
- It covers only the wide sources of a tag; the base dataset's six sources are not recorded in the meta (see `LICENSE_AUDIT.md` for them).
- Tests: `test_check_wide_licenses.py`, 7: the table in the meta's order; the exact decisions the user reported for `wide-full` give exit 3 and name `sciq` and `xsum`; the replacement record gives exit 0; a source with no record is not clean; a missing or empty record and a wrong argument count give exit 2; it runs as a script with only the standard library; it only reads.
