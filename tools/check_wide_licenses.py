"""
The license of every wide source a text_to_text dataset tag was built from (CHANGELOG_check_wide_licenses.md, Round 1).

compiled_<tag>.meta.json records, for each wide source, the license on its Hugging Face card when the dataset was built and the decision the
license gate took ('ok' = accepted without a switch; 'noncommercial (allowed by ...)' / 'unverified (allowed by ...)' = it needed one of the
user's switches). This prints that record as a table and exits 3 when any source is not 'ok', so a build meant for a paper can be checked in one
line, and so ARM=clean of tools/build_wide_dataset.sh can fail closed. Read-only, standard library only (it can run on the login node with python3).

    python3 tools/check_wide_licenses.py <data dir> <tag>
    python3 tools/check_wide_licenses.py $CLUSTER_SCRATCH/text_to_text_data wide-clean

Exit codes: 0 every source is 'ok'; 3 at least one is not (or has no record); 2 the meta file is missing or has no wide sources.
It covers only the wide sources of the tag; the base dataset's six sources (logi_glue, trivia_qa, nq_open, asqa, deepmind_math, minerva_math) are
not recorded in the meta.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the project root: t2t_replay.py lives there

import t2t_replay

OK, NOT_OK, NO_META = 0, 3, 2


def table(meta):
    """[(source, license list, decision, repo)] for the wide sources of `meta`, in the meta's order."""
    licenses = meta.get("licenses", {})
    rows = []
    for source in meta.get("wide_sources", []):
        rec = licenses.get(source) or {}
        rows.append((source, rec.get("license") or [], rec.get("decision", "not recorded"), rec.get("repo", "?")))
    return rows


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return NO_META
    data_dir, tag = argv
    meta = t2t_replay.meta_for(data_dir, tag)
    rows = table(meta)
    if not rows:
        print(f"check_wide_licenses: {os.path.join(data_dir, 'compiled_' + tag + '.meta.json')} is missing or lists no wide sources")
        return NO_META
    print(f"[licenses] tag {tag!r}: {len(rows)} wide source(s)")
    for source, lic, decision, repo in rows:
        print(f"[licenses]   {source:14s} {','.join(lic) or 'none':16s} {decision}   ({repo})")
    bad = [source for source, _, decision, _ in rows if decision != "ok"]
    if bad:
        print(f"[licenses] NOT CLEAN: {bad} needed a license switch or have no record. A model trained on this tag cannot be described as trained on "
              f"sources whose cards carry a license the gate accepts.")
        return NOT_OK
    print("[licenses] every wide source passed the license gate without a switch")
    return OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
