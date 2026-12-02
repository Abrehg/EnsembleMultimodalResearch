# CHANGELOG: models/Experts/ExpRegistry.py

## Round 1 -- `remove_expert` fixed, `after_load` hook (2026-10-18)
- **Bug fixed**: `remove_expert` did `del self._embeddings[idx]`, but `nn.ParameterList` has no `__delitem__`, so removing an expert always raised `AttributeError` (found when `reasoning_to_text.py` tried to drop the unused `local_mem` and `internet_search` experts). It now rebuilds the list from the same Parameter objects without the removed one.
- **`after_load`** (default `None`): an optional callable run at the end of `load_weights`; `Logic.FixedSequenceRouter` uses it to put its constant embeddings back after a load. The default behaviour is unchanged.
**Verified**: `test_fixed_sequence.py` (removing an expert keeps the constants; a learned checkpoint loads and the constants return).
