"""Unit tests. Run from the project root:  python -m unittest tests.test_r2t_data   or   python -m unittest discover -s tests -t .
Importing this package puts the project root, tests/, tools/ and training_scripts/ on sys.path, as the flat layout did."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools"), os.path.join(ROOT, "training_scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
