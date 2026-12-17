"""Puts the code folders on sys.path, so scripts can `import four_sigmas` by name.

Import this first, with the repo root already on sys.path. Research and archive
folders go last, so current modules win over older ones that share a name.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CURRENT = ("strategies", "tuning", "screening")
OLDER = ("archive/earlier_books", "research", "research/pairs_analysis", "archive", "archive/legacy", "archive/old_tuners")

for folder in reversed(CURRENT):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(1, str(ROOT / folder))
for folder in OLDER:
    if str(ROOT / folder) not in sys.path:
        sys.path.append(str(ROOT / folder))
