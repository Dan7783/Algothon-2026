"""four_sigmas restricted to the pairs that survive false-discovery correction.

The 12 pairs below are the ones that pass Benjamini-Hochberg at 1% on days 1-1000,
out of all 1,225 stock pairs. Everything else in the book is unchanged.

Written after the competition as a post-mortem. See
docs/05-validation-and-overfitting/false-discovery-postmortem.md.

    python eval.py --module four_sigmas_clean_pairs --start 1001 --end 1500

PAIR_SUBSET in the environment swaps in another comma-separated list of pairs, which
experiments/_pair_fdr_postmortem.py uses for its comparisons ("none" trades no pairs).
"""
from __future__ import annotations

import os

import four_sigmas as core

CLEAN_PAIRS = (
    "AENO-NWIG", "CTGI-EELT", "EORC-NGTE", "HETT-ULXY", "HUXZ-ACAC", "RTTH-NAYO", "SMAH-ILVX",
    "ALUT-CCNS", "ACIX-ITPA", "BENI-MTNS", "BLBT-FWWG", "EAFC-MHRM",
)

_override = os.environ.get("PAIR_SUBSET")
_names = CLEAN_PAIRS if _override is None else [] if _override == "none" else _override.split(",")
_wanted = {frozenset(name.split("-")) for name in _names}

core.PAIR_CFGS = tuple(
    spec for spec in core.PAIR_CFGS if frozenset(core._pair_name(spec).split("-")) in _wanted
)
if len(core.PAIR_CFGS) != len(_wanted):
    raise RuntimeError("PAIR_SUBSET names a pair that is not in the four_sigmas book")

reset = core.reset
getMyPosition = core.getMyPosition
reset()
