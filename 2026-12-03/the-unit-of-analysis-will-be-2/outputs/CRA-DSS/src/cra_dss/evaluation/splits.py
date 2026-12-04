"""Target-year split boundaries for the proposed retrospective baseline."""

from typing import Literal

Split = Literal["train", "validation", "test"]
RELEASE_BUFFER_TARGET_YEARS = (2013, 2019)

_TARGET_YEARS: dict[Split, range] = {
    "train": range(1991, 2013),
    "validation": range(2014, 2019),
    "test": range(2020, 2026),
}


def split_for_target_year(target_year: int) -> Split | None:
    """Return the split for an outcome year, or None if it is excluded."""
    for split, years in _TARGET_YEARS.items():
        if target_year in years:
            return split
    return None


def target_year_bounds() -> dict[Split, tuple[int, int]]:
    """Return the inclusive boundaries for the reproduction manifest."""
    return {split: (years.start, years.stop - 1) for split, years in _TARGET_YEARS.items()}
