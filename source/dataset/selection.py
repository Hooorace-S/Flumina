from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CaseSelection:
    """
    Ordered selection of labeled evaluation cases.

    Args:
        included (tuple[str, ...]): Requested identifiers present in labeled.txt.
        excluded (tuple[str, ...]): Requested identifiers absent from labeled.txt.
    """

    included: tuple[str, ...]
    excluded: tuple[str, ...]


def case_identifier(value: object) -> str:
    """
    Args:
        value (object): Case identifier from an external membership or metadata file.

    Returns:
        str: Nonempty identifier safe to use as one filename component.
    """
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or Path(value).name != value
        or value in {".", ".."}
    ):
        raise ValueError(f"Invalid case identifier: {value!r}")
    return value


def read_case_list(path: str | Path) -> tuple[str, ...]:
    """
    Args:
        path (str | Path): UTF-8 text file with one identifier per nonblank line.

    Returns:
        tuple[str, ...]: Unique case identifiers in the original file order.

    Raises:
        ValueError: If the list is empty or contains a duplicate or unsafe identifier.
    """
    source = Path(path)
    names = tuple(
        case_identifier(line.strip())
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Case list must be nonempty and duplicate-free: {source}")
    return names


def ensure_disjoint_splits(
    groups: Mapping[str, Collection[str]], identifier: str
) -> None:
    """
    Args:
        groups (Mapping[str, Collection[str]]): Complete membership or patient identifiers for each split.
        identifier (str): Kind of identifier reported when two splits overlap.

    Raises:
        ValueError: If two splits share an identifier.
    """
    for (left, left_names), (right, right_names) in combinations(groups.items(), 2):
        overlap = set(left_names).intersection(right_names)
        if overlap:
            raise ValueError(
                f"Dataset splits {left!r} and {right!r} overlap by {identifier}: {sorted(overlap)[:5]}"
            )
