"""Label-free query routing shared by H2/H3 (torch-free, so preflight can import it).

The CodaBench input ships reference image(s) + instruction text only: no `query_category`,
no `is_single`. Everything here is derived from what the input actually contains.
"""

from __future__ import annotations

from typing import Any

NEGATION_HINTS: tuple[str, ...] = (
    "without", " with no ", " not ", " never ", " no longer ", "remove", "removing",
    "exclude", "excluding", "avoid", "delete", "instead of", "drop the",
)

_EMPTY_SIGS = ("", "none", "nan")


def is_single_image(row: dict[str, Any]) -> bool:
    """True when the query carries exactly one reference image.

    Prefers the annotation column when present (licensed eval), otherwise derives it from
    `query_image_signature2`, which is what the private input exposes.
    """
    value = row.get("is_single")
    if value is not None:
        try:
            return bool(value)
        except Exception:
            pass
    sig2 = str(row.get("query_image_signature2") or "").strip().lower()
    return sig2 in _EMPTY_SIGS


def has_negation_wording(instruction: Any) -> bool:
    text = f" {str(instruction or '').lower()} "
    return any(hint in text for hint in NEGATION_HINTS)


def is_routed_hard(row: dict[str, Any]) -> bool:
    """True for queries a label-free router would send to the Stage 1.5 proxy path."""
    return (not is_single_image(row)) or has_negation_wording(row.get("instruction"))
