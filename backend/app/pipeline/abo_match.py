"""
abo_match.py

Stage 1 of the kidney matching pipeline: ABO blood-type compatibility.

This is a HARD FILTER, not a score. ABO-incompatible transplants cause
hyperacute rejection and are not viable without specialized desensitization
protocols (which are out of scope here) -- so incompatible pairs are
excluded entirely, not down-ranked.

Standard ABO compatibility rules for organ donation:
    Donor O  -> can give to: O, A, B, AB   (universal donor)
    Donor A  -> can give to: A, AB
    Donor B  -> can give to: B, AB
    Donor AB -> can give to: AB only       (universal recipient, but can only
                                             donate to other AB patients)

Note this is the REVERSE direction from blood transfusion compatibility in
terms of phrasing, but the same underlying logic: O is the universal donor,
AB is the universal recipient.
"""

from __future__ import annotations
from typing import Set, Dict

VALID_BLOOD_TYPES = {"O", "A", "B", "AB"}

# donor_type -> set of recipient_types they can safely donate to
DONOR_COMPATIBILITY: Dict[str, Set[str]] = {
    "O": {"O", "A", "B", "AB"},
    "A": {"A", "AB"},
    "B": {"B", "AB"},
    "AB": {"AB"},
}


def normalize_blood_type(raw: str) -> str:
    """
    Normalize a blood type string, stripping Rh factor (+/-) since Rh
    status does not affect organ transplant ABO compatibility (unlike
    blood transfusion, where Rh matters). E.g. "O+" -> "O", "ab-" -> "AB".
    """
    if raw is None:
        raise ValueError("Blood type is missing (None).")
    s = str(raw).strip().upper().replace("+", "").replace("-", "").replace(" ", "")
    if s not in VALID_BLOOD_TYPES:
        raise ValueError(
            f"Could not parse blood type: {raw!r} (normalized to {s!r}, "
            f"expected one of {sorted(VALID_BLOOD_TYPES)})"
        )
    return s


def is_abo_compatible(donor_blood_type: str, recipient_blood_type: str) -> bool:
    """
    Returns True if a donor of the given blood type can safely donate to
    a recipient of the given blood type, under standard (non-desensitized)
    ABO compatibility rules.
    """
    donor = normalize_blood_type(donor_blood_type)
    recipient = normalize_blood_type(recipient_blood_type)
    return recipient in DONOR_COMPATIBILITY[donor]


def filter_compatible_donors(recipient_blood_type: str, donor_pool: "pd.DataFrame",
                              donor_blood_type_col: str = "Donor_BloodType") -> "pd.DataFrame":
    """
    Filter a donor pool DataFrame down to only ABO-compatible donors for a
    given recipient. Returns a copy of the filtered DataFrame (original
    row order and index preserved for traceability).
    """
    import pandas as pd  # local import keeps this module dependency-light

    recipient_norm = normalize_blood_type(recipient_blood_type)
    mask = donor_pool[donor_blood_type_col].apply(
        lambda dt: is_abo_compatible(dt, recipient_norm)
    )
    return donor_pool[mask].copy()
