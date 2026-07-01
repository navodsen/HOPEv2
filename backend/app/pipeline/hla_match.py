"""
hla_match.py

Deterministic HLA compatibility scoring (6-point scale: HLA-A, HLA-B, HLA-DR).

This module is intentionally rule-based, not ML-based. HLA antigen matching
is an exact-comparison problem when both reports are at the same allele
resolution -- there is nothing to "learn" here, so a trained model would
just be re-deriving arithmetic. ML has a real role downstream (e.g.
resolution harmonisation, eplet-level risk scoring) but the core 6-point
match is rule-based by design.

Core data model
----------------
A single HLA report is represented as a dict mapping locus -> (allele_1, allele_2):

    {
        "A":  ("02:01", "03:01"),
        "B":  ("07:02", "08:01"),
        "DR": ("15:01", "04:01"),
    }

Loci are compared independently. Within a locus, matching is set-based
(order of allele_1 / allele_2 does not matter), and homozygous typings
(allele_1 == allele_2) are handled correctly per standard transplant
matching convention -- see `score_locus` docstring for the exact rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional
import pandas as pd
import re


# ---------------------------------------------------------------------------
# Allele normalisation
# ---------------------------------------------------------------------------

# Matches optional "A*", "HLA-A*", "A" prefixes, captures the numeric fields.
_ALLELE_RE = re.compile(
    r"""^\s*
        (?:HLA-)?           # optional HLA- prefix
        (?:[A-Za-z]+\*)?    # optional locus prefix like 'A*' or 'DRB1*'
        (\d{1,3})           # field 1 (e.g. 02)
        (?::(\d{1,3}))?     # field 2 (e.g. 01)
        (?::(\d{1,3}))?     # field 3, ignored for 2-field comparison
        (?::(\d{1,3}))?     # field 4, ignored for 2-field comparison
        \w*                 # trailing suffix letters (e.g. 'N', 'L') ignored
        \s*$""",
    re.VERBOSE,
)


def normalize_allele(raw: str) -> str:
    """
    Normalise an allele string to 2-field resolution, e.g.:
        "A*02:01"      -> "02:01"
        "HLA-A*02:01"  -> "02:01"
        "02:01:01"     -> "02:01"
        "0201"         -> "02:01"   (best-effort 4-digit compact form)
        "02"           -> "02"      (1-field, left as-is)

    Raises ValueError on strings that don't look like an allele at all,
    so malformed input fails loudly rather than silently mismatching.
    """
    if raw is None:
        raise ValueError("Allele value is missing (None).")

    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Allele value is empty/missing: {raw!r}")

    # Compact 4-digit form like "0201" -> "02:01"
    if re.fullmatch(r"\d{4}", s):
        return f"{s[:2]}:{s[2:]}"

    m = _ALLELE_RE.match(s)
    if not m:
        raise ValueError(f"Could not parse allele string: {raw!r}")

    field1, field2 = m.group(1), m.group(2)
    field1 = field1.zfill(2)
    if field2 is None:
        return field1  # 1-field resolution, e.g. serological "A2"
    field2 = field2.zfill(2)
    return f"{field1}:{field2}"


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

SUPPORTED_LOCI_6PT = ("A", "B", "DR")


@dataclass
class HLAReport:
    """A single typed individual's HLA alleles, keyed by locus."""

    patient_id: str
    alleles: Dict[str, Tuple[str, str]] = field(default_factory=dict)

    def get_locus(self, locus: str) -> Tuple[str, str]:
        if locus not in self.alleles:
            raise KeyError(
                f"Locus '{locus}' not present in report for {self.patient_id}. "
                f"Available loci: {sorted(self.alleles.keys())}"
            )
        return self.alleles[locus]


@dataclass
class LocusMatchResult:
    locus: str
    recipient_alleles: Tuple[str, str]
    donor_alleles: Tuple[str, str]
    matched_count: int  # 0, 1, or 2
    matched_alleles: List[str]

    @property
    def max_possible(self) -> int:
        return 2


@dataclass
class CompatibilityResult:
    recipient_id: str
    donor_id: str
    locus_results: List[LocusMatchResult]

    @property
    def matched_total(self) -> int:
        return sum(r.matched_count for r in self.locus_results)

    @property
    def max_total(self) -> int:
        return sum(r.max_possible for r in self.locus_results)

    @property
    def score_fraction(self) -> str:
        return f"{self.matched_total}/{self.max_total}"

    def summary_table(self) -> pd.DataFrame:
        rows = [
            {
                "locus": f"HLA-{r.locus}",
                "recipient": "/".join(r.recipient_alleles),
                "donor": "/".join(r.donor_alleles),
                "matched": f"{r.matched_count}/{r.max_possible}",
                "matched_alleles": ", ".join(r.matched_alleles) or "-",
            }
            for r in self.locus_results
        ]
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        return (
            f"CompatibilityResult(recipient={self.recipient_id!r}, "
            f"donor={self.donor_id!r}, score={self.score_fraction})"
        )


# ---------------------------------------------------------------------------
# Matching logic
# ---------------------------------------------------------------------------

def score_locus(
    locus: str,
    recipient: Tuple[str, str],
    donor: Tuple[str, str],
) -> LocusMatchResult:
    """
    Score a single locus using standard transplant-matching convention.

    Rule: build a multiset of the recipient's two alleles and the donor's
    two alleles. The matched count is the size of the multiset
    intersection, capped at 2. This correctly handles:

      - Simple case: {02:01, 03:01} vs {02:01, 11:01} -> 1 match (02:01)
      - Full match:  {02:01, 03:01} vs {02:01, 03:01}  -> 2 matches
      - Recipient homozygous: {02:01, 02:01} vs {02:01, 03:01}
            -> 1 match (only one '02:01' to draw from on the donor side)
      - Both homozygous, same allele: {02:01, 02:01} vs {02:01, 02:01}
            -> 2 matches (counted as a full match, standard convention)
    """
    rec_norm = [normalize_allele(a) for a in recipient]
    don_norm = [normalize_allele(a) for a in donor]

    # Warn if resolution levels are mixed (1-field vs 2-field): serological
    # alleles like "02" will never match molecular alleles like "02:01",
    # silently producing zero matches at this locus.
    def _resolution(allele: str) -> int:
        return 2 if ":" in allele else 1

    all_resolutions = [_resolution(a) for a in rec_norm + don_norm]
    if len(set(all_resolutions)) > 1:
        import warnings
        warnings.warn(
            f"HLA-{locus}: mixed allele resolution detected "
            f"(recipient={rec_norm}, donor={don_norm}). "
            f"Serological (1-field) alleles like '02' will never match "
            f"molecular (2-field) alleles like '02:01', producing artificially "
            f"zero matches at this locus. Harmonise all alleles to the same "
            f"resolution before scoring.",
            UserWarning,
            stacklevel=3,
        )

    don_pool = list(don_norm)  # mutable pool to draw from, multiset semantics
    matched: List[str] = []
    for allele in rec_norm:
        if allele in don_pool:
            don_pool.remove(allele)
            matched.append(allele)

    return LocusMatchResult(
        locus=locus,
        recipient_alleles=tuple(rec_norm),
        donor_alleles=tuple(don_norm),
        matched_count=len(matched),
        matched_alleles=matched,
    )


def compute_compatibility(
    recipient: HLAReport,
    donor: HLAReport,
    loci: Tuple[str, ...] = SUPPORTED_LOCI_6PT,
) -> CompatibilityResult:
    """
    Compute the N-point compatibility score (default 6-point: A, B, DR)
    between a recipient and donor HLAReport.
    """
    locus_results = [
        score_locus(locus, recipient.get_locus(locus), donor.get_locus(locus))
        for locus in loci
    ]
    return CompatibilityResult(
        recipient_id=recipient.patient_id,
        donor_id=donor.patient_id,
        locus_results=locus_results,
    )


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_report_from_csv(
    path: str,
    patient_id: Optional[str] = None,
    patient_id_col: str = "patient_id",
    locus_col: str = "locus",
    allele1_col: str = "allele_1",
    allele2_col: str = "allele_2",
) -> HLAReport:
    """
    Load a single HLAReport from a CSV in long format:

        patient_id, locus, allele_1, allele_2
        P001,       A,     02:01,    03:01
        P001,       B,     07:02,    08:01
        P001,       DR,    15:01,    04:01

    If the CSV contains multiple patient_ids, you must pass `patient_id`
    to select which one to load. If the CSV has only one patient_id (or
    none at all -- a single-report file), it is inferred automatically.
    """
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]

    missing_cols = {locus_col, allele1_col, allele2_col} - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"CSV at {path!r} is missing required columns: {sorted(missing_cols)}. "
            f"Found columns: {list(df.columns)}"
        )

    if patient_id_col in df.columns:
        ids = df[patient_id_col].dropna().unique().tolist()
        if patient_id is None:
            if len(ids) == 1:
                patient_id = ids[0]
            elif len(ids) == 0:
                patient_id = "unknown"
            else:
                raise ValueError(
                    f"CSV at {path!r} contains multiple patient_ids {ids}; "
                    f"pass patient_id= to select one."
                )
        df = df[df[patient_id_col] == patient_id]
    elif patient_id is None:
        patient_id = "unknown"

    alleles: Dict[str, Tuple[str, str]] = {}
    for _, row in df.iterrows():
        locus = str(row[locus_col]).strip().upper().replace("HLA-", "")
        a1, a2 = row[allele1_col], row[allele2_col]
        alleles[locus] = (a1, a2)

    if not alleles:
        raise ValueError(
            f"No allele rows found in {path!r} for patient_id={patient_id!r}."
        )

    return HLAReport(patient_id=str(patient_id), alleles=alleles)


def load_reports_from_combined_csv(
    path: str,
    role_col: str = "report_role",
    patient_id_col: str = "patient_id",
    locus_col: str = "locus",
    allele1_col: str = "allele_1",
    allele2_col: str = "allele_2",
) -> Dict[str, HLAReport]:
    """
    Load both recipient and donor reports from a single combined CSV that
    has a `report_role` column with values like 'recipient' / 'donor'.

    Returns a dict: {"recipient": HLAReport, "donor": HLAReport}
    """
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]

    required = {role_col, locus_col, allele1_col, allele2_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Combined CSV at {path!r} is missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    reports: Dict[str, HLAReport] = {}
    for role, group in df.groupby(role_col):
        role_key = str(role).strip().lower()
        alleles: Dict[str, Tuple[str, str]] = {}
        pid = "unknown"
        for _, row in group.iterrows():
            locus = str(row[locus_col]).strip().upper().replace("HLA-", "")
            alleles[locus] = (row[allele1_col], row[allele2_col])
            if patient_id_col in group.columns and pd.notna(row.get(patient_id_col)):
                pid = str(row[patient_id_col])
        reports[role_key] = HLAReport(patient_id=pid, alleles=alleles)

    return reports


# ---------------------------------------------------------------------------
# Wide-format CSV support: patient_id,A1,A2,B1,B2,DR1,DR2
# ---------------------------------------------------------------------------

# Default column -> locus mapping for the wide schema. Override via the
# `locus_columns` argument if your headers differ (e.g. "HLA_A1" instead of "A1").
DEFAULT_WIDE_LOCUS_COLUMNS: Dict[str, Tuple[str, str]] = {
    "A": ("A1", "A2"),
    "B": ("B1", "B2"),
    "DR": ("DR1", "DR2"),
}


def report_from_row(
    row: "pd.Series",
    patient_id_col: str = "patient_id",
    locus_columns: Dict[str, Tuple[str, str]] = None,
) -> HLAReport:
    """
    Build a single HLAReport from one row of a wide-format dataframe/Series,
    e.g. columns: patient_id, A1, A2, B1, B2, DR1, DR2.

    `locus_columns` maps locus name -> (col_for_allele1, col_for_allele2).
    Defaults to DEFAULT_WIDE_LOCUS_COLUMNS (A/B/DR, matching the 6-point scale).
    """
    locus_columns = locus_columns or DEFAULT_WIDE_LOCUS_COLUMNS

    missing = []
    for locus, (c1, c2) in locus_columns.items():
        if c1 not in row.index or c2 not in row.index:
            missing.append((locus, c1, c2))
    if missing:
        raise ValueError(
            f"Row is missing expected allele columns: {missing}. "
            f"Available columns: {list(row.index)}"
        )

    alleles = {
        locus: (row[c1], row[c2]) for locus, (c1, c2) in locus_columns.items()
    }
    pid = str(row[patient_id_col]) if patient_id_col in row.index else "unknown"
    return HLAReport(patient_id=pid, alleles=alleles)


def load_wide_csv(
    path_or_df,
    patient_id_col: str = "patient_id",
    locus_columns: Dict[str, Tuple[str, str]] = None,
) -> Dict[str, HLAReport]:
    """
    Load every patient from a wide-format CSV (or an already-loaded
    DataFrame) into a dict of {patient_id: HLAReport}.

    Expected columns by default: patient_id, A1, A2, B1, B2, DR1, DR2
    (case-insensitive; pass locus_columns= to override).

    Usage for a recipient/donor pair stored as two rows in one file:

        reports = load_wide_csv("patients.csv")
        result = compute_compatibility(reports["P001"], reports["D001"])
    """
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        df = pd.read_csv(path_or_df, dtype=str)

    df.columns = [c.strip() for c in df.columns]
    # Case-insensitive column matching: build a lookup from lowercased -> actual name
    col_lookup = {c.lower(): c for c in df.columns}

    locus_columns = locus_columns or DEFAULT_WIDE_LOCUS_COLUMNS
    resolved_locus_columns: Dict[str, Tuple[str, str]] = {}
    missing_cols = []
    for locus, (c1, c2) in locus_columns.items():
        actual_c1 = col_lookup.get(c1.lower())
        actual_c2 = col_lookup.get(c2.lower())
        if actual_c1 is None or actual_c2 is None:
            missing_cols.append((locus, c1, c2))
        else:
            resolved_locus_columns[locus] = (actual_c1, actual_c2)

    if missing_cols:
        raise ValueError(
            f"CSV is missing expected columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    actual_pid_col = col_lookup.get(patient_id_col.lower())
    if actual_pid_col is None:
        raise ValueError(
            f"CSV is missing patient_id column '{patient_id_col}'. "
            f"Found columns: {list(df.columns)}"
        )

    reports: Dict[str, HLAReport] = {}
    for _, row in df.iterrows():
        report = report_from_row(
            row, patient_id_col=actual_pid_col, locus_columns=resolved_locus_columns
        )
        reports[report.patient_id] = report

    return reports
