"""
guardrails.py — No-fabrication safety checks for clinical AI output
"""

import re
from typing import Optional

# ─────────────────────────────────────────────
# FABRICATION RISK PATTERNS
# ─────────────────────────────────────────────

# Phrases that suggest the model may be guessing / hallucinating
FABRICATION_RISK_PHRASES = [
    r"\blikely\b",
    r"\bprobably\b",
    r"\bpresumably\b",
    r"\bassuming\b",
    r"\btypically\b",
    r"\busually\b",
    r"\bgenerally speaking\b",
    r"\bin most cases\b",
    r"\bstandard dose\b",
    r"\bcommon practice\b",
    r"\bnormal for this condition\b",
    r"\bwould expect\b",
    r"\bshould be\b",
    r"\bmost patients\b",
    r"\bbased on clinical experience\b",
]

# Required safety markers that MUST appear in a valid summary
REQUIRED_SAFETY_MARKERS = [
    "DRAFT",
    "CLINICIAN REVIEW",
]

# Fields that must always be present (even if marked missing)
REQUIRED_FIELDS = [
    "PATIENT DEMOGRAPHICS",
    "PRINCIPAL DIAGNOSIS",
    "DISCHARGE MEDICATIONS",
    "ALLERGIES",
    "FOLLOW-UP",
    "PENDING RESULTS",
    "FLAGS FOR CLINICIAN REVIEW",
]


def check_fabrication_risk(text: str) -> dict:
    """
    Scans summary text for phrases that suggest fabrication or guessing.
    Returns a report with any risky phrases found.
    """
    result = {
        "passed": True,
        "fabrication_risks": [],
        "warnings": []
    }

    text_lower = text.lower()
    for pattern in FABRICATION_RISK_PHRASES:
        matches = re.findall(pattern, text_lower)
        if matches:
            result["fabrication_risks"].append({
                "pattern": pattern,
                "matches": matches,
                "warning": f"Possible speculation/fabrication: '{matches[0]}' — verify this is sourced from documents"
            })
            result["warnings"].append(f"⚠️ Fabrication risk: '{matches[0]}'")

    if result["fabrication_risks"]:
        result["passed"] = False

    return result


def check_required_fields(text: str) -> dict:
    """
    Verifies all required sections are present in the summary.
    """
    result = {
        "passed": True,
        "missing_fields": [],
        "warnings": []
    }
    text_upper = text.upper()
    for field in REQUIRED_FIELDS:
        if field.upper() not in text_upper:
            result["missing_fields"].append(field)
            result["warnings"].append(f"⚠️ Required section missing: '{field}'")

    if result["missing_fields"]:
        result["passed"] = False

    return result


def check_safety_markers(text: str) -> dict:
    """
    Verifies that mandatory safety markers (DRAFT, CLINICIAN REVIEW) are present.
    """
    result = {
        "passed": True,
        "missing_markers": [],
        "warnings": []
    }
    text_upper = text.upper()
    for marker in REQUIRED_SAFETY_MARKERS:
        if marker.upper() not in text_upper:
            result["missing_markers"].append(marker)
            result["warnings"].append(f"🚨 CRITICAL: Safety marker missing: '{marker}'")

    if result["missing_markers"]:
        result["passed"] = False

    return result


def run_all_guardrails(summary_text: str) -> dict:
    """
    Run all guardrail checks on a generated summary.
    Returns consolidated report.
    """
    fab_check = check_fabrication_risk(summary_text)
    field_check = check_required_fields(summary_text)
    marker_check = check_safety_markers(summary_text)

    all_warnings = (
        fab_check["warnings"] +
        field_check["warnings"] +
        marker_check["warnings"]
    )

    overall_passed = (
        field_check["passed"] and
        marker_check["passed"]
        # Fabrication risk is a warning, not a hard block
    )

    return {
        "overall_passed": overall_passed,
        "fabrication_check": fab_check,
        "required_fields_check": field_check,
        "safety_markers_check": marker_check,
        "all_warnings": all_warnings,
        "summary": (
            "✅ Guardrails passed" if overall_passed
            else "🚨 Guardrail issues detected — review before use"
        )
    }


def enforce_missing_data_markers(text: str, missing_fields: list[str]) -> str:
    """
    Post-process: inject [MISSING - CLINICIAN REVIEW REQUIRED] for any
    known missing fields that appear blank in the output.
    """
    for field in missing_fields:
        # Look for patterns like "Field: \n" or "Field: N/A" or "Field: unknown"
        patterns = [
            (rf"({re.escape(field)}:\s*)(N/A|Unknown|Not available|Not documented|\n)",
             rf"\1[MISSING - CLINICIAN REVIEW REQUIRED]\n")
        ]
        for pattern, replacement in patterns:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text
