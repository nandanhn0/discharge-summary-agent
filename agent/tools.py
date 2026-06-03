"""
tools.py — Agent tools: PDF reading, drug interaction check, flagging, conflict detection
"""

import fitz  # PyMuPDF
import os
import json
import time
from typing import Optional
from rich.console import Console

console = Console()

# ─────────────────────────────────────────────
# TOOL 1: PDF Reader
# ─────────────────────────────────────────────

def read_pdf(pdf_path: str) -> dict:
    """
    Extract all text from a PDF file page by page.
    Returns dict with status, page_count, and full_text.
    Never crashes — reports failure gracefully.
    """
    result = {
        "tool": "read_pdf",
        "path": pdf_path,
        "status": None,
        "page_count": 0,
        "full_text": "",
        "pages": [],
        "error": None
    }
    try:
        if not os.path.exists(pdf_path):
            result["status"] = "error"
            result["error"] = f"File not found: {pdf_path}"
            return result

        doc = fitz.open(pdf_path)
        result["page_count"] = len(doc)
        all_text = []

        for i, page in enumerate(doc):
            text = page.get_text("text")
            result["pages"].append({
                "page": i + 1,
                "text": text.strip()
            })
            all_text.append(f"--- PAGE {i+1} ---\n{text.strip()}")

        doc.close()
        result["full_text"] = "\n\n".join(all_text)
        result["status"] = "success"

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


# ─────────────────────────────────────────────
# TOOL 2: Drug Interaction Checker (mocked)
# ─────────────────────────────────────────────

# Known interaction pairs (mock database)
DRUG_INTERACTIONS = {
    frozenset(["warfarin", "aspirin"]): "HIGH: Increased bleeding risk",
    frozenset(["metformin", "contrast"]): "HIGH: Risk of lactic acidosis — hold metformin before contrast",
    frozenset(["meropenem", "valproate"]): "HIGH: Meropenem significantly reduces valproate levels",
    frozenset(["insulin", "beta-blocker"]): "MODERATE: Beta-blockers can mask hypoglycaemia symptoms",
    frozenset(["tramadol", "ssri"]): "MODERATE: Serotonin syndrome risk",
    frozenset(["nsaid", "anticoagulant"]): "HIGH: Increased bleeding risk",
    frozenset(["dolo", "paracetamol"]): "MODERATE: Dolo contains paracetamol — duplicate dosing risk if combined",
    frozenset(["lantus", "actrapid"]): "INFO: Two insulin types in use — verify timing and dosing reconciliation",
}

def check_drug_interactions(medications: list[str]) -> dict:
    """
    Mock drug interaction checker.
    Input: list of medication names (lowercase)
    Returns flagged interactions.
    """
    result = {
        "tool": "check_drug_interactions",
        "status": "success",
        "medications_checked": medications,
        "interactions_found": [],
        "flags": []
    }
    try:
        meds_lower = [m.lower().strip() for m in medications]
        for i in range(len(meds_lower)):
            for j in range(i + 1, len(meds_lower)):
                pair = frozenset([meds_lower[i], meds_lower[j]])
                if pair in DRUG_INTERACTIONS:
                    interaction = {
                        "drug_1": meds_lower[i],
                        "drug_2": meds_lower[j],
                        "severity": DRUG_INTERACTIONS[pair]
                    }
                    result["interactions_found"].append(interaction)
                    result["flags"].append(
                        f"⚠️ INTERACTION [{DRUG_INTERACTIONS[pair]}]: {meds_lower[i]} + {meds_lower[j]}"
                    )
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


# ─────────────────────────────────────────────
# TOOL 3: Flag for Clinician Review
# ─────────────────────────────────────────────

def flag_for_review(issue_type: str, detail: str, severity: str = "MODERATE") -> dict:
    """
    Escalation tool — creates a structured flag for clinician review.
    severity: LOW | MODERATE | HIGH | CRITICAL
    issue_type: MISSING_DATA | CONFLICT | PENDING_RESULT | MEDICATION_CHANGE | SAFETY_CONCERN
    """
    valid_severities = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
    valid_types = ["MISSING_DATA", "CONFLICT", "PENDING_RESULT",
                   "MEDICATION_CHANGE", "SAFETY_CONCERN", "FABRICATION_RISK"]

    if severity not in valid_severities:
        severity = "MODERATE"
    if issue_type not in valid_types:
        issue_type = "MISSING_DATA"

    flag = {
        "tool": "flag_for_review",
        "status": "flagged",
        "severity": severity,
        "issue_type": issue_type,
        "detail": detail,
        "action_required": "CLINICIAN REVIEW REQUIRED BEFORE FINALIZATION"
    }
    return flag


# ─────────────────────────────────────────────
# TOOL 4: Conflict Detector
# ─────────────────────────────────────────────

def detect_conflicts(field: str, values: list[dict]) -> dict:
    """
    Detects conflicting values for a clinical field across multiple source documents.
    values: list of {"source": "doc_name", "value": "..."}
    """
    result = {
        "tool": "detect_conflicts",
        "field": field,
        "status": "no_conflict",
        "values": values,
        "conflict_detail": None,
        "flag": None
    }
    if not values:
        result["status"] = "no_data"
        return result

    unique_vals = set(v["value"].strip().lower() for v in values if v.get("value"))
    if len(unique_vals) > 1:
        result["status"] = "conflict_detected"
        sources = [f"{v['source']}: '{v['value']}'" for v in values]
        result["conflict_detail"] = f"Conflicting values for '{field}': " + " | ".join(sources)
        result["flag"] = flag_for_review(
            issue_type="CONFLICT",
            detail=result["conflict_detail"],
            severity="HIGH"
        )
    return result


# ─────────────────────────────────────────────
# TOOL 5: Medication Reconciliation
# ─────────────────────────────────────────────

def reconcile_medications(admission_meds: list[str], discharge_meds: list[str]) -> dict:
    """
    Compares admission vs discharge medications.
    Flags additions, removals, and unexplained changes.
    """
    result = {
        "tool": "reconcile_medications",
        "status": "success",
        "admission_meds": admission_meds,
        "discharge_meds": discharge_meds,
        "added": [],
        "stopped": [],
        "continued": [],
        "flags": []
    }
    try:
        adm = set(m.lower().strip() for m in admission_meds)
        dis = set(m.lower().strip() for m in discharge_meds)

        result["added"] = sorted(list(dis - adm))
        result["stopped"] = sorted(list(adm - dis))
        result["continued"] = sorted(list(adm & dis))

        for med in result["added"]:
            result["flags"].append(
                flag_for_review(
                    issue_type="MEDICATION_CHANGE",
                    detail=f"NEW medication at discharge: '{med}' — reason not documented in source notes. Flag for reconciliation.",
                    severity="MODERATE"
                )
            )
        for med in result["stopped"]:
            result["flags"].append(
                flag_for_review(
                    issue_type="MEDICATION_CHANGE",
                    detail=f"STOPPED medication: '{med}' was on admission list but not on discharge list — reason not documented.",
                    severity="MODERATE"
                )
            )
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


# ─────────────────────────────────────────────
# TOOL REGISTRY — for agent to look up
# ─────────────────────────────────────────────

TOOL_REGISTRY = {
    "read_pdf": read_pdf,
    "check_drug_interactions": check_drug_interactions,
    "flag_for_review": flag_for_review,
    "detect_conflicts": detect_conflicts,
    "reconcile_medications": reconcile_medications,
}

TOOL_DESCRIPTIONS = """
Available tools:
1. read_pdf(pdf_path) — Extract text from a PDF file
2. check_drug_interactions(medications: list) — Check for drug interactions (mocked)
3. flag_for_review(issue_type, detail, severity) — Escalate an issue for clinician review
4. detect_conflicts(field, values: list of {source, value}) — Detect conflicting values across notes
5. reconcile_medications(admission_meds, discharge_meds) — Compare and flag medication changes
"""
