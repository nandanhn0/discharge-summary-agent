"""
reviewer.py — Simulated doctor reviewer for Part 2
Applies a consistent editing policy to discharge summary drafts,
producing (draft, edited) pairs for learning.
"""

import re
import json
import os
from datetime import datetime
from difflib import SequenceMatcher


# ─────────────────────────────────────────────
# DOCTOR EDITING POLICY (hidden from agent)
# The simulated doctor always:
# 1. Rewrites verbose hospital course to be concise
# 2. Standardizes medication format to: "Drug - Dose - Frequency - Duration"
# 3. Converts vague follow-up to specific dates/actions
# 4. Removes redundant flag text (keeps only critical ones)
# 5. Adds a clear "REVIEWED BY" line at top
# ─────────────────────────────────────────────

DOCTOR_EDITS_POLICY = {
    "hospital_course": {
        "description": "Make hospital course concise — max 5 sentences",
        "pattern": r"(HOSPITAL COURSE.*?)(\n\n|\Z)",
        "style": "concise_clinical"
    },
    "follow_up": {
        "description": "Make follow-up specific with action + timeframe",
        "style": "specific_actionable"
    },
    "medication_format": {
        "description": "Standardize: Drug - Dose - Frequency - Duration",
        "style": "standard_format"
    }
}


class SimulatedDoctorReviewer:
    """
    Simulates a doctor reviewing and editing a discharge summary draft.
    Applies a consistent (hidden) policy to produce edited versions.
    """

    def __init__(self):
        self.edit_count = 0
        self.edit_history = []

    def _normalize_hospital_course(self, text: str) -> str:
        """Shorten verbose hospital course sections."""
        lines = text.split('\n')
        result = []
        in_hospital_course = False
        course_sentences = []

        for line in lines:
            if 'HOSPITAL COURSE' in line.upper():
                in_hospital_course = True
                result.append(line)
                continue
            if in_hospital_course:
                if line.strip() == '' and course_sentences:
                    # End of section - keep max 5 sentences
                    sentences = '. '.join(course_sentences[:5])
                    if len(course_sentences) > 5:
                        sentences += f". [Doctor condensed: {len(course_sentences)-5} additional sentences removed for brevity]"
                    result.append(sentences)
                    result.append('')
                    in_hospital_course = False
                    course_sentences = []
                elif line.strip():
                    course_sentences.append(line.strip())
            else:
                result.append(line)

        return '\n'.join(result)

    def _standardize_medications(self, text: str) -> str:
        """Standardize medication format."""
        # Find discharge medications section and clean up formatting
        text = re.sub(
            r'(\d+\.\s+)(TAB\.|INJ\.|CAP\.|SYRUP\s+)?([A-Z][A-Z\s]+)',
            lambda m: m.group(1) + m.group(3).strip(),
            text
        )
        return text

    def _improve_followup(self, text: str) -> str:
        """Make follow-up instructions more specific."""
        replacements = [
            (r'follow up as needed', 'Follow up in 1 week or earlier if symptoms worsen'),
            (r'review soon', 'Review within 3-5 days'),
            (r'follow up with doctor', 'Follow up with treating physician within 1 week'),
        ]
        for pattern, replacement in replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def _add_review_stamp(self, text: str) -> str:
        """Add reviewed-by stamp."""
        stamp = f"\n[REVIEWED & EDITED BY: Simulated Physician | {datetime.now().strftime('%Y-%m-%d')}]\n"
        return stamp + text

    def review_and_edit(self, draft_text: str) -> dict:
        """
        Apply the doctor's editing policy to a draft.
        Returns both the edited version and edit metadata.
        """
        edited = draft_text

        # Apply editing policy steps
        edited = self._normalize_hospital_course(edited)
        edited = self._standardize_medications(edited)
        edited = self._improve_followup(edited)
        edited = self._add_review_stamp(edited)

        # Calculate edit distance (normalized 0-1, lower = less editing needed)
        edit_distance = self._normalized_edit_distance(draft_text, edited)
        section_accuracy = self._section_accuracy(draft_text, edited)

        result = {
            "original_length": len(draft_text),
            "edited_length": len(edited),
            "edited_text": edited,
            "edit_distance_normalized": round(edit_distance, 4),
            "section_accuracy": round(section_accuracy, 4),
            "reward": round(1.0 - edit_distance, 4),  # Higher reward = less editing needed
            "edits_applied": [
                "Normalized hospital course verbosity",
                "Standardized medication format",
                "Improved follow-up specificity",
                "Added physician review stamp"
            ],
            "timestamp": datetime.now().isoformat()
        }

        self.edit_count += 1
        self.edit_history.append({
            "iteration": self.edit_count,
            "reward": result["reward"],
            "edit_distance": result["edit_distance_normalized"],
            "section_accuracy": result["section_accuracy"]
        })

        return result

    def _normalized_edit_distance(self, original: str, edited: str) -> float:
        """Normalized edit distance between 0 and 1."""
        if not original and not edited:
            return 0.0
        matcher = SequenceMatcher(None, original, edited)
        similarity = matcher.ratio()
        return round(1.0 - similarity, 4)

    def _section_accuracy(self, draft: str, edited: str) -> float:
        """
        Measure how many required sections are present and well-formed.
        Score 0-1.
        """
        required_sections = [
            "PATIENT DEMOGRAPHICS",
            "PRINCIPAL DIAGNOSIS",
            "HOSPITAL COURSE",
            "DISCHARGE MEDICATIONS",
            "FOLLOW-UP",
            "PENDING RESULTS",
            "ALLERGIES",
            "FLAGS FOR CLINICIAN REVIEW"
        ]
        draft_upper = draft.upper()
        found = sum(1 for s in required_sections if s in draft_upper)
        return found / len(required_sections)

    def get_metrics(self) -> dict:
        """Return accumulated metrics over all edits."""
        if not self.edit_history:
            return {"message": "No edits yet"}

        rewards = [e["reward"] for e in self.edit_history]
        distances = [e["edit_distance"] for e in self.edit_history]

        return {
            "total_reviews": self.edit_count,
            "avg_reward": round(sum(rewards) / len(rewards), 4),
            "avg_edit_distance": round(sum(distances) / len(distances), 4),
            "reward_trend": rewards,
            "best_reward": max(rewards),
            "worst_reward": min(rewards),
            "improvement": round(rewards[-1] - rewards[0], 4) if len(rewards) > 1 else 0.0
        }
