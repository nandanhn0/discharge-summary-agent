"""
learner.py — Learning mechanism for Part 2
Uses accumulated doctor edits to improve future drafts via
correction-memory injection into prompts (contextual approach).
"""

import json
import os
from datetime import datetime
from difflib import SequenceMatcher


class CorrectionMemory:
    """
    Stores patterns from doctor edits and injects them into
    future prompts to improve discharge summary quality.

    Approach: Prompt-based contextual correction memory
    - Accumulate (draft_section, edited_section) pairs
    - Extract patterns of what doctors consistently fix
    - Inject learned patterns as few-shot examples in synthesis prompt
    - Measure reward = 1 - normalized_edit_distance

    This is lightweight, transparent, and preserves clinical safety
    (we're improving style/structure, not medical content).
    """

    def __init__(self, memory_file: str = "output/correction_memory.json"):
        self.memory_file = memory_file
        self.memories = []
        self.iteration = 0
        self.metrics_history = []
        self._load()

    def _load(self):
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, encoding="utf-8") as f:
                    data = json.load(f)
                    self.memories = data.get("memories", [])
                    self.iteration = data.get("iteration", 0)
                    self.metrics_history = data.get("metrics_history", [])
            except Exception:
                pass

    def _save(self):
        os.makedirs(os.path.dirname(self.memory_file) if os.path.dirname(self.memory_file) else ".", exist_ok=True)
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump({
                "memories": self.memories[-20:],  # Keep last 20
                "iteration": self.iteration,
                "metrics_history": self.metrics_history
            }, f, indent=2)

    def add_edit(self, draft: str, edited: str, reward: float, edit_distance: float):
        """Record a doctor edit and extract learnable patterns."""
        self.iteration += 1

        # Extract what changed (simplified diff of key sections)
        patterns = self._extract_patterns(draft, edited)

        self.memories.append({
            "iteration": self.iteration,
            "reward": reward,
            "edit_distance": edit_distance,
            "patterns": patterns,
            "timestamp": datetime.now().isoformat()
        })

        self.metrics_history.append({
            "iteration": self.iteration,
            "reward": reward,
            "edit_distance": edit_distance
        })

        self._save()

    def _extract_patterns(self, draft: str, edited: str) -> list:
        """Extract high-level patterns from draft vs edited."""
        patterns = []

        # Check if hospital course was shortened
        draft_hc = self._extract_section(draft, "HOSPITAL COURSE")
        edited_hc = self._extract_section(edited, "HOSPITAL COURSE")
        if draft_hc and edited_hc and len(edited_hc) < len(draft_hc) * 0.8:
            patterns.append({
                "type": "verbosity_reduction",
                "section": "hospital_course",
                "guidance": "Keep hospital course concise — 3-5 sentences maximum"
            })

        # Check if follow-up was made more specific
        draft_fu = self._extract_section(draft, "FOLLOW-UP")
        edited_fu = self._extract_section(edited, "FOLLOW-UP")
        if draft_fu and edited_fu and edited_fu != draft_fu:
            patterns.append({
                "type": "specificity_improvement",
                "section": "follow_up",
                "guidance": "Follow-up should specify exact timeframe and action (e.g., 'Review in 1 week')"
            })

        return patterns

    def _extract_section(self, text: str, section_name: str) -> str:
        """Extract a section from summary text."""
        lines = text.split('\n')
        result = []
        in_section = False
        for line in lines:
            if section_name in line.upper():
                in_section = True
                continue
            if in_section:
                if any(s in line.upper() for s in ['===', '---', 'SECTION', 'PART']) and line.strip():
                    break
                result.append(line)
        return '\n'.join(result).strip()

    def get_prompt_injection(self) -> str:
        """
        Generate a prompt injection based on accumulated corrections.
        This is added to the synthesis prompt to guide future generations.
        """
        if not self.memories:
            return ""

        # Collect all unique guidance patterns
        all_patterns = []
        for mem in self.memories[-10:]:  # Use last 10 memories
            for p in mem.get("patterns", []):
                guidance = p.get("guidance", "")
                if guidance and guidance not in all_patterns:
                    all_patterns.append(guidance)

        if not all_patterns:
            return ""

        injection = "\n\nLEARNED CORRECTIONS FROM DOCTOR FEEDBACK:\n"
        injection += "Based on previous clinician reviews, please follow these guidelines:\n"
        for i, pattern in enumerate(all_patterns[:5], 1):
            injection += f"{i}. {pattern}\n"

        avg_reward = sum(m["reward"] for m in self.metrics_history[-5:]) / min(5, len(self.metrics_history))
        injection += f"\n[Current average quality reward: {avg_reward:.3f} — target: >0.85]\n"

        return injection

    def get_improvement_report(self) -> dict:
        """Generate before/after improvement report."""
        if len(self.metrics_history) < 2:
            return {
                "message": "Need at least 2 iterations to show improvement",
                "iterations": len(self.metrics_history)
            }

        first = self.metrics_history[0]
        last = self.metrics_history[-1]
        rewards = [m["reward"] for m in self.metrics_history]
        distances = [m["edit_distance"] for m in self.metrics_history]

        return {
            "total_iterations": len(self.metrics_history),
            "before": {
                "reward": first["reward"],
                "edit_distance": first["edit_distance"],
                "iteration": first["iteration"]
            },
            "after": {
                "reward": last["reward"],
                "edit_distance": last["edit_distance"],
                "iteration": last["iteration"]
            },
            "improvement": {
                "reward_delta": round(last["reward"] - first["reward"], 4),
                "edit_distance_reduction": round(first["edit_distance"] - last["edit_distance"], 4),
                "improved": last["reward"] > first["reward"]
            },
            "reward_curve": rewards,
            "edit_distance_curve": distances,
            "limitations": [
                "Cold-start: first few iterations have no correction signal",
                "Style gaming risk: agent could lower edit distance by becoming vaguer",
                "Safety constraint: learning only affects structure/style, never clinical content",
                "The no-fabrication guardrail is never relaxed by the learning loop",
                "Missing-data flags are preserved regardless of reward signal"
            ]
        }


class Part2Runner:
    """Runs Part 2: multiple iterations of draft → review → learn → improve"""

    def __init__(self, output_dir: str = "output"):
        from part2.reviewer import SimulatedDoctorReviewer
        self.reviewer = SimulatedDoctorReviewer()
        self.memory = CorrectionMemory(
            memory_file=os.path.join(output_dir, "correction_memory.json")
        )
        self.output_dir = output_dir
        self.results = []

    def run_iteration(self, draft_text: str, iteration: int) -> dict:
        """Run one iteration: review draft, record edits, update memory."""

        # Step 1: Doctor reviews draft
        review_result = self.reviewer.review_and_edit(draft_text)

        # Step 2: Record in correction memory
        self.memory.add_edit(
            draft=draft_text,
            edited=review_result["edited_text"],
            reward=review_result["reward"],
            edit_distance=review_result["edit_distance_normalized"]
        )

        # Step 3: Get updated prompt injection for next iteration
        prompt_injection = self.memory.get_prompt_injection()

        result = {
            "iteration": iteration,
            "reward": review_result["reward"],
            "edit_distance": review_result["edit_distance_normalized"],
            "section_accuracy": review_result["section_accuracy"],
            "prompt_injection_length": len(prompt_injection),
            "learned_patterns": len(self.memory.memories[-1].get("patterns", []))
        }

        self.results.append(result)
        return result

    def generate_report(self) -> dict:
        """Generate full Part 2 improvement report."""
        improvement = self.memory.get_improvement_report()
        reviewer_metrics = self.reviewer.get_metrics()

        report = {
            "part2_summary": improvement,
            "reviewer_metrics": reviewer_metrics,
            "iterations": self.results,
            "prompt_injection_available": bool(self.memory.get_prompt_injection()),
            "current_prompt_injection": self.memory.get_prompt_injection()
        }

        # Save report
        os.makedirs(self.output_dir, exist_ok=True)
        report_path = os.path.join(self.output_dir, "part2_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return report, report_path
