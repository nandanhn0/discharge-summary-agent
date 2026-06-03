"""
orchestrator.py — Main agentic loop for discharge summary generation
Uses Gemini API with full planning, tool use, conflict detection, and no-fabrication guardrails
"""

import os
import json
import time
import glob
from datetime import datetime
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich import box

import google.generativeai as genai
from dotenv import load_dotenv

from agent.tools import (
    read_pdf, check_drug_interactions, flag_for_review,
    detect_conflicts, reconcile_medications, TOOL_DESCRIPTIONS
)
from agent.prompts import SYSTEM_PROMPT, EXTRACTION_PROMPT, SYNTHESIS_PROMPT
from agent.guardrails import run_all_guardrails

load_dotenv()
console = Console()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MAX_STEPS = 15
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


# ─────────────────────────────────────────────
# GEMINI CLIENT
# ─────────────────────────────────────────────

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name="gemini-1.5-flash",
        generation_config=genai.GenerationConfig(
            temperature=0.1,   # Low temp for clinical accuracy
            max_output_tokens=8192,
        )
    )


def call_gemini(model, prompt: str, retries: int = MAX_RETRIES) -> Optional[str]:
    """Call Gemini with retry logic. Never crashes."""
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            if attempt < retries - 1:
                console.print(f"  [yellow]⟳ Gemini call failed (attempt {attempt+1}): {e}. Retrying...[/yellow]")
                time.sleep(RETRY_DELAY * (attempt + 1))
            else:
                console.print(f"  [red]✗ Gemini call failed after {retries} attempts: {e}[/red]")
                return None
    return None


# ─────────────────────────────────────────────
# TRACE LOGGER
# ─────────────────────────────────────────────

class TraceLogger:
    def __init__(self, patient_id: str):
        self.patient_id = patient_id
        self.steps = []
        self.start_time = datetime.now()

    def log_step(self, step: int, reasoning: str, action: str,
                 tool_name: Optional[str], tool_params: dict,
                 tool_result: Optional[dict], decision: str):
        entry = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "reasoning": reasoning,
            "action": action,
            "tool_name": tool_name,
            "tool_params": tool_params,
            "tool_result_summary": str(tool_result)[:500] if tool_result else None,
            "next_decision": decision
        }
        self.steps.append(entry)

        # Print to console
        console.print(Panel(
            f"[bold cyan]STEP {step}[/bold cyan]\n"
            f"[green]REASONING:[/green] {reasoning}\n"
            f"[yellow]ACTION:[/yellow] {action}\n"
            f"[blue]TOOL:[/blue] {tool_name or 'None'}\n"
            f"[magenta]NEXT:[/magenta] {decision}",
            box=box.ASCII,
            border_style="cyan"
        ))

    def save(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{self.patient_id}_trace.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "patient_id": self.patient_id,
                "start_time": self.start_time.isoformat(),
                "end_time": datetime.now().isoformat(),
                "total_steps": len(self.steps),
                "steps": self.steps
            }, f, indent=2)
        return path


# ─────────────────────────────────────────────
# MAIN AGENT ORCHESTRATOR
# ─────────────────────────────────────────────

class DischargeSummaryAgent:
    def __init__(self, patient_id: str, pdf_paths: list[str], output_dir: str):
        self.patient_id = patient_id
        self.pdf_paths = pdf_paths
        self.output_dir = output_dir
        self.model = get_gemini_client()
        self.trace = TraceLogger(patient_id)
        self.step = 0
        self.flags = []
        self.gathered_info = {}
        self.extracted_texts = {}
        self.completed_actions = []

    def _increment_step(self) -> bool:
        self.step += 1
        if self.step > MAX_STEPS:
            console.print(f"[red]🛑 HARD STEP CAP ({MAX_STEPS}) REACHED — stopping agent loop[/red]")
            return False
        return True

    def _add_flag(self, flag: dict):
        self.flags.append(flag)

    # ── STEP: Read all PDFs ──
    def step_read_pdfs(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]📄 Reading {len(self.pdf_paths)} PDF(s)...[/bold blue]")
        all_text_parts = []

        for pdf_path in self.pdf_paths:
            result = read_pdf(pdf_path)
            if result["status"] == "success":
                self.extracted_texts[pdf_path] = result["full_text"]
                all_text_parts.append(f"=== DOCUMENT: {os.path.basename(pdf_path)} ===\n{result['full_text']}")
                self.completed_actions.append(f"Read PDF: {os.path.basename(pdf_path)} ({result['page_count']} pages)")
                self.trace.log_step(
                    self.step, f"Read PDF {os.path.basename(pdf_path)}",
                    "read_pdf", "read_pdf",
                    {"path": pdf_path},
                    {"pages": result["page_count"], "status": "success"},
                    "Extract clinical data from text"
                )
            else:
                error_flag = flag_for_review(
                    "MISSING_DATA",
                    f"Failed to read PDF: {pdf_path} — {result.get('error', 'Unknown error')}",
                    "HIGH"
                )
                self._add_flag(error_flag)
                self.completed_actions.append(f"FAILED to read: {os.path.basename(pdf_path)}")
                self.trace.log_step(
                    self.step, f"Failed to read PDF",
                    "read_pdf", "read_pdf",
                    {"path": pdf_path},
                    result,
                    "Flag missing document, continue with available data"
                )

        self.gathered_info["raw_text"] = "\n\n".join(all_text_parts)

    # ── STEP: Extract clinical data using Gemini ──
    def step_extract_clinical_data(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]🔬 Extracting clinical data with Gemini...[/bold blue]")

        raw_text = self.gathered_info.get("raw_text", "")
        if not raw_text:
            self._add_flag(flag_for_review("MISSING_DATA", "No document text available for extraction", "CRITICAL"))
            return

        # Chunk if very long (Gemini has limits)
        MAX_CHARS = 900000
        text_to_send = raw_text[:MAX_CHARS]
        if len(raw_text) > MAX_CHARS:
            self._add_flag(flag_for_review(
                "MISSING_DATA",
                f"Document text truncated at {MAX_CHARS} chars — some pages may not be included",
                "MODERATE"
            ))

        prompt = EXTRACTION_PROMPT.format(document_text=text_to_send)
        response = call_gemini(self.model, prompt)

        if response:
            self.gathered_info["extraction_raw"] = response
            self.completed_actions.append("Extracted clinical data from documents")
            self.trace.log_step(
                self.step, "Extract structured clinical data from PDFs",
                "gemini_extraction", None, {},
                {"extraction_length": len(response)},
                "Parse extraction for medications, diagnoses, labs"
            )
        else:
            self._add_flag(flag_for_review("MISSING_DATA", "Gemini extraction failed — summary may be incomplete", "HIGH"))

    # ── STEP: Parse medications from extraction ──
    def step_parse_medications(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]💊 Parsing medications...[/bold blue]")

        extraction = self.gathered_info.get("extraction_raw", "")

        prompt = f"""
From this clinical extraction, identify:
1. All ADMISSION medications (what the patient was on when admitted)
2. All DISCHARGE medications (what was prescribed at discharge)

Clinical extraction:
{extraction[:50000]}

Return ONLY this JSON (no markdown, no explanation):
{{
  "admission_medications": ["med1", "med2"],
  "discharge_medications": ["med1", "med2"],
  "notes": "any relevant notes about medication changes"
}}
"""
        response = call_gemini(self.model, prompt)

        if response:
            try:
                # Clean markdown fences if present
                clean = response.strip()
                if clean.startswith("```"):
                    clean = "\n".join(clean.split("\n")[1:-1])
                med_data = json.loads(clean)
                self.gathered_info["medications"] = med_data
                self.completed_actions.append(
                    f"Parsed medications: {len(med_data.get('admission_medications', []))} admission, "
                    f"{len(med_data.get('discharge_medications', []))} discharge"
                )
            except json.JSONDecodeError:
                self.gathered_info["medications"] = {
                    "admission_medications": [],
                    "discharge_medications": [],
                    "notes": "Could not parse medication list from documents"
                }
                self._add_flag(flag_for_review("MISSING_DATA", "Medication list could not be parsed — manual reconciliation required", "HIGH"))

        self.trace.log_step(
            self.step, "Parse admission and discharge medications",
            "parse_medications", None, {},
            self.gathered_info.get("medications", {}),
            "Run medication reconciliation"
        )

    # ── STEP: Medication reconciliation ──
    def step_medication_reconciliation(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]⚖️  Running medication reconciliation...[/bold blue]")

        meds = self.gathered_info.get("medications", {})
        adm_meds = meds.get("admission_medications", [])
        dis_meds = meds.get("discharge_medications", [])

        recon = reconcile_medications(adm_meds, dis_meds)
        self.gathered_info["med_reconciliation"] = recon

        for flag in recon.get("flags", []):
            self._add_flag(flag)

        self.completed_actions.append(
            f"Reconciliation: {len(recon['added'])} added, {len(recon['stopped'])} stopped, {len(recon['continued'])} continued"
        )
        self.trace.log_step(
            self.step, "Reconcile admission vs discharge medications",
            "reconcile_medications", "reconcile_medications",
            {"admission": adm_meds, "discharge": dis_meds},
            recon,
            "Check drug interactions"
        )

    # ── STEP: Drug interaction check ──
    def step_drug_interactions(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]⚠️  Checking drug interactions...[/bold blue]")

        meds = self.gathered_info.get("medications", {})
        all_meds = (
            meds.get("discharge_medications", []) or
            meds.get("admission_medications", [])
        )

        if not all_meds:
            self._add_flag(flag_for_review("MISSING_DATA", "No medications available for interaction check", "MODERATE"))
            return

        interactions = check_drug_interactions(all_meds)
        self.gathered_info["drug_interactions"] = interactions

        for flag_text in interactions.get("flags", []):
            self._add_flag(flag_for_review("SAFETY_CONCERN", flag_text, "HIGH"))

        self.completed_actions.append(
            f"Drug check: {len(interactions.get('interactions_found', []))} interactions found"
        )
        self.trace.log_step(
            self.step, "Check discharge medications for interactions",
            "check_drug_interactions", "check_drug_interactions",
            {"medications": all_meds},
            interactions,
            "Produce final discharge summary"
        )

    # ── STEP: Produce discharge summary ──
    def step_produce_summary(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]📝 Generating discharge summary draft...[/bold blue]")

        med_recon = self.gathered_info.get("med_reconciliation", {})
        drug_interactions = self.gathered_info.get("drug_interactions", {})
        extraction = self.gathered_info.get("extraction_raw", "No extraction available")

        flags_text = "\n".join([
            f"FLAG {i+1} [{f.get('severity','?')}] [{f.get('issue_type','?')}]: {f.get('detail','')}"
            for i, f in enumerate(self.flags)
        ]) or "No flags raised"

        prompt = SYNTHESIS_PROMPT.format(
            extracted_data=extraction[:40000],
            med_reconciliation=json.dumps(med_recon, indent=2)[:5000],
            drug_interactions=json.dumps(drug_interactions, indent=2)[:3000],
            flags=flags_text
        )

        response = call_gemini(self.model, prompt)

        if response:
            self.gathered_info["summary_draft"] = response
            self.completed_actions.append("Generated discharge summary draft")
            self.trace.log_step(
                self.step, "Synthesize all gathered data into discharge summary draft",
                "produce_summary", None, {},
                {"summary_length": len(response)},
                "Run guardrails and save output"
            )
        else:
            self.gathered_info["summary_draft"] = "[CRITICAL ERROR] Summary generation failed. Manual summary required."
            self._add_flag(flag_for_review("MISSING_DATA", "Summary generation failed — manual summary required", "CRITICAL"))

    # ── STEP: Run guardrails ──
    def step_run_guardrails(self):
        if not self._increment_step():
            return

        console.print(f"\n[bold blue]🛡️  Running safety guardrails...[/bold blue]")

        summary = self.gathered_info.get("summary_draft", "")
        guardrail_result = run_all_guardrails(summary)
        self.gathered_info["guardrail_result"] = guardrail_result

        if not guardrail_result["overall_passed"]:
            for warning in guardrail_result["all_warnings"]:
                console.print(f"  [red]{warning}[/red]")
            self._add_flag(flag_for_review(
                "SAFETY_CONCERN",
                f"Guardrail issues: {'; '.join(guardrail_result['all_warnings'][:3])}",
                "HIGH"
            ))
        else:
            console.print(f"  [green]✅ All guardrails passed[/green]")

        self.trace.log_step(
            self.step, "Run no-fabrication and safety guardrails",
            "guardrails", None, {},
            guardrail_result,
            "Save final output"
        )

    # ── SAVE OUTPUT ──
    def save_output(self):
        os.makedirs(os.path.join(self.output_dir, "summaries"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "traces"), exist_ok=True)

        summary = self.gathered_info.get("summary_draft", "No summary generated")
        guardrail = self.gathered_info.get("guardrail_result", {})

        # Build final output document
        flags_section = "\n".join([
            f"\n{'='*60}\nFLAG {i+1}\nSeverity: {f.get('severity','?')}\n"
            f"Type: {f.get('issue_type','?')}\nDetail: {f.get('detail','')}\n"
            f"Action: {f.get('action_required','CLINICIAN REVIEW REQUIRED')}"
            for i, f in enumerate(self.flags)
        ])

        guardrail_section = "\n".join(guardrail.get("all_warnings", ["No warnings"]))

        final_output = f"""
==================================================================
DISCHARGE SUMMARY DRAFT -- FOR CLINICIAN REVIEW ONLY
*** NOT A FINALIZED CLINICAL DOCUMENT ***
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Patient ID: {self.patient_id}
==================================================================

{summary}

{'='*70}
AGENT FLAGS ({len(self.flags)} total — all require clinician review)
{'='*70}
{flags_section or 'No flags raised'}

{'='*70}
GUARDRAIL REPORT
{'='*70}
{guardrail_section}
Overall: {guardrail.get('summary', 'Not run')}

{'='*70}
AGENT STEP SUMMARY
{'='*70}
Total steps used: {self.step} of {MAX_STEPS} maximum
Actions completed:
{chr(10).join(f'  {i+1}. {a}' for i, a in enumerate(self.completed_actions))}
"""
        # Save summary
        summary_path = os.path.join(self.output_dir, "summaries", f"{self.patient_id}_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(final_output)

        # Save trace
        trace_path = self.trace.save(os.path.join(self.output_dir, "traces"))

        console.print(Panel(
            f"[bold green]✅ COMPLETE[/bold green]\n"
            f"Summary: [cyan]{summary_path}[/cyan]\n"
            f"Trace:   [cyan]{trace_path}[/cyan]\n"
            f"Flags:   [yellow]{len(self.flags)}[/yellow] issues for clinician review\n"
            f"Steps:   [blue]{self.step}[/blue] of {MAX_STEPS} used",
            title="[bold]Agent Output Saved[/bold]",
            border_style="green"
        ))

        return summary_path, trace_path

    # ── MAIN RUN ──
    def run(self):
        console.print(Panel(
            f"[bold]🏥 Discharge Summary Agent[/bold]\n"
            f"Patient: [cyan]{self.patient_id}[/cyan]\n"
            f"PDFs: [blue]{len(self.pdf_paths)}[/blue] document(s)\n"
            f"Max steps: [yellow]{MAX_STEPS}[/yellow]",
            border_style="bold blue"
        ))

        try:
            self.step_read_pdfs()
            self.step_extract_clinical_data()
            self.step_parse_medications()
            self.step_medication_reconciliation()
            self.step_drug_interactions()
            self.step_produce_summary()
            self.step_run_guardrails()
            return self.save_output()

        except Exception as e:
            console.print(f"[red]🚨 Unexpected agent error: {e}[/red]")
            self._add_flag(flag_for_review("SAFETY_CONCERN", f"Agent crashed: {str(e)}", "CRITICAL"))
            # Still try to save whatever we have
            return self.save_output()
