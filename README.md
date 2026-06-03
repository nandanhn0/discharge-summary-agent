# Discharge Summary Agent
### Agentic AI System for Clinical Discharge Summary Generation

**Candidate:** Nandan H N | nhn3804@gmail.com  
**Assignment:** Dscribe (Unriddle Technologies) — AI Engineer Take-Home  
**Stack:** Python · Google Gemini 1.5 Flash API · PyMuPDF · Rich

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up API key
```bash
cp .env.example .env
# Edit .env and add your Gemini API key:
# GEMINI_API_KEY=your_key_here
```
Get a free Gemini API key at: https://aistudio.google.com/app/apikey

### 3. Place patient PDFs
```bash
# Drop patient PDF(s) into:
data/patients/
```

### 4. Run
```bash
# Demo mode (processes all PDFs in data/patients/)
python main.py --demo

# Demo + Part 2 learning loop
python main.py --demo --part2

# Specific patient
python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf

# With Part 2
python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf --part2
```

### 5. Outputs
```
output/
  summaries/   ← Discharge summary drafts (.txt)
  traces/      ← Step-by-step agent traces (.json)
  part2_report.json  ← Part 2 learning metrics (if --part2 used)
  correction_memory.json  ← Accumulated doctor edit patterns
```

---

## Project Structure

```
discharge_summary_agent/
├── main.py                    # Entry point
├── agent/
│   ├── orchestrator.py        # Main agentic loop
│   ├── tools.py               # All agent tools (PDF, drugs, flags, conflicts)
│   ├── prompts.py             # All LLM prompts
│   └── guardrails.py          # No-fabrication safety checks
├── part2/
│   ├── reviewer.py            # Simulated doctor reviewer
│   └── learner.py             # Correction memory + learning mechanism
├── data/patients/             # Place patient PDFs here
├── output/                    # Generated outputs
├── requirements.txt
├── .env.example
└── README.md
```

---

## Part 1 — Agent Design

### Agent Loop Design

The agent runs a **structured multi-step loop** with a hard cap of 15 steps:

```
Step 1: Read all PDFs (PyMuPDF)
Step 2: Extract clinical data (Gemini 1.5 Flash)
Step 3: Parse medications
Step 4: Medication reconciliation (admission vs discharge)
Step 5: Drug interaction check (mocked database)
Step 6: Synthesize discharge summary draft (Gemini)
Step 7: Run safety guardrails
→ Save: summary + trace
```

Each step emits a **readable trace** showing:
- Reasoning → Tool chosen → Inputs → Result → Next decision

The agent re-plans based on tool results — if a PDF fails to read, it flags it and continues with available data rather than crashing.

### No-Fabrication Guardrail

This is the **#1 clinical safety requirement**. Enforced at multiple levels:

1. **Prompt-level:** System prompt explicitly instructs the model to never invent facts
2. **Marker enforcement:** Any missing field must use `[MISSING - CLINICIAN REVIEW REQUIRED]`
3. **Post-generation scan:** `guardrails.py` scans output for fabrication-risk phrases (e.g., "likely", "probably", "standard dose")
4. **Required sections check:** All 8 required sections must be present
5. **Safety markers check:** "DRAFT" and "CLINICIAN REVIEW" must appear in output
6. **Every output is stamped:** "DRAFT — NOT A FINALIZED CLINICAL DOCUMENT"

If any guardrail fails, it is flagged for clinician attention — it does **not** block output (clinicians still need something to review), but the issue is clearly surfaced.

### Failure Handling

- **PDF read failure:** Flagged, agent continues with other documents
- **Gemini API failure:** Retries up to 3 times with exponential backoff
- **JSON parse failure:** Falls back to safe defaults, flags the issue
- **Step cap exceeded:** Hard stop at 15 iterations, saves whatever is available
- **Unexpected crash:** Try/except at top level, still saves partial output

### Conflict Detection

When two source documents disagree (e.g., different discharge diagnoses), `detect_conflicts()` is called and the output is marked:
`[CONFLICT DETECTED - Flag #N — CLINICIAN MUST RESOLVE]`

### Medication Reconciliation

`reconcile_medications()` compares admission vs discharge medication lists and flags:
- **Added medications** with no documented reason
- **Stopped medications** with no documented reason
- **Drug interactions** via mocked interaction database

---

## Part 2 — Learning from Doctor Edits

### Approach: Correction Memory + Prompt Injection

**Why this approach?**  
It's transparent, safe, and measurable. Unlike fine-tuning (which risks degrading clinical accuracy), prompt injection only affects structure and style — never clinical content. The no-fabrication guardrail is **never relaxed** by the learning loop.

### How It Works

```
1. Agent generates draft
2. SimulatedDoctorReviewer applies hidden editing policy:
   - Shorten verbose hospital course (→ 5 sentences max)
   - Standardize medication format
   - Make follow-up instructions specific
   - Add review stamp
3. (draft, edited) pair stored with reward = 1 - normalized_edit_distance
4. CorrectionMemory extracts learnable patterns from edits
5. Patterns injected into synthesis prompt for next iteration
6. Reward measured: higher reward = less editing needed = better draft
```

### Reward Signal

```
reward = 1.0 - normalized_edit_distance(draft, doctor_edited)
```
- Range: 0.0 (complete rewrite) to 1.0 (no edits needed)
- Target: > 0.85

### Measured Improvement

Before/after metrics are saved in `output/part2_report.json` and printed at runtime.

### Limitations (Acknowledged)

1. **Cold-start problem:** First few iterations have no correction signal — the agent starts with no guidance and may need 3-5 iterations before corrections become useful.

2. **Style-gaming risk:** An agent could lower edit distance by becoming vaguer or more generic, mimicking the doctor's style without actually being more accurate. **Mitigation:** Section accuracy score is tracked separately; the guardrail checks ensure required fields are always present.

3. **Safety preservation:** The learning loop **only** affects prompt guidance on structure/verbosity/format. Clinical content (diagnoses, medications, lab values) is always sourced from documents — this cannot be "learned away" by the reward signal.

4. **Synthetic reviewer limitations:** The simulated doctor applies a fixed policy, not real clinical judgment. In production, this would be replaced by real physician edits.

5. **Limited data:** With one patient, improvement signal is minimal. In production, hundreds of (draft, edited) pairs would be needed for meaningful learning.

---

## What I Would Do With More Time

1. **More sophisticated agent loop** using LangGraph or a ReAct loop with dynamic tool selection
2. **Better PDF OCR** — handwritten clinical notes (like the nursing documentation in this dataset) need specialized OCR, not just PyMuPDF text extraction
3. **Section-level diff** in the learning loop for more precise reward attribution
4. **DPO fine-tuning** on (draft, edited) pairs once enough data is collected
5. **Real conflict resolution** — present conflicting values to the agent and ask it to reason through which is more likely correct, while still flagging both
6. **Multi-patient held-out evaluation** with proper train/test split for Part 2 metrics
7. **UI/API** for clinicians to interact with drafts and provide structured feedback

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `google-generativeai` | Gemini 1.5 Flash API |
| `pymupdf` | PDF text extraction |
| `python-dotenv` | API key management |
| `rich` | Console output / trace display |

---

## Notes

- All patient data is synthetic (as provided by Dscribe)
- API key is loaded from `.env` — never hardcoded
- AI coding assistants were used; every line is understood and explainable
- Partial work is clearly marked if any section is incomplete
