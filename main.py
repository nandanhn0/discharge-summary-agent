"""
main.py — Entry point for the Discharge Summary Agent
Usage:
  python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf
  python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf --part2
  python main.py --demo   (runs on all PDFs in data/patients/)
"""

import argparse
import glob
import os
import json
from rich.console import Console
from rich.panel import Panel

console = Console()


def run_agent(patient_id: str, pdf_paths: list, output_dir: str = "output", run_part2: bool = False):
    """Run the discharge summary agent for a patient."""
    from agent.orchestrator import DischargeSummaryAgent

    console.print(Panel(
        f"[bold cyan]Starting Agent for: {patient_id}[/bold cyan]\n"
        f"PDFs: {', '.join(os.path.basename(p) for p in pdf_paths)}",
        border_style="cyan"
    ))

    agent = DischargeSummaryAgent(
        patient_id=patient_id,
        pdf_paths=pdf_paths,
        output_dir=output_dir
    )

    # ✅ MUST be inside function
    result = agent.run()
    summary_path, trace_path = result

    # Part 2: Run learning loop if requested
    if run_part2:
        console.print("\n[bold magenta]═══ PART 2: Learning from Doctor Edits ═══[/bold magenta]")
        run_part2_learning(summary_path, output_dir)

    return summary_path, trace_path


def run_part2_learning(summary_path: str, output_dir: str):
    """Run Part 2 learning loop on the generated summary."""
    from part2.learner import Part2Runner

    if not os.path.exists(summary_path):
        console.print("[red]Summary file not found for Part 2[/red]")
        return

    with open(summary_path, encoding="utf-8") as f:
        draft_text = f.read()

    runner = Part2Runner(output_dir=output_dir)

    console.print(f"[yellow]Running 3 simulated review iterations...[/yellow]")

    for iteration in range(1, 4):
        console.print(f"\n[cyan]  Iteration {iteration}/3[/cyan]")
        result = runner.run_iteration(draft_text, iteration)
        console.print(
            f"  Reward: [green]{result['reward']:.4f}[/green] | "
            f"Edit distance: [yellow]{result['edit_distance']:.4f}[/yellow] | "
            f"Section accuracy: [blue]{result['section_accuracy']:.4f}[/blue]"
        )

    # Generate report
    report, report_path = runner.generate_report()

    console.print("\n[bold magenta]Part 2 Results:[/bold magenta]")
    improvement = report["part2_summary"]
    if "before" in improvement:
        console.print(f"  Before reward: [red]{improvement['before']['reward']:.4f}[/red]")
        console.print(f"  After reward:  [green]{improvement['after']['reward']:.4f}[/green]")
        delta = improvement['improvement']['reward_delta']
        color = "green" if delta >= 0 else "red"
        console.print(f"  Delta:         [{color}]{delta:+.4f}[/{color}]")

    # Print limitations
    if "limitations" in improvement:
        console.print("\n[yellow]Limitations acknowledged:[/yellow]")
        for lim in improvement["limitations"]:
            console.print(f"  • {lim}")

    console.print(f"\n[cyan]Part 2 report saved: {report_path}[/cyan]")


def main():
    parser = argparse.ArgumentParser(
        description="Discharge Summary Agent — Agentic AI for clinical discharge summaries"
    )
    parser.add_argument("--patient", type=str, help="Patient ID (e.g., patient_2)")
    parser.add_argument("--pdfs", nargs="+", help="Path(s) to PDF file(s)")
    parser.add_argument("--output", type=str, default="output", help="Output directory")
    parser.add_argument("--part2", action="store_true", help="Run Part 2 learning loop")
    parser.add_argument("--demo", action="store_true", help="Demo mode: run on all PDFs in data/patients/")

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.demo:
        # Find all PDFs in data/patients/
        pdf_files = glob.glob("data/patients/*.pdf")
        if not pdf_files:
            console.print("[red]No PDFs found in data/patients/[/red]")
            console.print("Place patient PDF files in data/patients/ and re-run.")
            return

        console.print(f"[green]Demo mode: Found {len(pdf_files)} patient PDF(s)[/green]")
        for pdf_path in pdf_files:
            patient_id = os.path.splitext(os.path.basename(pdf_path))[0]
            run_agent(patient_id, [pdf_path], args.output, run_part2=args.part2)

    elif args.patient and args.pdfs:
        run_agent(args.patient, args.pdfs, args.output, run_part2=args.part2)

    else:
        console.print("[yellow]Usage examples:[/yellow]")
        console.print("  python main.py --demo")
        console.print("  python main.py --demo --part2")
        console.print("  python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf")
        console.print("  python main.py --patient patient_2 --pdfs data/patients/patient_2.pdf --part2")
        console.print("\n[cyan]Make sure GEMINI_API_KEY is set in your .env file[/cyan]")


if __name__ == "__main__":
    main()
