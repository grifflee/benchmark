"""Export AgentBench comparison results to a readable text report."""
import json
import subprocess
from pathlib import Path
from datetime import datetime

# Our three comparison runs (full 26-sample dev set)
RUNS = [
    {
        "log": "logs/2026-02-11T02-18-46+00-00_agent-bench-os_9emoEeUfsi8oNbNCDAcVfv.eval",
        "harness": "inspect-ai basic_agent",
        "description": "Minimal tool-calling loop with bash/python tools",
    },
    {
        "log": "logs/2026-02-11T02-48-14+00-00_agent-bench-os_PHYJgx3X8buDRxRq2TcRV5.eval",
        "harness": "smolagents CodeAgent",
        "description": "Code-generation agent (writes Python to solve tasks)",
    },
    {
        "log": "logs/2026-02-11T03-43-24+00-00_agent-bench-os_*.eval",
        "harness": "smolagents ToolCallingAgent",
        "description": "Structured tool-calling agent (JSON-based tool calls)",
    },
]


def load_log(log_path):
    """Load an eval log via inspect's Python API."""
    from inspect_ai.log import read_eval_log
    # Handle glob patterns
    if "*" in log_path:
        import glob
        matches = sorted(glob.glob(log_path))
        if matches:
            log_path = matches[-1]
        else:
            return None
    path = Path(log_path)
    if not path.exists():
        return None
    return read_eval_log(str(path))


def format_report():
    lines = []
    lines.append("=" * 72)
    lines.append("AGENTBENCH OS — AGENT HARNESS COMPARISON REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Model: qwen2.5:72b-instruct-q8_0 (Ollama, local)")
    lines.append(f"Benchmark: AgentBench OS (dev split, 26 samples)")
    lines.append(f"Paper ref: https://arxiv.org/abs/2308.03688")
    lines.append(f"GPT-4 baseline (from paper): 69.2% on dev")
    lines.append("")
    lines.append("-" * 72)
    lines.append("SUMMARY")
    lines.append("-" * 72)
    lines.append("")
    lines.append(f"{'Harness':<35} {'Accuracy':>10} {'Stderr':>10} {'Correct':>10}")
    lines.append("-" * 67)

    run_data = []
    for run in RUNS:
        log = load_log(run["log"])
        if log is None:
            # Try finding the latest matching log
            import glob
            all_logs = sorted(glob.glob("logs/*agent-bench-os*.eval"))
            if len(all_logs) >= 3:
                # Map by index based on RUNS order
                idx = RUNS.index(run)
                # Get the 3 most recent full runs (26 samples)
                full_runs = []
                for lp in all_logs:
                    l = load_log(lp)
                    if l and l.results and l.results.scores:
                        scored = l.results.scores[0].scored_samples
                        if scored == 26:
                            full_runs.append((lp, l))
                if idx < len(full_runs):
                    _, log = full_runs[idx]

        if log and log.results and log.results.scores:
            score = log.results.scores[0]
            acc = score.metrics["accuracy"].value
            stderr = score.metrics["stderr"].value
            scored = score.scored_samples
            correct = round(acc * scored)
            run_data.append({
                "harness": run["harness"],
                "description": run["description"],
                "accuracy": acc,
                "stderr": stderr,
                "scored": scored,
                "correct": correct,
                "log": log,
            })
            lines.append(
                f"{run['harness']:<35} {acc:>9.1%} {stderr:>9.1%} {correct:>5}/{scored}"
            )
        else:
            lines.append(f"{run['harness']:<35} {'N/A':>10} {'N/A':>10} {'N/A':>10}")

    lines.append("")
    lines.append("-" * 72)
    lines.append("PER-SAMPLE RESULTS")
    lines.append("-" * 72)

    for rd in run_data:
        lines.append("")
        lines.append(f"### {rd['harness']} ({rd['accuracy']:.1%})")
        lines.append(f"    {rd['description']}")
        lines.append("")
        lines.append(f"    {'#':<4} {'Result':<10} {'Task (first 70 chars)'}")
        lines.append(f"    {'-'*4} {'-'*10} {'-'*55}")

        log = rd["log"]
        if log.samples:
            for i, sample in enumerate(log.samples):
                # Get score
                if sample.scores:
                    score_val = list(sample.scores.values())[0].value
                    result = "PASS" if score_val == "C" or score_val == 1 else "FAIL"
                else:
                    result = "N/A"

                # Get task input
                if isinstance(sample.input, str):
                    task_text = sample.input[:70]
                elif isinstance(sample.input, list):
                    task_text = ""
                    for msg in sample.input:
                        if hasattr(msg, "content") and isinstance(msg.content, str):
                            task_text = msg.content[:70]
                            break
                else:
                    task_text = str(sample.input)[:70]

                lines.append(f"    {i+1:<4} {result:<10} {task_text}")

    lines.append("")
    lines.append("-" * 72)
    lines.append("METHODOLOGY")
    lines.append("-" * 72)
    lines.append("")
    lines.append("Each agent harness was given the same 26 tasks from AgentBench OS")
    lines.append("(dev split). Every task runs inside an isolated Docker container")
    lines.append("with a specific environment (files, users, processes). The agent")
    lines.append("uses bash and/or python tools to investigate and solve the task,")
    lines.append("then submits an answer. The scorer checks exact match.")
    lines.append("")
    lines.append("Agent harnesses tested:")
    lines.append("  1. inspect-ai basic_agent: Simple tool-calling loop. Model")
    lines.append("     receives tools (bash, python) and iterates until it submits.")
    lines.append("  2. smolagents CodeAgent: Generates Python code each step,")
    lines.append("     executed in-process. Tools called via code, not JSON.")
    lines.append("  3. smolagents ToolCallingAgent: Uses structured JSON tool")
    lines.append("     calls. Tools executed in parallel via ThreadPoolExecutor.")
    lines.append("")
    lines.append("All code execution occurred inside Docker sandboxes (no host access).")
    lines.append("")
    lines.append("=" * 72)

    return "\n".join(lines)


if __name__ == "__main__":
    report = format_report()
    print(report)

    out_path = Path("agentbench_comparison_report.txt")
    out_path.write_text(report)
    print(f"\nSaved to: {out_path}")
