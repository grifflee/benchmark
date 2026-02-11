"""Collect and display all benchmark scores."""
import json
import subprocess
from pathlib import Path

def get_inspect_results():
    """Parse inspect-ai log files for scores."""
    result = subprocess.run(
        ["inspect", "log", "list", "--json"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    return []

def get_smolagent_results():
    """Load smolagent benchmark results."""
    path = Path("smolagent_results.json")
    if path.exists():
        return json.loads(path.read_text())
    return []

def print_report():
    print("=" * 70)
    print("BENCHMARK RESULTS REPORT")
    print("=" * 70)

    print("\n## inspect-ai Benchmarks")
    for log in get_inspect_results():
        print(f"  {log.get('task', 'unknown'):<25} "
              f"{log.get('model', ''):<30} "
              f"Score: {log.get('score', 'N/A')}")

    print("\n## smolagents Benchmarks")
    for result in get_smolagent_results():
        print(f"  {result['model']:<40} Score: {result['score']:.1%}")

if __name__ == "__main__":
    print_report()
