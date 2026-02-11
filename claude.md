# Claude: Agent Benchmark Setup & Execution Guide

> **Purpose**: This document gives you everything you need to set up and run local LLM agent benchmarks on this Mac Studio. Follow these steps in order.

---

## System Context

- **OS**: macOS (Mac Studio)
- **Working Directory**: `~/Desktop/benchmark/`
- **Docker**: v29.2.0 (running)
- **Python**: 3.9.6 (system) — create a venv
- **Ollama**: Running locally with these models available:
  - `qwen2.5:72b-instruct-q8_0` (77 GB) — **primary model**
  - `hermes3:70b` (39 GB)
  - `dolphin-llama3:70b` (39 GB)
  - `llama3:70b` (39 GB)
  - `llama4:17b-scout-16e-instruct-q8_0` (116 GB)
  - `llama3.2-vision:90b` (54 GB)
  - Others: `gpt-oss:120b`, `glm-4.7-flash:bf16`, `qwen3-vl:8b`

---

## Step 1: Set Up Python Environment

```bash
cd ~/Desktop/benchmark

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install the frameworks
pip install inspect-ai openai
pip install "inspect-evals[gsm8k,mmlu,gpqa,humaneval,arc]"
pip install "smolagents[litellm]"
pip install pandas tabulate
```

**Verify installation:**
```bash
inspect --version
python -c "import smolagents; print(smolagents.__version__)"
```

---

## Step 2: Configure Environment Variables

```bash
# Add to .venv activation or export before running
export OLLAMA_HOST=http://localhost:11434
export INSPECT_EVAL_MODEL=ollama/qwen2.5:72b-instruct-q8_0
```

Verify Ollama is reachable:
```bash
curl http://localhost:11434/api/tags | python3 -m json.tool | head -20
```

---

## Step 3: Create Docker Sandbox Config

Create `~/Desktop/benchmark/compose.yaml`:

```yaml
services:
  default:
    image: python:3.12-bookworm
    command: tail -f /dev/null
    network_mode: none
    mem_limit: 4g
    cpus: 2.0
```

Test it:
```bash
cd ~/Desktop/benchmark
docker compose up -d
docker compose ps    # should show 1 container running
docker compose down
```

---

## Step 4: Run inspect-ai Benchmarks

### Quick Test (small sample)
```bash
source ~/Desktop/benchmark/.venv/bin/activate

# Run GSM8K with only 20 samples to verify everything works
inspect eval inspect_evals/gsm8k \
  --model ollama/qwen2.5:72b-instruct-q8_0 \
  --limit 20
```

If this succeeds, you'll see a score output. Then proceed to full runs.

### Standard Benchmarks
```bash
# Math reasoning
inspect eval inspect_evals/gsm8k --model ollama/qwen2.5:72b-instruct-q8_0

# Knowledge (use --limit for speed)
inspect eval inspect_evals/mmlu --model ollama/qwen2.5:72b-instruct-q8_0 --limit 200

# Science reasoning
inspect eval inspect_evals/gpqa --model ollama/qwen2.5:72b-instruct-q8_0

# Code generation (uses Docker sandbox)
inspect eval inspect_evals/humaneval \
  --model ollama/qwen2.5:72b-instruct-q8_0 \
  --sandbox docker

# General reasoning
inspect eval inspect_evals/arc --model ollama/qwen2.5:72b-instruct-q8_0
```

### Compare Multiple Models
```bash
# Run same benchmark with different models
for model in "qwen2.5:72b-instruct-q8_0" "hermes3:70b" "llama3:70b"; do
  echo "Running GSM8K with $model..."
  inspect eval inspect_evals/gsm8k \
    --model "ollama/$model" \
    --limit 100
done
```

### View Results
```bash
# List all evaluation logs
inspect log list

# Launch web dashboard to view results visually
inspect view
```

---

## Step 5: Run smolagents Benchmarks

### Create the benchmark script

Write `~/Desktop/benchmark/benchmark_smolagent.py` with this content:

```python
"""Benchmark smolagents CodeAgent against a set of tasks."""
import json
import time
from smolagents import CodeAgent, LiteLLMModel

TASKS = [
    {
        "id": "math_1",
        "task": "Calculate 247 * 38 + 1592 / 4. Return only the number.",
        "expected": "9784.0",
        "category": "math"
    },
    {
        "id": "reasoning_1",
        "task": "If Alice is taller than Bob, and Bob is taller than Charlie, who is the shortest? Return only the name.",
        "expected": "Charlie",
        "category": "reasoning"
    },
    {
        "id": "code_1",
        "task": "Write a Python function that returns the nth Fibonacci number. Test it with n=10 and return the result.",
        "expected": "55",
        "category": "coding"
    },
]

def run_benchmark(model_id: str) -> dict:
    model = LiteLLMModel(
        model_id=f"ollama_chat/{model_id}",
        api_base="http://localhost:11434",
    )
    agent = CodeAgent(tools=[], model=model, max_steps=5)

    results = []
    for task in TASKS:
        start = time.time()
        try:
            output = str(agent.run(task["task"]))
            elapsed = time.time() - start
            correct = task["expected"].lower() in output.lower()
            results.append({
                "id": task["id"],
                "category": task["category"],
                "correct": correct,
                "time_seconds": round(elapsed, 2),
                "output": output[:200],
            })
        except Exception as e:
            results.append({
                "id": task["id"],
                "category": task["category"],
                "correct": False,
                "time_seconds": time.time() - start,
                "error": str(e)[:200],
            })

    score = sum(1 for r in results if r["correct"]) / len(results)
    return {"model": model_id, "score": score, "results": results}


if __name__ == "__main__":
    models_to_test = [
        "qwen2.5:72b-instruct-q8_0",
        "hermes3:70b",
    ]

    all_results = []
    for m in models_to_test:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {m}")
        print(f"{'='*60}")
        result = run_benchmark(m)
        all_results.append(result)
        print(f"Score: {result['score']:.1%}")

    with open("smolagent_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<40} {'Score':>10}")
    print("-" * 52)
    for r in all_results:
        print(f"{r['model']:<40} {r['score']:>9.1%}")
```

### Run it
```bash
source ~/Desktop/benchmark/.venv/bin/activate
python benchmark_smolagent.py
```

---

## Step 6: Collect All Scores

Write `~/Desktop/benchmark/collect_scores.py`:

```python
"""Collect and display all benchmark scores."""
import json
import subprocess
from pathlib import Path

def get_inspect_results():
    result = subprocess.run(
        ["inspect", "log", "list", "--json"],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        return json.loads(result.stdout)
    return []

def get_smolagent_results():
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
```

### Run it
```bash
python collect_scores.py
```

---

## Step 7: Custom Agent Eval with Docker

For agentic tasks that need code execution in a sandbox, create `~/Desktop/benchmark/agent_eval.py`:

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import match
from inspect_ai.solver import generate

AGENT_SAMPLES = [
    Sample(
        input="Write a Python script that computes the first 20 prime numbers and prints them as a comma-separated list.",
        target="2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71",
    ),
    Sample(
        input="What is 15 factorial?",
        target="1307674368000",
    ),
]

@task
def agent_coding_eval():
    return Task(
        dataset=AGENT_SAMPLES,
        solver=generate(),
        scorer=match(),
        sandbox="docker",
    )
```

Run it:
```bash
inspect eval agent_eval.py --model ollama/qwen2.5:72b-instruct-q8_0
```

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `Connection refused` on Ollama | Run `ollama serve` or check if it's running with `curl http://localhost:11434` |
| Out of memory | Use a smaller model (`qwen3-vl:8b`) or add `--limit 20` to reduce sample count |
| Docker sandbox fails | Run `docker compose up -d` in `~/Desktop/benchmark/` first, then retry |
| inspect-ai can't find model | Use format `ollama/model-name` (e.g., `ollama/qwen2.5:72b-instruct-q8_0`) |
| Benchmark takes too long | Add `--limit 50` flag to test with fewer samples |
| smolagents import error | Make sure venv is activated: `source .venv/bin/activate` |

---

## Quick Start (TL;DR)

```bash
cd ~/Desktop/benchmark
source .venv/bin/activate

# Fast smoke test — 20 GSM8K math problems
inspect eval inspect_evals/gsm8k \
  --model ollama/qwen2.5:72b-instruct-q8_0 \
  --limit 20

# View the score
inspect view
```
