# Agent Benchmark Testing Plan

## Overview
This plan covers running **local LLM agents** against standard benchmarks, collecting scores, and comparing performance. The stack is:

| Component | Role |
|---|---|
| **Ollama** | Local LLM inference server (models already installed) |
| **inspect-ai** | Benchmark evaluation framework (UK AISI) |
| **smolagents** | HuggingFace agent framework for code-generating agents |
| **Docker** | Sandboxed execution environment for untrusted agent code |

---

## Your Available Ollama Models

| Model | Size | Best For |
|---|---|---|
| `qwen2.5:72b-instruct-q8_0` | 77 GB | ⭐ Recommended — strong reasoning, instruction following |
| `hermes3:70b` | 39 GB | Good general agent, tool use |
| `dolphin-llama3:70b` | 39 GB | Uncensored, creative tasks |
| `llama3:70b` | 39 GB | General purpose baseline |
| `llama4:17b-scout-16e-instruct-q8_0` | 116 GB | Mixture-of-experts, broad knowledge |
| `llama3.2-vision:90b` | 54 GB | Multimodal tasks |
| `gpt-oss:120b` | 65 GB | Large general model |
| `glm-4.7-flash:bf16` | 59 GB | Fast inference |
| `llama4:17b-scout-16e-instruct-q4_K_M` | 67 GB | Smaller quantization of scout |
| `qwen3-vl:8b` | 6.1 GB | Small/fast, vision capable |

> **Recommendation**: Start with `qwen2.5:72b-instruct-q8_0` for the best balance of quality and compatibility with both frameworks.

---

## Architecture

```
┌──────────────────────────────────────────────────┐
│                  Your Mac Studio                  │
│                                                   │
│  ┌───────────┐    ┌──────────────────────────┐   │
│  │  Ollama    │    │   Python Environment     │   │
│  │  Server    │◄───┤                          │   │
│  │ :11434     │    │  ┌─────────────────────┐ │   │
│  └───────────┘    │  │   inspect-ai         │ │   │
│                    │  │  (eval framework)    │ │   │
│  ┌───────────┐    │  └─────────────────────┘ │   │
│  │  Docker    │◄───┤                          │   │
│  │  Sandbox   │    │  ┌─────────────────────┐ │   │
│  │ Containers │    │  │   smolagents         │ │   │
│  └───────────┘    │  │  (agent framework)   │ │   │
│                    │  └─────────────────────┘ │   │
│                    └──────────────────────────┘   │
└──────────────────────────────────────────────────┘
```

---

## Phase 1: Environment Setup

### 1.1 Python Virtual Environment
```bash
cd ~/Desktop/benchmark
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 1.2 Install Frameworks
```bash
# inspect-ai and its eval suite
pip install inspect-ai openai

# Install the community evals (benchmarks like GSM8K, MMLU, etc.)
pip install inspect-evals[gsm8k,mmlu,gpqa,humaneval,arc]

# smolagents from HuggingFace
pip install smolagents[litellm]

# Utilities
pip install pandas tabulate
```

### 1.3 Configure Ollama for inspect-ai
Ollama must be running and accessible. inspect-ai talks to Ollama via an OpenAI-compatible API.

```bash
# Ensure Ollama is serving
ollama serve  # (usually already running as a service)

# Set environment variables
export OLLAMA_HOST=http://localhost:11434
export INSPECT_EVAL_MODEL=ollama/qwen2.5:72b-instruct-q8_0
```

### 1.4 Docker Sandbox Setup
Create a `compose.yaml` for inspect-ai's Docker sandbox:

```yaml
# ~/Desktop/benchmark/compose.yaml
services:
  default:
    image: python:3.12-bookworm
    command: tail -f /dev/null
    network_mode: none          # isolate from network
    mem_limit: 4g
    cpus: 2.0
```

Verify Docker is working:
```bash
docker compose up -d
docker compose ps
docker compose down
```

---

## Phase 2: Running Benchmarks with inspect-ai

### 2.1 Available Benchmarks

inspect-ai has 100+ pre-built benchmarks. Key ones to start with:

| Benchmark | Category | What It Measures |
|---|---|---|
| **GSM8K** | Math | Grade-school math word problems |
| **MMLU** | Knowledge | Massive multitask language understanding |
| **GPQA** | Science | Graduate-level Q&A (Diamond subset) |
| **HumanEval** | Coding | Python code generation |
| **ARC** | Reasoning | AI2 Reasoning Challenge |
| **GAIA** | Agentic | General AI assistant tasks |
| **SWE-Bench** | Agentic | Real GitHub issue resolution |

### 2.2 Running a Benchmark

```bash
# Activate venv
source ~/Desktop/benchmark/.venv/bin/activate

# Run GSM8K (math reasoning)
inspect eval inspect_evals/gsm8k --model ollama/qwen2.5:72b-instruct-q8_0

# Run MMLU (14K+ questions — use --limit to avoid multi-day runs)
inspect eval inspect_evals/mmlu --model ollama/qwen2.5:72b-instruct-q8_0 --limit 200

# Run HumanEval (code generation) with Docker sandbox
inspect eval inspect_evals/humaneval \
  --model ollama/qwen2.5:72b-instruct-q8_0 \
  --sandbox docker

# Compare multiple models on the same benchmark
for model in "qwen2.5:72b-instruct-q8_0" "hermes3:70b"; do
  echo "Running GSM8K with $model..."
  inspect eval inspect_evals/gsm8k \
    --model "ollama/$model" \
    --limit 100
done
```

### 2.3 Viewing Results
```bash
# Launch the inspect-ai results viewer (web UI)
inspect view

# Or view logs directly
inspect log list
inspect log read <log-file>
```

Results are stored in `./logs/` by default and include:
- Accuracy/score per benchmark
- Per-sample results
- Token usage and timing
- Model configuration used

---

## Phase 3: Running Agents with smolagents

### 3.1 Basic Agent Setup

Create `~/Desktop/benchmark/run_smolagent.py`:

```python
from smolagents import CodeAgent, LiteLLMModel, DuckDuckGoSearchTool

# Connect to your local Ollama model
model = LiteLLMModel(
    model_id="ollama_chat/qwen2.5:72b-instruct-q8_0",
    api_base="http://localhost:11434",
)

# Create an agent with tools
agent = CodeAgent(
    tools=[DuckDuckGoSearchTool()],
    model=model,
    max_steps=10,
)

# Run the agent on a task
result = agent.run("What is the capital of France and what is its population?")
print(result)
```

### 3.2 Agent Benchmarking Script

Create `~/Desktop/benchmark/benchmark_smolagent.py`:

```python
"""Benchmark smolagents CodeAgent against a set of tasks."""
import json
import time
import signal
from smolagents import CodeAgent, LiteLLMModel

TIMEOUT_SECONDS = 120  # max time per task before giving up

# Define benchmark tasks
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

    def _timeout_handler(signum, frame):
        raise TimeoutError("Task exceeded time limit")

    results = []
    for task in TASKS:
        start = time.time()
        try:
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(TIMEOUT_SECONDS)
            output = str(agent.run(task["task"]))
            signal.alarm(0)  # cancel alarm on success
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
            signal.alarm(0)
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
    models = [
        "qwen2.5:72b-instruct-q8_0",
        "hermes3:70b",
        # Add more models here
    ]

    all_results = []
    for m in models:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {m}")
        print(f"{'='*60}")
        result = run_benchmark(m)
        all_results.append(result)
        print(f"Score: {result['score']:.1%}")

    # Save results
    with open("smolagent_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Print comparison table
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<40} {'Score':>10}")
    print("-" * 52)
    for r in all_results:
        print(f"{r['model']:<40} {r['score']:>9.1%}")
```

---

## Phase 4: Docker-Sandboxed Agent Execution

### 4.1 Custom inspect-ai Task with Docker Sandbox

Create `~/Desktop/benchmark/agent_eval.py`:

```python
"""Custom inspect-ai evaluation that runs agent tasks inside Docker."""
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

## Phase 5: Collecting and Comparing Scores

### 5.1 Score Collection Script

Create `~/Desktop/benchmark/collect_scores.py`:

```python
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
```

### 5.2 Full Run Workflow

```bash
# 1. Activate environment
source ~/Desktop/benchmark/.venv/bin/activate

# 2. Ensure Ollama is running
ollama serve &

# 3. Run inspect-ai benchmarks (both models for comparison)
for model in "qwen2.5:72b-instruct-q8_0" "hermes3:70b"; do
  inspect eval inspect_evals/gsm8k --model "ollama/$model" --limit 100
  inspect eval inspect_evals/mmlu --model "ollama/$model" --limit 200
done
# HumanEval with Docker sandbox (primary model only — slow)
inspect eval inspect_evals/humaneval --model ollama/qwen2.5:72b-instruct-q8_0 --sandbox docker

# 4. Run smolagent benchmarks
python benchmark_smolagent.py

# 5. Collect all results
python collect_scores.py

# 6. View detailed results in browser
inspect view
```

---

## Important Notes

> **⏱ Runtime Warning**: Running full benchmarks (especially MMLU with 14K+ questions) on local models can take **hours to days**. Start with `--limit 50` to get quick indicative scores.

> **💾 Memory**: Your largest models (116 GB llama4 scout) may need all your system RAM. Only run one large model at a time.

> **🔒 Docker Sandbox**: Always use Docker sandbox for code-execution benchmarks (HumanEval, SWE-Bench, GAIA). The model-generated code runs in an isolated container so it can't damage your system.

> **📊 Results**: All inspect-ai results are stored in `./logs/` and can be viewed with `inspect view` (launches a local web dashboard).
