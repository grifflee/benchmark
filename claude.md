# Claude: Agent Benchmark Setup & Execution Guide

> **Purpose**: This document gives you everything you need to set up and run local LLM **agent** benchmarks on this Mac Studio. The goal is to compare agent architectures (not just models) on agentic tasks.

---

## System Context

- **OS**: macOS (Mac Studio)
- **Working Directory**: `~/Desktop/benchmark/`
- **Docker**: v29.2.0 (running)
- **Python**: 3.12.12 via Homebrew (`/opt/homebrew/bin/python3.12`)
  - System Python is 3.9.6 — **do not use it**, inspect-ai requires 3.10+
- **Venv**: `~/Desktop/benchmark/.venv` (created with Python 3.12)
- **Ollama**: Running locally with these models available:
  - `qwen2.5:72b-instruct-q8_0` (77 GB) — **primary model**
  - `hermes3:70b` (39 GB)
  - `dolphin-llama3:70b` (39 GB)
  - `llama3:70b` (39 GB)
  - `llama4:17b-scout-16e-instruct-q8_0` (116 GB)
  - `llama3.2-vision:90b` (54 GB)
  - Others: `gpt-oss:120b`, `glm-4.7-flash:bf16`, `qwen3-vl:8b`

## Important Rules

- **ALL code execution MUST happen inside Docker sandboxes.** No exceptions.
- **Do not run `rm -rf` or other destructive commands without explicit user confirmation.**
- **Focus on agent benchmarks, not model benchmarks.** The point is to compare agent architectures (CodeAgent vs ToolCallingAgent vs basic_agent), not just raw model performance. Running a model against GSM8K or MMLU tests the model, not the agent.

---

## Installed Frameworks & Versions

| Package | Version | Purpose |
|---|---|---|
| inspect-ai | 0.3.176 | Benchmark evaluation framework (UK AISI) |
| inspect-evals | 0.3.106 | 100+ pre-built benchmarks including AgentBench |
| smolagents | 1.24.0 | HuggingFace agent framework (CodeAgent, ToolCallingAgent) |
| openai | 2.20.0 | API client (used by inspect-ai for Ollama) |
| pandas | 3.0.0 | Data analysis |
| tabulate | 0.9.0 | Table formatting |

---

## Key Scripts (already created)

| Script | Purpose |
|---|---|
| `agentbench_comparison.py` | **Main comparison script** — runs AgentBench OS with 3 agent harnesses |
| `export_results.py` | Exports results to a shareable `agentbench_comparison_report.txt` |
| `benchmark_smolagent.py` | Standalone smolagents benchmark with custom tasks |
| `agent_eval.py` | Custom inspect-ai eval with Docker sandbox |
| `collect_scores.py` | Collects scores from all inspect-ai and smolagent runs |
| `compose.yaml` | Docker sandbox config for inspect-ai |

---

## Quick Start

```bash
cd ~/Desktop/benchmark
source .venv/bin/activate
export OLLAMA_HOST=http://localhost:11434

# Run the 3-harness agent comparison (AgentBench OS, 26 dev samples)
python agentbench_comparison.py

# Export results to shareable text file
python export_results.py

# View results in web dashboard
inspect view
```

---

## Step 1: Set Up Python Environment (already done)

```bash
cd ~/Desktop/benchmark

# Must use Python 3.12, NOT system Python 3.9
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

pip install inspect-ai openai
pip install "inspect-evals[gsm8k,mmlu,gpqa,humaneval,arc,agent_bench]"
pip install "smolagents[litellm]"
pip install pandas tabulate
```

**Verify:**
```bash
inspect --version        # 0.3.176
python -c "import smolagents; print(smolagents.__version__)"  # 1.24.0
```

---

## Step 2: Run Agent Harness Comparison

This is the core experiment: same model, same benchmark, three different agent architectures.

```bash
source ~/Desktop/benchmark/.venv/bin/activate
export OLLAMA_HOST=http://localhost:11434

python agentbench_comparison.py
```

This runs AgentBench OS (dev split, 26 Linux sysadmin tasks in Docker) with:
1. **inspect-ai basic_agent** — minimal tool-calling loop
2. **smolagents CodeAgent** — code-generation agent
3. **smolagents ToolCallingAgent** — structured JSON tool-calling agent

### Baseline Results (2026-02-10, qwen2.5:72b)

| Harness | Accuracy | Time |
|---|---|---|
| inspect-ai basic_agent | 61.5% (16/26) | 28 min |
| smolagents CodeAgent | 38.5% (10/26) | ~55 min |
| smolagents ToolCallingAgent | 26.9% (7/26) | ~50 min |

GPT-4 reference (from paper): 69.2% on dev.

---

## Step 3: Export & View Results

```bash
# Generate shareable text report
python export_results.py
# Output: agentbench_comparison_report.txt

# View all runs in web dashboard
inspect view
# Opens http://localhost:7575 with per-sample drill-down

# List all evaluation logs
inspect log list

# Dump a specific log as JSON
inspect log dump logs/<log-file>.eval
```

Results are stored in `~/Desktop/benchmark/logs/` as `.eval` files.

---

## Performance Notes

- **Inference speed**: qwen2.5:72b averages ~20-30s per inference call on this Mac Studio
- **AgentBench per-sample time**: ~70s with cached Docker images (first run builds images, ~5 min per sample)
- **Memory**: Ollama mmap's the model — macOS reports it as "cached" memory, not "active". The full 77GB model IS loaded even if Activity Monitor shows 30GB active + 90GB cached.
- **GPU contention**: Only run one benchmark at a time. Running multiple hits against Ollama simultaneously will massively slow everything down.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `No matching distribution found for inspect-ai` | You're using Python 3.9. Use `/opt/homebrew/bin/python3.12` to create the venv |
| `Connection refused` on Ollama | Run `ollama serve` or check with `curl http://localhost:11434` |
| Out of memory | Use a smaller model (`qwen3-vl:8b`) or add `--limit` to reduce sample count |
| Docker sandbox fails | Ensure Docker is running. inspect-ai manages containers automatically for AgentBench |
| `No sandbox environment has been provided` | The `sandbox()` function must be called within inspect-ai's async context. Eagerly resolve it before passing to threads (see `agentbench_comparison.py`) |
| smolagents ToolCallingAgent tool errors | sandbox must be eagerly resolved — do `sandbox_env = sandbox()` in the solver, pass the instance to tools |
| Benchmark takes too long | Add `--limit 10` for a quick test. AgentBench dev=26 samples, test=125 |
| smolagents import error | Make sure venv is activated: `source .venv/bin/activate` |
