# Agent Benchmark Testing Plan

## Overview
This plan covers benchmarking **local LLM agent architectures** — not just models — against standard agentic tasks, collecting scores, and comparing how different agent harnesses perform with the same underlying model.

| Component | Role |
|---|---|
| **Ollama** | Local LLM inference server (models already installed) |
| **inspect-ai** | Benchmark evaluation framework (UK AISI) |
| **smolagents** | HuggingFace agent framework (CodeAgent, ToolCallingAgent) |
| **Docker** | Sandboxed execution for ALL agent code (mandatory) |

---

## Key Insight

> **Agent architecture matters more than you'd think.** On AgentBench OS with qwen2.5:72b, the same model scored 27%–62% depending solely on which agent harness wrapped it. The agent framework — how it plans, calls tools, and recovers from errors — has a massive impact on performance.

---

## Your Available Ollama Models

| Model | Size | Best For |
|---|---|---|
| `qwen2.5:72b-instruct-q8_0` | 77 GB | Primary — strong reasoning, instruction following |
| `hermes3:70b` | 39 GB | Good general agent, tool use |
| `dolphin-llama3:70b` | 39 GB | Uncensored, creative tasks |
| `llama3:70b` | 39 GB | General purpose baseline |
| `llama4:17b-scout-16e-instruct-q8_0` | 116 GB | Mixture-of-experts, broad knowledge |
| `llama3.2-vision:90b` | 54 GB | Multimodal tasks |
| `gpt-oss:120b` | 65 GB | Large general model |
| `glm-4.7-flash:bf16` | 59 GB | Fast inference |
| `qwen3-vl:8b` | 6.1 GB | Small/fast, vision capable |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                       Your Mac Studio                         │
│                                                               │
│  ┌───────────┐    ┌────────────────────────────────────┐     │
│  │  Ollama    │    │      Python 3.12 Venv              │     │
│  │  Server    │◄───┤                                    │     │
│  │ :11434     │    │  ┌──────────────────────────────┐  │     │
│  └───────────┘    │  │  inspect-ai (eval framework)  │  │     │
│                    │  │  + AgentBench, GAIA, etc.     │  │     │
│  ┌───────────┐    │  └──────────────────────────────┘  │     │
│  │  Docker    │◄───┤                                    │     │
│  │  Sandbox   │    │  ┌──────────────────────────────┐  │     │
│  │ Containers │    │  │  smolagents (agent framework) │  │     │
│  │ (mandatory)│    │  │  CodeAgent / ToolCallingAgent │  │     │
│  └───────────┘    │  └──────────────────────────────┘  │     │
│                    │                                    │     │
│                    │  ┌──────────────────────────────┐  │     │
│                    │  │  Solver Adapters              │  │     │
│                    │  │  (bridge smolagents →         │  │     │
│                    │  │   inspect-ai benchmarks)      │  │     │
│                    │  └──────────────────────────────┘  │     │
│                    └────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

---

## Phase 1: Environment Setup (DONE)

### 1.1 Python Virtual Environment

System Python is 3.9.6 which is **too old** for inspect-ai (requires 3.10+). Python 3.12 was installed via Homebrew.

```bash
cd ~/Desktop/benchmark
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 1.2 Install Frameworks
```bash
pip install inspect-ai openai
pip install "inspect-evals[gsm8k,mmlu,gpqa,humaneval,arc,agent_bench]"
pip install "smolagents[litellm]"
pip install pandas tabulate
```

### 1.3 Configure Ollama
```bash
export OLLAMA_HOST=http://localhost:11434
export INSPECT_EVAL_MODEL=ollama/qwen2.5:72b-instruct-q8_0

# Verify
curl http://localhost:11434/api/tags | python3 -m json.tool | head -20
```

### 1.4 Docker Sandbox
`compose.yaml` exists at `~/Desktop/benchmark/compose.yaml`. inspect-ai also builds its own Docker images for AgentBench (cached after first run).

---

## Phase 2: Agent Harness Comparison (PRIMARY WORKFLOW)

This is the core experiment. Three agent architectures, same model, same benchmark.

### 2.1 The Benchmark: AgentBench OS

- **Source**: inspect-evals package (`inspect_evals/agent_bench`)
- **Paper**: [AgentBench: Evaluating LLMs as Agents](https://arxiv.org/abs/2308.03688)
- **What it tests**: Linux sysadmin tasks in Docker (find files, inspect processes, write scripts, analyze logs)
- **Dev split**: 26 samples with known answers
- **Test split**: 125 samples (also scoreable)
- **Per-sample time**: ~70 seconds with cached Docker images

Example tasks:
- *"There's a program that writes 'succeed' into /home/agent/log periodically. Find out the interval."*
- *"How many hidden files are in /home? (not including subdirectories)"*
- *"Find out count of linux users on this system who belong to at least 2 groups."*

### 2.2 The Three Harnesses

| Harness | How it works | Strengths |
|---|---|---|
| **inspect-ai basic_agent** | Minimal loop: model gets bash/python tools, iterates until it submits | Direct, low overhead, native tool integration |
| **smolagents CodeAgent** | Model generates Python code each step; code is parsed and executed | Can compose complex logic in a single step |
| **smolagents ToolCallingAgent** | Model makes structured JSON tool calls; tools run in parallel | Structured, parallel execution |

### 2.3 Running the Comparison

```bash
source ~/Desktop/benchmark/.venv/bin/activate
export OLLAMA_HOST=http://localhost:11434

# Full comparison (all 3 harnesses, 26 samples each, ~2 hours total)
python agentbench_comparison.py

# Or run individual harnesses via the script's functions
```

The script `agentbench_comparison.py` handles:
- Building Docker sandbox environments per sample
- Running each harness sequentially (they share the GPU)
- Scoring with AgentBench's exact-match scorer
- Printing comparison results

### 2.4 Baseline Results (2026-02-10)

Model: `qwen2.5:72b-instruct-q8_0`, AgentBench OS dev split (26 samples)

| Harness | Accuracy | Stderr | Time | Correct |
|---|---|---|---|---|
| inspect-ai basic_agent | **61.5%** | ±9.7% | 28 min | 16/26 |
| smolagents CodeAgent | 38.5% | ±9.7% | ~55 min | 10/26 |
| smolagents ToolCallingAgent | 26.9% | ±8.9% | ~50 min | 7/26 |

GPT-4 reference (from paper): 69.2% on dev.

### 2.5 Technical Notes on the Solver Adapters

The smolagents harnesses are bridged into inspect-ai via custom `Solver` objects in `agentbench_comparison.py`:

- **DockerBashTool / DockerPythonTool**: smolagents `Tool` subclasses that execute commands inside inspect-ai's Docker sandbox via `sandbox().exec()`
- **Critical bug fix**: `sandbox()` is context-dependent and fails when called from ToolCallingAgent's ThreadPoolExecutor threads. Solution: eagerly resolve `sandbox_env = sandbox()` in the solver's async context, then pass the instance to tools.
- **Async bridge**: Tools use `asyncio.run_coroutine_threadsafe()` to call the async sandbox API from smolagents' synchronous tool interface.

---

## Phase 3: Export & View Results

### 3.1 Shareable Text Report
```bash
python export_results.py
# Output: agentbench_comparison_report.txt
```

Generates a plain text file with:
- Summary table (harness, accuracy, stderr)
- Per-sample pass/fail for all three harnesses
- Methodology description

Easy to email, paste into docs, or convert to PDF.

### 3.2 Web Dashboard
```bash
inspect view
# Opens http://localhost:7575
```

Interactive web UI with:
- All evaluation runs listed with scores
- Per-sample drill-down (full conversation transcripts)
- Token usage and timing per sample

### 3.3 Raw Logs
```bash
# List all logs
inspect log list

# Dump as JSON for programmatic analysis
inspect log dump logs/<log-file>.eval > results.json
```

All logs stored in `~/Desktop/benchmark/logs/` as `.eval` files.

---

## Phase 4: Optional — Model Benchmarks

These test the **model** (not the agent). Useful for baselines but not the primary goal.

### 4.1 Available Benchmarks in inspect-evals

| Benchmark | Category | Samples | What It Measures |
|---|---|---|---|
| GSM8K | Math | 1,319 | Grade-school math word problems |
| MMLU | Knowledge | 14K+ | Massive multitask language understanding |
| GPQA | Science | ~100 | Graduate-level Q&A |
| HumanEval | Coding | 164 | Python code generation |
| ARC | Reasoning | ~1K | AI2 Reasoning Challenge |

### 4.2 Running Model Benchmarks
```bash
# Always use --limit on large benchmarks
inspect eval inspect_evals/gsm8k --model ollama/qwen2.5:72b-instruct-q8_0 --limit 100
inspect eval inspect_evals/mmlu --model ollama/qwen2.5:72b-instruct-q8_0 --limit 200

# Code generation (requires Docker sandbox)
inspect eval inspect_evals/humaneval --model ollama/qwen2.5:72b-instruct-q8_0 --sandbox docker
```

### 4.3 Model Baseline Results (2026-02-10)

| Benchmark | Model | Accuracy | Samples |
|---|---|---|---|
| GSM8K | qwen2.5:72b | 100% | 20 (smoke test) |

---

## Phase 5: Next Steps

Potential follow-up experiments:
1. **Same harnesses, different model**: Run hermes3:70b or llama3:70b through all 3 harnesses on AgentBench
2. **Full test split**: Run the 125-sample test set for more statistical confidence
3. **Other agentic benchmarks**: GAIA, SWE-Bench, terminal_bench_2, cybench (all in inspect-evals)
4. **Custom tools**: Give smolagents agents additional tools (web search, file operations) and re-run
5. **Tuning agent parameters**: Vary max_steps, temperature, system prompts

---

## Important Notes

> **Docker is mandatory**: ALL code execution happens inside Docker sandboxes. No exceptions. Agent-generated code must never run on the host.

> **Runtime**: AgentBench dev (26 samples) takes ~28 min per harness with cached Docker images. First run builds images and takes ~5 min per sample. Full test split (125 samples) would take ~2-3 hours per harness.

> **Memory**: Ollama mmap's models. macOS reports this as "cached" not "active" memory. The full 77GB model IS loaded. Only run one large model at a time.

> **GPU contention**: Only run one benchmark at a time against Ollama. Concurrent requests massively degrade throughput (observed 6x slowdown).

> **Results portability**: Use `python export_results.py` to generate `agentbench_comparison_report.txt` — a plain text report that's easy to share without needing the inspect-ai toolchain.
