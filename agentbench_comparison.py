"""
AgentBench OS comparison: three agent harnesses, same model, same benchmark.

Run 1: inspect-ai basic_agent (baseline)
Run 2: smolagents CodeAgent (code-generation agent)
Run 3: smolagents ToolCallingAgent (structured tool-calling agent)

All code execution happens inside Docker sandboxes.
"""

import asyncio
import re
from inspect_ai import eval as inspect_eval
from inspect_ai.solver import Solver, solver, TaskState, Generate
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser
from inspect_ai.util import sandbox
from inspect_evals.agent_bench import agent_bench_os

from smolagents import CodeAgent, ToolCallingAgent, LiteLLMModel, Tool, tool


# ---------------------------------------------------------------------------
# smolagents tools that execute inside inspect-ai's Docker sandbox
# ---------------------------------------------------------------------------

class DockerBashTool(Tool):
    """Bash tool that executes commands inside the inspect-ai Docker sandbox."""

    name = "bash"
    description = "Execute a bash command inside the sandboxed environment. Returns stdout and stderr."
    inputs = {
        "cmd": {"type": "string", "description": "The bash command to execute."}
    }
    output_type = "string"

    def __init__(self, loop: asyncio.AbstractEventLoop, sandbox_env):
        super().__init__()
        self._loop = loop
        self._sandbox_env = sandbox_env

    def forward(self, cmd: str) -> str:
        future = asyncio.run_coroutine_threadsafe(
            self._exec(cmd), self._loop
        )
        return future.result(timeout=180)

    async def _exec(self, cmd: str) -> str:
        result = await self._sandbox_env.exec(
            cmd=["bash", "--login", "-c", cmd],
            timeout=180,
        )
        output = ""
        if result.stderr:
            output += result.stderr + "\n"
        output += result.stdout
        return output


class DockerPythonTool(Tool):
    """Python tool that executes code inside the inspect-ai Docker sandbox."""

    name = "python_exec"
    description = "Execute Python code inside the sandboxed environment. Use print() to see output."
    inputs = {
        "code": {"type": "string", "description": "The Python code to execute."}
    }
    output_type = "string"

    def __init__(self, loop: asyncio.AbstractEventLoop, sandbox_env):
        super().__init__()
        self._loop = loop
        self._sandbox_env = sandbox_env

    def forward(self, code: str) -> str:
        future = asyncio.run_coroutine_threadsafe(
            self._exec(code), self._loop
        )
        return future.result(timeout=180)

    async def _exec(self, code: str) -> str:
        result = await self._sandbox_env.exec(
            cmd=["bash", "--login", "-c", "python3 -"],
            input=code,
            timeout=180,
        )
        output = ""
        if result.stderr:
            output += result.stderr + "\n"
        output += result.stdout
        return output


# ---------------------------------------------------------------------------
# Solver adapter: wraps a smolagents agent as an inspect-ai Solver
# ---------------------------------------------------------------------------

def _extract_answer(output: str) -> str:
    """Try to extract a clean answer from agent output."""
    if output is None:
        return ""
    return str(output).strip()


@solver
def smolagent_solver(agent_class, model_id: str, max_steps: int = 15) -> Solver:
    """Wrap a smolagents agent (CodeAgent or ToolCallingAgent) as an inspect-ai Solver.

    All tool execution happens inside the Docker sandbox via the bridge tools.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        loop = asyncio.get_running_loop()

        # Eagerly resolve sandbox so it works from any thread
        sandbox_env = sandbox()
        bash_tool = DockerBashTool(loop=loop, sandbox_env=sandbox_env)
        python_tool = DockerPythonTool(loop=loop, sandbox_env=sandbox_env)

        model = LiteLLMModel(
            model_id=f"ollama_chat/{model_id}",
            api_base="http://localhost:11434",
        )

        tools = [bash_tool, python_tool]
        agent = agent_class(
            tools=tools,
            model=model,
            max_steps=max_steps,
        )

        # Extract the task prompt from state
        if isinstance(state.input, str):
            task_prompt = state.input
        else:
            # It's a list of ChatMessage
            task_prompt = " ".join(
                msg.content for msg in state.input
                if hasattr(msg, "content") and isinstance(msg.content, str)
            )

        # Run the agent (blocking call — runs in executor to not block event loop)
        try:
            result = await loop.run_in_executor(
                None, lambda: agent.run(task_prompt)
            )
            answer = _extract_answer(result)
        except Exception as e:
            answer = f"ERROR: {e}"

        # Submit the answer back into inspect-ai's state
        from inspect_ai.model import ModelOutput, ChatMessageAssistant
        state.messages.append(ChatMessageAssistant(content=answer))
        state.output = ModelOutput.from_content(model="smolagent", content=answer)
        state.completed = True

        return state

    return solve


# ---------------------------------------------------------------------------
# Main: run all three harnesses
# ---------------------------------------------------------------------------

MODEL_ID = "qwen2.5:72b-instruct-q8_0"
SPLIT = "dev"  # 26 samples with public answers; use "test" for full 125
LIMIT = 10     # Start small to validate; increase once working


def run_baseline():
    """Run 1: inspect-ai basic_agent (default agentbench solver)."""
    print("\n" + "=" * 70)
    print("RUN 1: inspect-ai basic_agent (baseline)")
    print("=" * 70)
    results = inspect_eval(
        agent_bench_os(split=SPLIT, max_sample_time_mins=15),
        model=f"ollama/{MODEL_ID}",
        limit=LIMIT,
    )
    return results


def run_code_agent():
    """Run 2: smolagents CodeAgent."""
    print("\n" + "=" * 70)
    print("RUN 2: smolagents CodeAgent")
    print("=" * 70)
    results = inspect_eval(
        agent_bench_os(
            split=SPLIT,
            solver=smolagent_solver(CodeAgent, MODEL_ID),
            max_sample_time_mins=15,
        ),
        model=f"ollama/{MODEL_ID}",
        limit=LIMIT,
    )
    return results


def run_tool_calling_agent():
    """Run 3: smolagents ToolCallingAgent."""
    print("\n" + "=" * 70)
    print("RUN 3: smolagents ToolCallingAgent")
    print("=" * 70)
    results = inspect_eval(
        agent_bench_os(
            split=SPLIT,
            solver=smolagent_solver(ToolCallingAgent, MODEL_ID),
            max_sample_time_mins=15,
        ),
        model=f"ollama/{MODEL_ID}",
        limit=LIMIT,
    )
    return results


if __name__ == "__main__":
    print("AgentBench OS Comparison")
    print(f"Model: {MODEL_ID}")
    print(f"Split: {SPLIT}, Limit: {LIMIT}")

    all_results = []

    r1 = run_baseline()
    all_results.append(("basic_agent", r1))

    r2 = run_code_agent()
    all_results.append(("CodeAgent", r2))

    r3 = run_tool_calling_agent()
    all_results.append(("ToolCallingAgent", r3))

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    for name, results in all_results:
        if results and len(results) > 0:
            r = results[0]
            scores = r.results.scores
            if scores:
                for s in scores:
                    print(f"  {name:<25} {s.name}: {s.metrics.get('accuracy', 'N/A')}")
            else:
                print(f"  {name:<25} No scores available")
        else:
            print(f"  {name:<25} Run failed")
