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
