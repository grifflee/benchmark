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
