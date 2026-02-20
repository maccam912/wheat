"""
evals/eval_orchestrator.py
==========================
Pydantic-evals evaluation of the full Wheat orchestrator pipeline.

Sweeps a matrix of models, capturing the complete multi-agent trace
(router → chat/plan/direct → solver) and sends results to Logfire.

How to run:
    uv run python evals/eval_orchestrator.py                         # uses cases.csv
    uv run python evals/eval_orchestrator.py --hotpotqa --max-cases 20  # uses HotPotQA

Model matrix:
    Edit MODEL_MATRIX below to compare different models.
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Ensure the project root is on sys.path so `wheat` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logfire
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

# ---------------------------------------------------------------------------
# Logfire — must be configured BEFORE evaluate_sync() so traces are captured
# ---------------------------------------------------------------------------
logfire.configure(send_to_logfire="if-token-present")
logfire.instrument_pydantic_ai()

# ===========================================================================
#  ▼▼▼  MODEL MATRIX — add/remove models to compare  ▼▼▼
# ===========================================================================
MODEL_MATRIX: list[str] = [
    # "z-ai/glm-5",
    # "qwen/qwen3.5-397b-a17b",
    "google/gemini-3-flash-preview",
    # "anthropic/claude-haiku-4.5",
    # "openai/gpt-oss-120b",
    # "openai/gpt-oss-20b",
    # "minimax/minimax-m2.5",
    # "moonshotai/kimi-k2.5",
    # "deepseek/deepseek-v3.2",
]
# ===========================================================================


# ---------------------------------------------------------------------------
# Rich output type — answer + full multi-agent trace
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Returned by the task function: final answer + full message traces."""

    answer: str
    traces: list[dict] = field(default_factory=list)
    cost_summary: str = ""
    cost_usd: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Dataset loading — CSV or HotPotQA
# ---------------------------------------------------------------------------
_CASES_CSV = Path(__file__).resolve().parent / "cases.csv"


def _load_csv_cases() -> list[Case[str, EvalResult]]:
    """Load eval cases from cases.csv (columns: name, prompt, expected_substring)."""
    cases: list[Case[str, EvalResult]] = []
    with open(_CASES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cases.append(
                Case(
                    name=row["name"].strip(),
                    inputs=row["prompt"].strip(),
                    expected_output=EvalResult(answer=row["expected_substring"].strip()),
                )
            )
    if not cases:
        raise ValueError(f"No cases found in {_CASES_CSV}")
    return cases


def _load_hotpotqa_cases(
    split: str = "validation", max_cases: int | None = None
) -> list[Case[str, EvalResult]]:
    """Load HotPotQA from HuggingFace via the datasets library."""
    from datasets import load_dataset

    print(f"  Loading HotPotQA distractor ({split}) from HuggingFace...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)

    if max_cases:
        ds = ds.select(range(min(max_cases, len(ds))))

    cases: list[Case[str, EvalResult]] = []
    for i, row in enumerate(ds):
        question = row.get("question", "")
        answer = row.get("answer", "")
        qtype = row.get("type", "")
        level = row.get("level", "")

        cases.append(
            Case(
                name=f"hotpot_{i:04d}",
                inputs=question,
                expected_output=EvalResult(answer=answer),
                metadata={"source": "hotpotqa", "type": qtype, "level": level},
            )
        )

    print(f"  Loaded {len(cases)} HotPotQA cases")
    return cases


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------

JUDGE_MODEL = "google/gemini-3-flash-preview"


@dataclass
class LLMJudge(Evaluator[str, EvalResult]):
    """Uses an LLM to judge whether the agent's answer is correct."""

    async def evaluate(self, ctx: EvaluatorContext[str, EvalResult]) -> bool:
        from pydantic_ai import Agent
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        if not ctx.expected_output or not ctx.output:
            return False
        expected = ctx.expected_output.answer
        got = ctx.output.answer or ""

        prompt = (
            f"You are a strict answer grader. Given a question, the accepted correct answer, "
            f"and the agent's response, determine if the agent got the answer RIGHT.\n\n"
            f"Question: {ctx.inputs}\n"
            f"Accepted answer: {expected}\n"
            f"Agent's response: {got}\n\n"
            f"The agent's response does NOT need to match exactly — it just needs to clearly "
            f"contain or convey the correct answer somewhere in its text.\n"
            f"If you are unsure, answer FAIL.\n\n"
            f"Reply with exactly one word: PASS or FAIL"
        )

        provider = OpenRouterProvider(api_key=os.environ.get("OPENROUTER_API_KEY", ""))
        judge = Agent(
            OpenRouterModel(JUDGE_MODEL, provider=provider),
            output_type=str,
            instructions="You are a strict answer grader. Reply with exactly one word: PASS or FAIL.",
        )
        result = await judge.run(prompt)
        return result.output.strip().upper().startswith("PASS")


@dataclass
class ReportCost(Evaluator[str, EvalResult]):
    """Reports cost_usd as a metric in the results table."""

    def evaluate(self, ctx: EvaluatorContext[str, EvalResult]) -> float:
        if ctx.output:
            return ctx.output.cost_usd
        return 0.0


# ---------------------------------------------------------------------------
# Task factory — one per model in the matrix
# ---------------------------------------------------------------------------



CASE_TIMEOUT = 120  # seconds


def make_task(model_name: str, max_plan_steps: int = 25):
    """Return an async task function that runs the full Orchestrator with the given model."""

    async def run_orchestrator(question: str) -> EvalResult:
        from wheat.memory_store import MemoryStore
        from wheat.orchestrator import Orchestrator
        from wheat.tool_registry import ToolRegistry
        from wheat.tools import register_builtin_tools

        memory_store = MemoryStore(db_path=":memory:")
        tool_registry = ToolRegistry()
        register_builtin_tools(tool_registry, memory_store)
        orchestrator = Orchestrator(
            memory_store=memory_store,
            tool_registry=tool_registry,
            model_name=model_name,
            max_plan_steps=max_plan_steps,
        )

        from pydantic_ai.exceptions import UnexpectedModelBehavior

        try:
            # Wrap the entire run in a timeout
            response, cost = await asyncio.wait_for(
                orchestrator.run(question), timeout=CASE_TIMEOUT
            )
            return EvalResult(
                answer=response,
                traces=cost.message_traces,
                cost_summary=cost.summary(),
                cost_usd=cost.cost_usd,
            )
        except asyncio.TimeoutError:
            return EvalResult(answer="", error="Timeout (exceeded 120s)")
        except UnexpectedModelBehavior as e:
            # Catch pydantic-ai specific generation errors
            return EvalResult(answer="", error=f"Model Error: {e}")
        finally:
            memory_store.close()

    run_orchestrator.__name__ = f"orchestrator_{model_name.replace('/', '_')}"
    return run_orchestrator


# ---------------------------------------------------------------------------
# Main — sweep every model in the matrix
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import asyncio

    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="Wheat orchestrator evals")
    parser.add_argument("--hotpotqa", action="store_true", help="Use HotPotQA benchmark instead of cases.csv")
    parser.add_argument("--hotpotqa-split", default="validation", choices=["train", "validation"], help="HotPotQA split (default: validation)")
    parser.add_argument("--max-steps", type=int, default=25, help="Max plan steps per turn (default: 25)")
    parser.add_argument("--max-cases", type=int, default=100, help="Max number of cases to run")
    args = parser.parse_args()

    # Load dataset
    if args.hotpotqa:
        cases = _load_hotpotqa_cases(split=args.hotpotqa_split, max_cases=args.max_cases)
    else:
        cases = _load_csv_cases()
        if args.max_cases:
            cases = cases[: args.max_cases]

    dataset = Dataset[str, EvalResult](
        name="wheat_orchestrator_eval",
        cases=cases,
    )
    dataset.add_evaluator(LLMJudge())
    dataset.add_evaluator(ReportCost())

    async def run_all_models():
        async def run_one(model: str):
            print(f"\n{'='*60}")
            print(f"  Model: {model}")
            print(f"{'='*60}")

            task = make_task(model, max_plan_steps=args.max_steps)
            report = await dataset.evaluate(task, max_concurrency=25)
            report.print(include_input=True, include_output=True, include_durations=True)

        await asyncio.gather(*(run_one(m) for m in MODEL_MATRIX))

    asyncio.run(run_all_models())

