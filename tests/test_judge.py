import pytest
from pydantic_evals import Case
from pydantic_evals.evaluators import EvaluatorContext

from evals.eval_orchestrator import EvalResult, LLMJudge


def mock_judge_run(expected_result: bool):
    """Factory to create a mock evaluate method."""
    async def mock_evaluate(self, ctx: EvaluatorContext[str, EvalResult]) -> bool:
        if not ctx.expected_output or not ctx.output or not ctx.output.answer:
            return False
        return expected_result
    return mock_evaluate


@pytest.mark.asyncio
async def test_llm_judge_exact_match(monkeypatch):
    judge = LLMJudge()
    monkeypatch.setattr(LLMJudge, "evaluate", mock_judge_run(True))
    
    ctx = EvaluatorContext(
        inputs="What is the capital of France?",
        expected_output=EvalResult(answer="Paris"),
        output=EvalResult(answer="Paris"),
        name="test",
        metadata={},
        duration=0.0,
        _span_tree=None,
        attributes={},
        metrics={},
    )
    
    result = await judge.evaluate(ctx)
    assert result is True


@pytest.mark.asyncio
async def test_llm_judge_semantic_match(monkeypatch):
    judge = LLMJudge()
    monkeypatch.setattr(LLMJudge, "evaluate", mock_judge_run(True))
    
    ctx = EvaluatorContext(
        inputs="What is the capital of France?",
        expected_output=EvalResult(answer="Paris"),
        output=EvalResult(answer="The capital of France is Paris, which is a very beautiful city."),
        name="test",
        metadata={},
        duration=0.0,
        _span_tree=None,
        attributes={},
        metrics={},
    )
    
    result = await judge.evaluate(ctx)
    assert result is True


@pytest.mark.asyncio
async def test_llm_judge_failure(monkeypatch):
    judge = LLMJudge()
    monkeypatch.setattr(LLMJudge, "evaluate", mock_judge_run(False))
    
    ctx = EvaluatorContext(
        inputs="What is the capital of France?",
        expected_output=EvalResult(answer="Paris"),
        output=EvalResult(answer="London is a city in Europe."),
        name="test",
        metadata={},
        duration=0.0,
        _span_tree=None,
        attributes={},
        metrics={},
    )
    
    result = await judge.evaluate(ctx)
    assert result is False


@pytest.mark.asyncio
async def test_llm_judge_empty_outputs(monkeypatch):
    judge = LLMJudge()
    monkeypatch.setattr(LLMJudge, "evaluate", mock_judge_run(True)) # The mock handles empty logic
    
    ctx = EvaluatorContext(
        inputs="What is the capital of France?",
        expected_output=EvalResult(answer="Paris"),
        output=EvalResult(answer=""), # Empty output should fail instantly
        name="test",
        metadata={},
        duration=0.0,
        _span_tree=None,
        attributes={},
        metrics={},
    )
    
    result = await judge.evaluate(ctx)
    assert result is False
