from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.llm.client import (
    LocalLLMClient,
    StructuredOutputTruncatedError,
)


class ResponseModel(BaseModel):
    answer: str


class FakeOllamaClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, list):
            return self.response.pop(0)

        return self.response


def test_local_client_uses_configured_output_budget():
    response = SimpleNamespace(
        message=SimpleNamespace(content='{"answer": "ok"}'),
        done_reason="stop",
        prompt_eval_count=10,
        eval_count=5,
    )
    client = LocalLLMClient(
        max_retries=0,
        num_predict=1800,
    )
    fake_client = FakeOllamaClient(response)
    client.client = fake_client

    result = client.generate_structured("Answer the question.", ResponseModel)

    assert result.answer == "ok"
    assert fake_client.calls[0]["options"]["num_predict"] == 1800


def test_local_client_reports_output_limit_as_truncation():
    response = SimpleNamespace(
        message=SimpleNamespace(content='{"answer": "incomplete'),
        done_reason="length",
    )
    client = LocalLLMClient(max_retries=0, num_predict=1800)
    client.client = FakeOllamaClient(response)

    with pytest.raises(RuntimeError) as exc_info:
        client.generate_structured("Answer the question.", ResponseModel)

    assert isinstance(exc_info.value.__cause__, StructuredOutputTruncatedError)
    assert "num_predict=1800" in str(exc_info.value.__cause__)


def test_local_client_reprompts_after_invalid_structured_output():
    invalid_response = SimpleNamespace(
        message=SimpleNamespace(content='{"answer": ""}'),
        done_reason="stop",
    )
    valid_response = SimpleNamespace(
        message=SimpleNamespace(content='{"answer": "complete"}'),
        done_reason="stop",
    )

    class NonBlankResponse(BaseModel):
        answer: str

        def model_post_init(self, __context):
            if not self.answer.strip():
                raise ValueError("answer must not be blank")

    client = LocalLLMClient(max_retries=1, num_predict=1800)
    fake_client = FakeOllamaClient([invalid_response, valid_response])
    client.client = fake_client

    result = client.generate_structured("Answer the question.", NonBlankResponse)

    assert result.answer == "complete"
    assert len(fake_client.calls) == 2
    assert "previous response was rejected" in fake_client.calls[1][
        "messages"
    ][0]["content"]
