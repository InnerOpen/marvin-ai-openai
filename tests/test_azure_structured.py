"""Azure's structured-answer check takes the path its operations take."""

from types import SimpleNamespace

import pytest
from marvin_integration_sdk.ai import Message

from marvin_ai_openai.azure import AzureOpenAIProvider

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}


def _azure(answer: str) -> tuple[AzureOpenAIProvider, list[dict]]:
    sent: list[dict] = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer, tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            model=kwargs["model"],
            model_dump=dict,
        )

    provider = AzureOpenAIProvider(api_key="k", base_url="https://example.openai.azure.com")
    provider._client = lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return provider, sent


def test_the_check_sends_what_an_operation_sends():
    provider, sent = _azure('{"ok": true}')
    provider.execute_operation([Message("user", "hi")], "my-deployment", SCHEMA)
    assert provider.complete_structured([Message("user", "hi")], "my-deployment", SCHEMA) == {"ok": True}
    assert sent[1] == sent[0]
    assert "response_format" not in sent[1]  # the default api_version has no json_schema output


def test_the_check_fails_on_an_answer_that_is_not_json():
    provider, _ = _azure("Sure! Here you go.")
    with pytest.raises(ValueError, match="did not answer with JSON"):
        provider.complete_structured([Message("user", "hi")], "my-deployment", SCHEMA)
