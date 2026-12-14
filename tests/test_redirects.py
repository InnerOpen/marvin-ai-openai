"""A configured base URL's server can't send the request somewhere else, and the SDK's other client defaults stay."""

from contextlib import suppress

import openai
import pytest
from loopback import clear_proxies, serve
from marvin_integration_sdk.ai import Message, ToolDefinition

from marvin_ai_openai import AzureOpenAIProvider, OpenAIProvider

HI = [Message("user", "hi")]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
TOOLS = [ToolDefinition(name="look", description="Look", input_schema=SCHEMA)]

CALLS = {
    "complete": lambda p: p.complete(HI, "m"),
    "tools": lambda p: p.complete_with_tools(HI, "m", TOOLS),
    "structured": lambda p: p.execute_operation(HI, "m", SCHEMA),
    "embed": lambda p: p.embed(["hi"], "m"),
    "list_models": lambda p: p.list_models(),
    "test_connection": lambda p: p.test_connection(),
}
PROVIDERS = {
    "chat": lambda url: OpenAIProvider("k", base_url=f"{url}/v1"),
    # A base URL naming the official host takes the Responses API.
    "responses": lambda url: OpenAIProvider("k", base_url=f"{url}/api.openai.com/v1"),
    "azure": lambda url: AzureOpenAIProvider("k", base_url=url),
}


@pytest.fixture(autouse=True)
def no_proxies(monkeypatch):
    clear_proxies(monkeypatch)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("kind", PROVIDERS)
def test_a_redirect_from_a_base_url_is_not_followed(kind, call):
    with (
        serve() as (elsewhere, reached),
        serve(307, headers={"location": f"{elsewhere}/landed"}) as (url, requests),
        suppress(Exception),  # what the call makes of the answer doesn't matter here
    ):
        CALLS[call](PROVIDERS[kind](url))
    assert requests, "the configured server was never called"
    assert reached == []


def test_a_redirect_is_reported_as_the_answer_it_is():
    with serve(307, headers={"location": "/landed"}) as (url, requests), pytest.raises(openai.APIStatusError) as raised:
        OpenAIProvider("k", base_url=f"{url}/v1").complete(HI, "m")
    assert raised.value.status_code == 307
    assert len(requests) == 1  # not followed, and not retried


def _settings(client) -> dict:
    """What the SDK configured on its client, and on the httpx client under it (proxy mounts from the environment included)."""
    http = client._client

    def transport(t) -> tuple:
        if t is None:
            return ()
        pool = t._pool
        return (type(pool).__name__, str(getattr(pool, "_proxy_url", None)), pool._max_connections, pool._max_keepalive_connections)

    return {
        "max_retries": client.max_retries,
        "timeout": client.timeout,
        "http_timeout": http.timeout,
        "trust_env": http.trust_env,
        "transport": transport(http._transport),
        "mounts": {pattern.pattern: transport(t) for pattern, t in http._mounts.items()},
    }


@pytest.mark.parametrize(
    "provider, sdk",
    [
        (
            OpenAIProvider("k", base_url="https://gateway.example.test/v1"),
            lambda: openai.OpenAI(api_key="k", base_url="https://gateway.example.test/v1"),
        ),
        (
            AzureOpenAIProvider("k", base_url="https://r.openai.azure.com"),
            lambda: openai.AzureOpenAI(api_key="k", azure_endpoint="https://r.openai.azure.com", api_version="2024-02-01"),
        ),
    ],
    ids=["openai", "azure"],
)
def test_only_redirect_following_differs_from_the_sdks_own_client(monkeypatch, provider, sdk):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.test:3128")
    ours, theirs = provider._client(), sdk()
    assert _settings(ours) == _settings(theirs)
    assert "proxy.example.test" in str(_settings(ours)["mounts"])
    assert (ours._client.follow_redirects, theirs._client.follow_redirects) == (False, True)


def test_the_vendors_own_endpoint_keeps_the_sdks_client():
    assert OpenAIProvider("k")._client()._client.follow_redirects is True


def test_one_http_client_serves_a_providers_calls():
    provider = OpenAIProvider("k", base_url="https://gateway.example.test/v1")
    assert provider._client()._client is provider._client()._client


def test_a_proxy_from_the_environment_carries_the_request(monkeypatch):
    answer = {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with serve(body=answer) as (proxy, requests):
        monkeypatch.setenv("HTTP_PROXY", proxy)
        assert OpenAIProvider("k", base_url="http://gateway.example.test/v1").complete(HI, "m").content == "ok"
    assert requests == ["POST http://gateway.example.test/v1/chat/completions"]
