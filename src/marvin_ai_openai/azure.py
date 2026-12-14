"""Azure OpenAI: the same models behind an Azure resource, through Chat Completions.

It is the OpenAI provider with its own client, credentials, prices and model listing. A deployment that
refuses tools while it reasons moves that deployment's tool calls to the Responses API, which needs an
``api_version`` that has it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from marvin_integration_sdk.ai import API_KEY, AIProvider, Credential

from .prices import AZURE_PRICES
from .provider import OpenAIProvider

DEFAULT_API_VERSION = "2024-02-01"


class AzureOpenAIProvider(OpenAIProvider):
    provider_type = "azure"
    logo = "azure.svg"  # the Azure mark: Marvin shows it beside the provider's name
    display_name = "Azure OpenAI"
    credentials = (
        API_KEY,
        Credential("base_url", "Endpoint", required=True, help="https://<resource>.openai.azure.com"),
        Credential("api_version", "API version", default=DEFAULT_API_VERSION),
    )
    prices = AZURE_PRICES
    # A deployment has whatever name its owner gave it, so there is no model to default to or suggest.
    default_model = AIProvider.default_model
    suggested_models = AIProvider.suggested_models

    def __init__(self, api_key: str, base_url: str, api_version: str = DEFAULT_API_VERSION, **client_options: Any) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._api_version = api_version
        self._client_options = client_options
        self._http_client = None
        self._responses = False  # Chat Completions, unless a deployment needs Responses for tools

    @classmethod
    def from_credentials(cls, values: Mapping[str, Any]) -> AzureOpenAIProvider:
        return cls(
            api_key=values.get("api_key") or "", base_url=values.get("base_url") or "", api_version=values.get("api_version") or DEFAULT_API_VERSION
        )

    def _client(self):
        import openai

        return openai.AzureOpenAI(api_key=self._api_key, azure_endpoint=self._base_url, api_version=self._api_version, **self._options())

    # JSON-schema output needs an api_version newer than the default, so an operation is a plain completion whose
    # JSON answer is parsed (the SDK's default), and the structured-answer check takes the same path.
    execute_operation = AIProvider.execute_operation

    def list_models(self) -> list[str]:
        try:
            return [m.id for m in self._client().models.list().data]
        except Exception:  # noqa: BLE001 — an Azure key may not list models; deployments still work
            return []

    def test_connection(self) -> tuple[bool, str]:
        try:
            self._client().models.list()
            return True, "Connected to Azure OpenAI"
        except Exception as e:  # noqa: BLE001 — reported to the admin, never raised
            return False, str(e)
