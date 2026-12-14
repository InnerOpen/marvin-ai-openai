# marvin-ai-openai

OpenAI for [Marvin](https://github.com/InnerOpen/marvin), as AI provider plugins. One package, two
providers:

- **`openai`**: the OpenAI API through the **Responses API** (every model takes the same length limit,
  function tools work while a model reasons, nothing is stored at OpenAI: `store=False`). With a custom
  base URL it talks to an **OpenAI-compatible server** (vLLM, LM Studio, a proxy) through Chat
  Completions instead, since most of them don't implement Responses.
- **`azure`**: **Azure OpenAI** deployments, through Chat Completions. It shares the request code with
  `openai`: a parameter a deployment refuses (`max_tokens` → `max_completion_tokens`, a temperature on a
  reasoning model) is corrected from its own 400 and remembered; a deployment that refuses tools while
  it reasons moves its tool calls to the Responses API (that needs an `api_version` that has it).

No model names are coded anywhere except the price table: a new model works the day it ships.

## Install

This plugin is baked into the Marvin backend image (the `plugins` group in Marvin's `pyproject.toml`, pinned
to a release tag), so there is nothing to install. Only a platform admin changes what the image holds; every
workspace can then pick the provider in **Settings → AI**. To change the version, move the pin in Marvin.
An entry in the chart's `plugins.packages` for a package the image already has is dropped in favour of the
image's copy.

It registers in the `marvin.ai_providers` entry-point group under the slugs `openai` and `azure`. Marvin core ships no AI
provider of its own. **Admin → Plugins** lists `marvin-ai-openai` with kind *AI provider*.

## Settings

Platform credentials (every workspace in *platform* credential mode):

| Provider | Setting | |
|---|---|---|
| openai | `OPENAI_API_KEY` | secret, masked |
| openai | `OPENAI_BASE_URL` | optional: an OpenAI-compatible server. Redirects aren't followed, so give its final address |
| azure | `AZURE_API_KEY` | secret, masked |
| azure | `AZURE_BASE_URL` | required: `https://<resource>.openai.azure.com`. Redirects aren't followed |
| azure | `AZURE_API_VERSION` | default `2024-02-01` |

A workspace in *workspace* credential mode uses its own key (a workspace secret) and, for Azure, a
provider row with the endpoint and `api_version` in its metadata.

## Prices

`prices.py` holds OpenAI's standard-tier prices per model (USD per million tokens). A dated snapshot
(`gpt-4o-2024-08-06`) takes its base id's price; a model that isn't listed has no estimate, and Marvin
shows the run as unpriced rather than free. A new price is a release of this package, not of Marvin.

**Prompt caching.** OpenAI caches a repeated prompt prefix on its own (prompts over 1,024 tokens) and bills the
cached part at a tenth of the input rate. The usage reports it (`cached_prompt_tokens`, from
`input_tokens_details.cached_tokens` / `prompt_tokens_details.cached_tokens`) and every price here carries the
cached rate, so Marvin's estimate matches the bill instead of charging the whole prompt at full rate.

## Develop

```sh
uv run --extra dev pytest -q
uv run --extra dev ruff check . && uv run --extra dev ruff format --check .
```

The tests never call OpenAI. `tests/fake_server.py` is a fake OpenAI server behind
`httpx.MockTransport`, so requests and answers still go through the `openai` SDK's own encoding and
parsing; the SDK's conformance kit (`marvin_integration_sdk.ai.testing`) runs over it for the official
API, an OpenAI-compatible server and Azure.
