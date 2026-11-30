"""Provider interface and adapters for model endpoints.

Implement Provider.complete to add another service. The experiment consumes
ordinary JSON messages and normalized responses, never SDK model instances.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from time import perf_counter
from typing import Protocol
from urllib.parse import urlsplit

from dotenv import load_dotenv

from .artifacts import retry_after_seconds, strict_json


DEFAULT_ADAPTION_ENDPOINT = "https://api.prod.adaptionlabs.ai"
PROVIDERS = ("adaption", "openai_chat")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str = "adaption"
    input_per_million: float = 0.0
    output_per_million: float = 0.0
    unit: str = "credits"
    settings: dict = field(default_factory=dict)


@dataclass
class ModelResponse:
    text: str
    output: list[dict]
    raw: dict
    seconds: float
    usage: dict | None
    estimated_cost: float | None
    unit: str

    @property
    def calls(self) -> list[dict]:
        return [item for item in self.output if item.get("type") == "function_call"]


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
        *,
        retry_after: float | None = None,
        quota_exhausted: bool = False,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after_seconds = retry_after
        self.quota_exhausted = quota_exhausted


class Provider(Protocol):
    def complete(
        self,
        model: ModelSpec,
        messages: list[dict] | str,
        *,
        tools: list[dict],
        max_output_tokens: int,
        timeout: float,
        tool_choice: str | dict = "auto",
    ) -> ModelResponse: ...

    def close(self) -> None: ...


def endpoint_url(endpoint: str) -> str:
    """Accept service base URLs; keep credentials out of persisted request specs."""
    if not isinstance(endpoint, str):
        raise ValueError("Provider endpoint must be a URL")
    value = urlsplit(endpoint)
    if (
        value.scheme not in {"http", "https"}
        or not value.hostname
        or value.username is not None
        or value.password is not None
        or value.query
        or value.fragment
    ):
        raise ValueError(
            "Provider endpoint must be an HTTP(S) base URL without credentials or query"
        )
    return endpoint.rstrip("/")


def http_status_error(provider: str, status: int, headers, body) -> ProviderError:
    detail = body.get("error", body) if isinstance(body, dict) else {}
    code = detail.get("code") if isinstance(detail, dict) else None
    quota_exhausted = code in (
        "insufficient_quota",
        "credit_balance_exhausted",
        "billing_hard_limit_reached",
        "spend_limit_exceeded",
    )
    retryable = (status in {408, 409, 429} or status >= 500) and not quota_exhausted
    return ProviderError(
        f"{provider} HTTP {status}",
        retryable,
        status,
        retry_after=retry_after_seconds(headers.get("retry-after")),
        quota_exhausted=quota_exhausted,
    )


def estimated_cost(model: ModelSpec, usage: dict | None) -> float | None:
    """Catalog estimate at uncached rates, not an invoice; missing usage is unknown."""
    if not model.input_per_million and not model.output_per_million:
        return 0.0
    if not usage or any(
        type(usage.get(k)) is not int or usage[k] < 0
        for k in ("input_tokens", "output_tokens")
    ):
        return None
    return (
        usage["input_tokens"] * model.input_per_million
        + usage["output_tokens"] * model.output_per_million
    ) / 1_000_000


class AdaptionProvider:
    def __init__(self, env_file: str | Path = ".env", client=None, *, endpoint=None):
        if client is not None:
            self.client = client
            return
        try:
            from adaption import Adaption
        except ImportError:
            raise ValueError(
                "Install semantic-audit[adaption] to use the Adaption provider"
            ) from None
        load_dotenv(env_file, override=False)
        if not os.environ.get("ADAPTION_API_KEY"):
            raise ValueError("Set ADAPTION_API_KEY in the environment/.env")
        # Keep the selected gateway and the journal's request identity in sync.
        self.client = Adaption(
            base_url=endpoint or DEFAULT_ADAPTION_ENDPOINT, max_retries=0
        )

    def complete(
        self,
        model: ModelSpec,
        messages: list[dict] | str,
        *,
        tools: list[dict],
        max_output_tokens: int,
        timeout: float,
        tool_choice: str | dict = "auto",
    ) -> ModelResponse:
        from adaption import APIConnectionError, APIStatusError

        if model.provider != "adaption" or model.id.startswith("stack:"):
            raise ValueError(
                "Use a direct Adaption model ID, not a persistent inference stack"
            )
        if set(model.settings) - {"temperature"}:
            raise ValueError(
                "Adaption settings currently support only temperature; no silent overrides"
            )
        started = perf_counter()
        options = {
            "model": model.id,
            "input": messages,
            "max_output_tokens": max_output_tokens,
            **model.settings,
        }
        if tools:
            options["tools"] = tools
        if tool_choice != "auto":
            options["tool_choice"] = tool_choice
        # Direct model calls have no stack memory and store defaults to false.
        # max_tool_calls is for Adaption's hosted/MCP loop; our local solver
        # enforces its own function-call limit instead.
        try:
            response = self.client.responses.create(**options, timeout=timeout)
        except APIStatusError as exc:
            raise http_status_error(
                "Adaption", exc.status_code, exc.response.headers, exc.body
            ) from None
        except APIConnectionError as exc:
            raise ProviderError(
                f"Adaption connection error: {type(exc).__name__}", True
            ) from None
        raw = response.model_dump(mode="json", exclude_none=True)
        usage = raw.get("usage")
        return ModelResponse(
            response.output_text or "",
            raw.get("output", []),
            raw,
            perf_counter() - started,
            usage,
            estimated_cost(model, usage),
            model.unit,
        )

    def close(self):
        self.client.close()


class OpenAIChatProvider:
    """Chat Completions for compatible services, including local inference servers."""

    def __init__(self, endpoint: str, env_file: str | Path = ".env", *, client=None):
        import httpx

        self.url = endpoint_url(endpoint) + "/chat/completions"
        if client is None:
            load_dotenv(env_file, override=False)
            key = os.environ.get("OPENAI_COMPAT_API_KEY")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            client = httpx.Client(headers=headers)
        self.client = client

    def complete(
        self,
        model: ModelSpec,
        messages: list[dict] | str,
        *,
        tools: list[dict],
        max_output_tokens: int,
        timeout: float,
        tool_choice: str | dict = "auto",
    ) -> ModelResponse:
        import httpx

        if model.provider != "openai_chat":
            raise ValueError("Expected an openai_chat model")
        reserved = {
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "tools",
            "tool_choice",
            "stream",
            "n",
        }
        if reserved & model.settings.keys():
            raise ValueError(
                "Model settings must leave the audit request structure intact"
            )
        payload = {
            **model.settings,
            "model": model.id,
            "messages": [{"role": "user", "content": messages}]
            if isinstance(messages, str)
            else messages,
            "max_completion_tokens": max_output_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {k: v for k, v in tool.items() if k != "type"},
                }
                for tool in tools
            ]
            payload["tool_choice"] = (
                {"type": "function", "function": {"name": tool_choice["name"]}}
                if isinstance(tool_choice, dict)
                else tool_choice
            )
        started = perf_counter()
        try:
            response = self.client.post(self.url, json=payload, timeout=timeout)
        except httpx.TransportError as exc:
            raise ProviderError(
                f"Chat Completions connection error: {type(exc).__name__}", True
            ) from None
        try:
            raw = strict_json(response.text)
        except ValueError:
            raw = None
        if not response.is_success:
            raise http_status_error(
                "Chat Completions", response.status_code, response.headers, raw
            )
        if not isinstance(raw, dict):
            raise ProviderError("Chat Completions returned an invalid response")
        choices = raw.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise ProviderError("Chat Completions returned an invalid choice list")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderError("Chat Completions returned an invalid message")
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or any(
            not isinstance(call, dict)
            or call.get("type") != "function"
            or not isinstance(call.get("function"), dict)
            for call in calls
        ):
            raise ProviderError("Chat Completions returned invalid function calls")
        output = [{**call["function"], "type": "function_call"} for call in calls]
        native_usage = raw.get("usage")
        usage = (
            None
            if not isinstance(native_usage, dict)
            else {
                "input_tokens": native_usage.get("prompt_tokens"),
                "output_tokens": native_usage.get("completion_tokens"),
            }
        )
        status = (
            "completed"
            if choice.get("finish_reason") in {"stop", "tool_calls"}
            else "incomplete"
        )
        return ModelResponse(
            message.get("content") or "",
            output,
            {**raw, "status": status},
            perf_counter() - started,
            usage,
            estimated_cost(model, usage),
            model.unit,
        )

    def close(self):
        self.client.close()


def create_provider(
    name: str, endpoint: str | None = None, env_file: str | Path = ".env"
) -> Provider:
    if name == "adaption":
        base = AdaptionProvider(env_file, endpoint=endpoint)
        from .streaming import StreamingProvider

        return StreamingProvider(base)
    if name == "openai_chat":
        if not endpoint:
            raise ValueError("An openai_chat endpoint is required")
        return OpenAIChatProvider(endpoint, env_file)
    raise ValueError(f"Provider {name!r} is not implemented")
