"""Official streaming Responses API adapter; provider details stay here."""

from time import perf_counter
import httpx
from adaption import APIConnectionError, APIStatusError

from .providers import ModelResponse, ProviderError, estimated_cost, http_status_error


class StreamingProvider:
    def __init__(self, base):
        self.base = base

    def complete(
        self, model, messages, *, tools, max_output_tokens, timeout, tool_choice="auto"
    ):
        if model.provider != "adaption" or model.id.startswith("stack:"):
            raise ValueError("Use a direct Adaption model ID")
        if set(model.settings) - {"temperature"}:
            raise ValueError("Unsupported model setting")
        options = {
            "model": model.id,
            "input": messages,
            "max_output_tokens": max_output_tokens,
            "stream": True,
            **model.settings,
        }
        if tools:
            options["tools"] = tools
        if tool_choice != "auto":
            options["tool_choice"] = tool_choice
        started = perf_counter()
        final = None
        try:
            with self.base.client.responses.create(
                **options, timeout=timeout
            ) as stream:
                for event in stream:
                    if perf_counter() - started > timeout:
                        raise ProviderError("Stream total deadline exceeded")
                    if event.type in {
                        "response.completed",
                        "response.incomplete",
                        "response.failed",
                    }:
                        final = event.response
        except APIStatusError as exc:
            raise http_status_error(
                "Adaption stream", exc.status_code, exc.response.headers, exc.body
            ) from None
        except APIConnectionError as exc:
            raise ProviderError(
                f"Adaption stream connection error: {type(exc).__name__}", True
            ) from None
        except httpx.TransportError as exc:
            raise ProviderError(
                f"Adaption stream transport error: {type(exc).__name__}", True
            ) from None
        if final is None:
            raise ProviderError("Stream ended without a terminal response")
        raw = final.model_dump(mode="json", exclude_none=True)
        return ModelResponse(
            final.output_text or "",
            raw.get("output", []),
            raw,
            perf_counter() - started,
            raw.get("usage"),
            estimated_cost(model, raw.get("usage")),
            model.unit,
        )

    def close(self):
        self.base.close()
