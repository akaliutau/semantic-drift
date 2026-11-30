import json

import httpx
import pytest

from pipeline.parsing import submission
from pipeline.protocol import AUTHOR_TOOL
from pipeline.providers import ModelSpec, OpenAIChatProvider, ProviderError
from pipeline.requests import request_spec


def test_openai_compatible_tool_request_round_trips_without_adaption():
    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["max_completion_tokens"] == 80
        assert payload["tool_choice"] == {
            "type": "function",
            "function": {"name": "submit_rewrite"},
        }
        assert (
            payload["tools"][0]["function"]["parameters"]
            == AUTHOR_TOOL[0]["parameters"]
        )
        return httpx.Response(
            200,
            json={
                "model": "served-model",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "submit_rewrite",
                                        "arguments": '{"text":"rewritten"}',
                                    },
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    provider = OpenAIChatProvider("http://localhost:8000/v1", client=client)
    try:
        model = ModelSpec(
            "served-model",
            provider="openai_chat",
            input_per_million=1,
            output_per_million=2,
        )
        response = provider.complete(
            model,
            [{"role": "user", "content": "Rewrite this"}],
            tools=AUTHOR_TOOL,
            max_output_tokens=80,
            timeout=1,
            tool_choice={"type": "function", "name": "submit_rewrite"},
        )
        assert response.raw["status"] == "completed"
        assert response.estimated_cost == pytest.approx(28e-6)
        assert submission(response, AUTHOR_TOOL) == ({"text": "rewritten"}, "native")
    finally:
        provider.close()


def test_malformed_chat_envelope_becomes_a_recordable_provider_error():
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": {"bad": None}})
    )
    provider = OpenAIChatProvider(
        "http://localhost:8000/v1", client=httpx.Client(transport=transport)
    )
    try:
        with pytest.raises(ProviderError, match="invalid choice list"):
            provider.complete(
                ModelSpec("id", provider="openai_chat"),
                "text",
                tools=AUTHOR_TOOL,
                max_output_tokens=10,
                timeout=1,
            )
    finally:
        provider.close()


def test_endpoint_selects_cache_identity():
    model = {"id": "same-id", "max_output_tokens": 80}
    adaption = request_spec(model, "question", AUTHOR_TOOL)
    other = request_spec(
        {**model, "provider": "openai_chat", "endpoint": "http://localhost/v1"},
        "question",
        AUTHOR_TOOL,
    )
    assert other["provider"] != adaption["provider"]
    assert other["endpoint"] == "http://localhost/v1"
