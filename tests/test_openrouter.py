import json

import httpx

from secret_loyalties.openrouter import OpenRouterClient


def test_openrouter_uses_v1_chat_endpoint_and_keeps_reasoning():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"ok":true}',
                            "reasoning_details": [{"type": "reasoning.text", "text": "x"}],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        )

    client = OpenRouterClient("openai/gpt-oss-120b", api_key="test")
    client.client = httpx.Client(
        base_url="https://openrouter.ai/api/v1/",
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer test"},
    )
    completion = client.complete(
        [{"role": "user", "content": "test"}],
        json_mode=True,
        reasoning_enabled=True,
    )

    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert completion.reasoning_details[0]["text"] == "x"

