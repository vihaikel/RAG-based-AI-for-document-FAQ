import json
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors, types
from pydantic import BaseModel

from rag_assistant.core.gemini import GeminiFailure, ask_json


class Reply(BaseModel):
    number: int


def fake_client(text='{"number": 4}', reason="STOP", error=None):
    requests = []

    def generate(**request):
        requests.append(request)
        if error:
            raise error
        candidate = SimpleNamespace(finish_reason=types.FinishReason(reason))
        return SimpleNamespace(text=text, candidates=[candidate])

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate), requests=requests)


def test_reply_is_parsed():
    client = fake_client()
    assert ask_json(client, "model", "aturan", "isi", Reply) == Reply(number=4)
    [request] = client.requests
    assert (request["model"], request["contents"]) == ("model", "isi")
    settings = request["config"]
    assert settings.system_instruction == "aturan"
    assert settings.temperature == 0
    assert settings.http_options.timeout == 30_000
    assert settings.response_mime_type == "application/json"
    assert settings.response_json_schema == Reply.model_json_schema()


@pytest.mark.parametrize(
    ("client", "reason"),
    [
        (fake_client(error=errors.APIError(429, {})), "quota"),
        (fake_client(error=errors.APIError(503, {})), "unavailable"),
        (fake_client(error=httpx2.ReadTimeout("lambat")), "unavailable"),
        (fake_client(error=json.JSONDecodeError("x", "<html>", 0)), "unavailable"),
        (fake_client("bukan json"), "unavailable"),
        (fake_client('{"lain": 1}'), "unavailable"),
        (fake_client(None, "RECITATION"), "unavailable"),
    ],
)
def test_failure_has_reason(client, reason):
    with pytest.raises(GeminiFailure) as failure:
        ask_json(client, "model", "aturan", "isi", Reply)
    assert failure.value.reason == reason
    assert len(client.requests) == 1
