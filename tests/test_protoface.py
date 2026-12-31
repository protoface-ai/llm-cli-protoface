import json

import llm
import pytest
from click.testing import CliRunner
from llm.cli import cli
from llm_protoface import BASE_URL, MODELS


@pytest.fixture(autouse=True)
def isolated_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    monkeypatch.delenv("PROTOFACE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def completion(model, content="Hello"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


@pytest.mark.parametrize("model_name,alias", MODELS)
def test_sync_request_preserves_model_id_and_key(
    httpx2_mock, monkeypatch, model_name, alias
):
    monkeypatch.setenv("PROTOFACE_API_KEY", "protoface-test-key")
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions", json=completion(model_name)
    )
    response = llm.get_model(alias).prompt("Hello", stream=False, max_tokens=8)
    assert response.text() == "Hello"
    request = httpx2_mock.get_request()
    assert request.headers["authorization"] == "Bearer protoface-test-key"
    assert json.loads(request.content)["model"] == model_name
    assert response.usage().input == 3


@pytest.mark.parametrize("model_name,alias", MODELS)
async def test_async_request(httpx2_mock, model_name, alias):
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions", json=completion(model_name)
    )
    response = llm.get_async_model(alias).prompt(
        "Hello", stream=False, key="explicit-test-key", max_tokens=8
    )
    assert await response.text() == "Hello"
    request = httpx2_mock.get_request()
    assert request.headers["authorization"] == "Bearer explicit-test-key"
    assert json.loads(request.content)["model"] == model_name


def test_cli_lists_all_models():
    result = CliRunner().invoke(cli, ["models", "list"])
    assert result.exit_code == 0
    for model_name, alias in MODELS:
        assert model_name in result.output
        assert alias in result.output


def test_stored_protoface_key(httpx2_mock, tmp_path):
    (tmp_path / "keys.json").write_text(
        json.dumps({"protoface": "stored-protoface-key"})
    )
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions", json=completion(MODELS[0][0])
    )
    assert (
        llm.get_model("protoface-deepseek").prompt("Hello", stream=False).text()
        == "Hello"
    )
    assert (
        httpx2_mock.get_request().headers["authorization"]
        == "Bearer stored-protoface-key"
    )


def test_openai_key_does_not_substitute_for_protoface(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    (tmp_path / "keys.json").write_text(json.dumps({"openai": "stored-unrelated-key"}))
    with pytest.raises(llm.NeedsKeyException, match="protoface"):
        llm.get_model("protoface-deepseek").prompt("Hello", stream=False).text()


def streaming_body(model_name):
    chunks = [
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hel"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [
                {"index": 0, "delta": {"content": "lo"}, "finish_reason": None}
            ],
        },
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    return (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )


def test_streaming(httpx2_mock):
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions",
        text=streaming_body(MODELS[0][0]),
        headers={"Content-Type": "text/event-stream"},
    )
    response = llm.get_model("protoface-deepseek").prompt(
        "Hello", key="test-key", stream=True
    )
    assert response.text() == "Hello"
    assert json.loads(httpx2_mock.get_request().content)["stream"] is True


async def test_async_streaming(httpx2_mock):
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions",
        text=streaming_body(MODELS[0][0]),
        headers={"Content-Type": "text/event-stream"},
    )
    response = llm.get_async_model("protoface-deepseek").prompt(
        "Hello", key="test-key", stream=True
    )
    assert await response.text() == "Hello"


def test_tool_call_round_trip(httpx2_mock):
    def get_temperature(city: str) -> str:
        """Get the temperature in a city."""
        return f"18 C in {city}"

    first = completion(MODELS[0][0], None)
    first["choices"][0]["message"]["tool_calls"] = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "get_temperature", "arguments": '{"city":"London"}'},
        }
    ]
    first["choices"][0]["finish_reason"] = "tool_calls"
    httpx2_mock.add_response(url=f"{BASE_URL}/chat/completions", json=first)
    httpx2_mock.add_response(
        url=f"{BASE_URL}/chat/completions",
        json=completion(MODELS[0][0], "18 C in London"),
    )
    chain = llm.get_model("protoface-deepseek").chain(
        "What is the temperature in London?",
        tools=[get_temperature],
        key="test-key",
        stream=False,
    )
    assert chain.text() == "18 C in London"
    requests = httpx2_mock.get_requests()
    assert len(requests) == 2
    second_body = json.loads(requests[1].content)
    assert any(
        m.get("role") == "tool" and "18 C in London" in m.get("content", "")
        for m in second_body["messages"]
    )
