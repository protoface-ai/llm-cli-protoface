# llm-protoface

Use [Protoface](https://protoface.com)'s DeepSeek V4.1 Flash, Kimi, and GLM APIs with [LLM](https://llm.datasette.io/).
The plugin provides named models, streaming, asynchronous prompts, and tool calls
through the Protoface Chat Completions API.

## Installation

Install the release wheel with LLM:

```sh
llm install llm_protoface-0.1.0-py3-none-any.whl
```

For a local checkout:

```sh
llm install .
```

## Setup

Create a Protoface account, add credits, and create an API key. Store it with LLM:

```sh
llm keys set protoface
```

You can also set the `PROTOFACE_API_KEY` environment variable. The plugin uses a
separate Protoface key and the `https://llm.protoface.com/v1` endpoint.

## Usage

```sh
llm -m protoface-deepseek "Explain how to avoid a race condition in a task queue."
llm -m protoface-kimi "Review this function for edge cases." < example.py
llm models list
```

| Alias | API model ID |
| --- | --- |
| `protoface-deepseek` | `deepseek/deepseek-v4.1-flash-1214` |
| `protoface-kimi` | `moonshotai/kimi-k3.1-pro` |
| `protoface-glm` | `z-ai/glm-5.3` |
| `protoface-glm-flash` | `z-ai/glm-5.3-flash` |

Full LLM model identifiers prefix the API ID with `protoface/`. For example,
`protoface/deepseek/deepseek-v4.1-flash-1214` selects the same model as
`protoface-deepseek`.

```python
import llm

model = llm.get_model("protoface-deepseek")
response = model.prompt("Give a short explanation of optimistic locking.")
print(response.text())
```

```python
import asyncio
import llm


async def main():
    model = llm.get_async_model("protoface-deepseek")
    response = model.prompt("Give a short explanation of optimistic locking.")
    print(await response.text())


asyncio.run(main())
```

See the [Protoface LLM API guide](https://docs.protoface.com/guides/llm-inference)
for account setup, current pricing, and API details.

## Development

```sh
python -m pip install -e '.[test]'
pytest
```

