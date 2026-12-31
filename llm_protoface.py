"""Protoface's OpenAI-compatible models for LLM."""

import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

BASE_URL = "https://llm.protoface.com/v1"
MODELS = (
    ("deepseek/deepseek-v4.1-flash-1214", "protoface-deepseek"),
    ("moonshotai/kimi-k3.1-pro", "protoface-kimi"),
    ("z-ai/glm-5.3", "protoface-glm"),
    ("z-ai/glm-5.3-flash", "protoface-glm-flash"),
)


class ProtofaceChat(Chat):
    needs_key = "protoface"
    key_env_var = "PROTOFACE_API_KEY"

    def __str__(self):
        return f"Protoface: {self.model_name}"


class ProtofaceAsyncChat(AsyncChat):
    needs_key = "protoface"
    key_env_var = "PROTOFACE_API_KEY"

    def __str__(self):
        return f"Protoface: {self.model_name}"


@llm.hookimpl
def register_models(register):
    for model_name, alias in MODELS:
        kwargs = {
            "model_id": f"protoface/{model_name}",
            "model_name": model_name,
            "api_base": BASE_URL,
            "supports_tools": True,
        }
        register(
            ProtofaceChat(**kwargs),
            ProtofaceAsyncChat(**kwargs),
            aliases=(alias,),
        )
