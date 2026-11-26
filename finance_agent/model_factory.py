import hashlib
import json
import os
from collections.abc import Sequence
from copy import deepcopy
from typing import Any, cast

from model_library.base import InputItem, LLM, LLMConfig, ToolDefinition
from model_library.providers.openai import OpenAIModel
from pydantic import BaseModel, SecretStr


def _has_non_string_keys(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            not isinstance(key, str) or _has_non_string_keys(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_non_string_keys(item) for item in value)
    return False


def validate_extra_body(
    extra_body: object,
    *,
    model_name: str | None = None,
    reasoning_effort: str | bool | None = None,
) -> dict[str, Any]:
    """Validate proxy request fields and return an independent copy."""
    if extra_body is None:
        return {}
    if not isinstance(extra_body, dict):
        raise ValueError("extra_body must be a JSON object")
    try:
        json.dumps(extra_body, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("extra_body must contain JSON-compatible values") from exc
    if _has_non_string_keys(extra_body):
        raise ValueError("extra_body JSON object keys must be strings")
    if reasoning_effort is not None and "reasoning_effort" in extra_body:
        raise ValueError(
            "reasoning_effort must be set either in LLMConfig or extra_body, not both"
        )
    return deepcopy(cast(dict[str, Any], extra_body))


def _merge_extra_body(
    defaults: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in overrides.items():
        previous = merged.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            merged[key] = _merge_extra_body(previous, value)
        else:
            merged[key] = deepcopy(value)
    return merged


class _ProxyOpenAIModel(OpenAIModel):
    """Keep backend-specific request defaults local to this proxy model."""

    def __init__(
        self,
        model_name: str,
        provider: str,
        *,
        config: LLMConfig,
        extra_body: dict[str, Any],
    ):
        self._extra_body_defaults = deepcopy(extra_body)
        super().__init__(
            model_name=model_name,
            provider=provider,
            config=config,
            use_completions=True,
        )

    async def build_body(
        self,
        input: Sequence[InputItem],
        *,
        tools: list[ToolDefinition],
        output_schema: dict[str, Any] | type[BaseModel] | None = None,
        **kwargs: object,
    ) -> dict[str, Any]:
        per_call = validate_extra_body(kwargs.pop("extra_body", None))
        # Explicit query arguments take priority over stored request defaults.
        # Per-query extra_body is merged last, matching the OpenAI SDK.
        defaults = {
            key: deepcopy(value)
            for key, value in self._extra_body_defaults.items()
            if key not in kwargs
        }
        body = await super().build_body(
            input, tools=tools, output_schema=output_schema, **kwargs
        )
        sdk_fields = validate_extra_body(body.get("extra_body"))
        configured = _merge_extra_body(sdk_fields, defaults)
        body["extra_body"] = _merge_extra_body(configured, per_call)
        return body


def _normalize_base_url(base_url: str) -> str:
    """Accept either an API base URL or a full chat-completions URL."""
    normalized = base_url.rstrip("/")
    suffix = "/chat/completions"
    if normalized.endswith(suffix):
        normalized = normalized[: -len(suffix)]
    return normalized + "/"


def get_model(
    model_name: str,
    config: LLMConfig,
    *,
    extra_body: dict[str, Any] | None = None,
) -> LLM:
    """Send the model name unchanged to the shared OpenAI-compatible endpoint."""
    extra_body = validate_extra_body(
        extra_body, model_name=model_name, reasoning_effort=config.reasoning_effort
    )
    base_url = (os.getenv("AGENT_BASE_URL") or "").strip()
    api_key = (os.getenv("AGENT_API_KEY") or "").strip()

    missing = []
    if not base_url:
        missing.append("AGENT_BASE_URL")
    if not api_key:
        missing.append("AGENT_API_KEY")
    if missing:
        raise ValueError(
            f"Missing required environment variables for model '{model_name}': "
            f"{', '.join(missing)}"
        )

    normalized_base_url = _normalize_base_url(base_url)
    proxy_config = config.model_copy(
        update={
            "custom_endpoint": normalized_base_url,
            "custom_api_key": SecretStr(api_key),
            "supports_tools": True,
            "supports_output_schema": False,
        }
    )

    endpoint_id = hashlib.sha256(normalized_base_url.encode()).hexdigest()[:12]
    # Keep clients for different proxy endpoints isolated even when they
    # happen to use the same API key.
    provider = f"agent_proxy_{endpoint_id}"
    if extra_body:
        model = _ProxyOpenAIModel(
            model_name=model_name,
            provider=provider,
            config=proxy_config,
            extra_body=extra_body,
        )
    else:
        model = OpenAIModel(
            model_name=model_name,
            provider=provider,
            config=proxy_config,
            use_completions=True,
        )
    model.instance_logger.info(
        "Using AGENT_BASE_URL and AGENT_API_KEY; API model from --model"
    )
    return model
