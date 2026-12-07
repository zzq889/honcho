from __future__ import annotations

import json
import logging
import weakref
from collections.abc import AsyncIterator
from typing import Any, cast

from openai import BadRequestError
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

from src.exceptions import ValidationException
from src.llm.backend import CompletionResult, StreamChunk, ToolCallResult
from src.llm.request_builder import (
    apply_sdk_passthroughs,
    request_timeout_from_extra_params,
    thinking_tool_choice_conflict_mode,
)
from src.llm.structured_output import (
    StructuredOutputError,
    empty_structured_output,
    note_attempt_usage,
    repair_response_model_json,
    validate_structured_output,
)

logger = logging.getLogger(__name__)
_EXTRA_BODY_THINKING_KEYS = ("reasoning", "reasoning_effort", "thinking")

# The point of this being a WeakKeyDictionary, as opposed to a regular dict, is that it
# does not hold a reference to the keyed BaseModel so that when a dynamically created
# type is no longer referenced it becomes eligible for garbage collection. This avoids a
# memory leak.
_json_object_instruction_cache: weakref.WeakKeyDictionary[
    type[BaseModel], dict[bool, str]
] = weakref.WeakKeyDictionary()


def _json_object_instruction(
    response_format: type[BaseModel], *, tools_present: bool
) -> str:
    """Schema-injection instruction for json_object mode.

    The JSON schema is static per response_format class, so cache the serialized
    instruction — the deriver would otherwise re-walk the schema + re-serialize
    it every call.

    With tools in play the wording is conditional, so the instruction doesn't
    push the model to answer before it has used them.
    """
    by_tools = _json_object_instruction_cache.setdefault(response_format, {})
    cached = by_tools.get(tools_present)
    if cached is not None:
        return cached
    # Some OpenAI-compatible providers enforce this JSON-object precondition with
    # a case-sensitive substring check, so include lowercase "json" explicitly.
    lead = (
        "If you are not calling a tool, respond with"
        if tools_present
        else "You must respond with"
    )
    instruction = (
        f"{lead} a single JSON object (json) that conforms "
        "exactly to the following JSON schema. Do not include any text, "
        "markdown, or code fences outside the JSON object.\n\nJSON schema:\n"
        f"{json.dumps(response_format.model_json_schema())}"
    )
    by_tools[tools_present] = instruction
    return instruction


def extract_openai_cache_tokens(usage: Any) -> tuple[int, int]:
    """Return cache creation/read tokens across Responses usage variants."""
    if not usage:
        return 0, 0

    cache_read = 0
    details = getattr(usage, "input_tokens_details", None)
    if details:
        cache_read = getattr(details, "cached_tokens", 0) or 0
    if cache_read == 0:
        # Retain compatibility with proxy usage objects returned through the SDK.
        details = getattr(usage, "prompt_tokens_details", None)
        if details:
            cache_read = getattr(details, "cached_tokens", 0) or 0
        cache_read = (
            cache_read
            or getattr(usage, "cache_read_input_tokens", 0)
            or getattr(usage, "cached_tokens", 0)
            or 0
        )

    cache_creation = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return cache_creation, cache_read


def extract_openai_reasoning_details(response: Any) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "reasoning":
            continue
        if hasattr(item, "model_dump"):
            dumped = item.model_dump()
            if isinstance(dumped, dict):
                details.append(cast(dict[str, Any], dumped))
        elif isinstance(item, dict):
            details.append(cast(dict[str, Any], item))
    return details


def extract_openai_reasoning_content(response: Any) -> str | None:
    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "reasoning":
            continue
        summary = getattr(item, "summary", None) or []
        for summary_part in summary:
            text = (
                summary_part.get("text")
                if isinstance(summary_part, dict)
                else getattr(summary_part, "text", None)
            )
            if isinstance(text, str) and text:
                parts.append(text)
    return "\n".join(parts) if parts else None


class OpenAIBackend:
    """OpenAI provider backend using the Responses API exclusively."""

    def __init__(self, client: Any) -> None:
        self._client: Any = client

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        thinking_budget_tokens: int | None = None,
        thinking_effort: str | None = None,
        max_output_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult:
        # Responses has no stop-sequence parameter. Keep the ProviderBackend
        # signature stable, but intentionally do not forward it.
        del stop
        effective_max_tokens = max_output_tokens or max_tokens

        params = self._build_params(
            model=model,
            messages=messages,
            max_tokens=effective_max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            thinking_effort=thinking_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            extra_params=extra_params,
        )

        structured_output_mode = self._resolve_thinking_conflict(
            params, model, extra_params, response_format
        )
        json_object_model = (
            response_format
            if isinstance(response_format, type)
            and structured_output_mode == "json_object"
            else None
        )
        if json_object_model is not None:
            params["input"] = self._convert_messages(
                self._with_json_schema_instructions(
                    messages, json_object_model, tools_present=bool(tools)
                )
            )
        if isinstance(response_format, type):
            params["text"] = {
                "format": self._responses_json_format(
                    response_format, json_object=json_object_model is not None
                )
            }
        elif response_format is not None:
            params["text"] = {"format": self._convert_response_format(response_format)}
        elif extra_params and extra_params.get("json_mode"):
            params["text"] = {"format": {"type": "json_object"}}

        try:
            response = await self._client.responses.create(**params)
        except BadRequestError:
            if isinstance(response_format, type):
                return self._structured_rejection_result(response_format, model)
            raise
        # Record provider usage before structured output parsing can raise.
        usage = getattr(response, "usage", None)
        cache_creation, cache_read = extract_openai_cache_tokens(usage)
        note_attempt_usage(
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
            cache_read=cache_read,
            cache_creation=cache_creation,
        )
        if isinstance(response_format, type):
            if self._response_has_tool_calls(response):
                return self._normalize_response(response)
            content = self._parse_or_repair_structured_content(
                response,
                response_format,
                model,
                empty_on_missing=(
                    json_object_model is not None
                    and getattr(response, "status", None) != "incomplete"
                ),
            )
            return self._normalize_response(response, content_override=content)
        return self._normalize_response(response)

    async def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        thinking_budget_tokens: int | None = None,
        thinking_effort: str | None = None,
        max_output_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        del stop
        params = self._build_params(
            model=model,
            messages=messages,
            max_tokens=max_output_tokens or max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            thinking_effort=thinking_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            extra_params=extra_params,
        )
        structured_output_mode = self._resolve_thinking_conflict(
            params, model, extra_params, response_format
        )
        json_object_model = (
            response_format
            if isinstance(response_format, type)
            and structured_output_mode == "json_object"
            else None
        )
        if json_object_model is not None:
            params["input"] = self._convert_messages(
                self._with_json_schema_instructions(
                    messages, json_object_model, tools_present=bool(tools)
                )
            )
        if isinstance(response_format, type):
            params["text"] = {
                "format": self._responses_json_format(
                    response_format, json_object=json_object_model is not None
                )
            }
        elif response_format is not None:
            params["text"] = {"format": self._convert_response_format(response_format)}
        elif extra_params and extra_params.get("json_mode"):
            params["text"] = {"format": {"type": "json_object"}}
        params["stream"] = True

        response_stream = await self._client.responses.create(**params)
        done = False
        async for event in response_stream:
            event_type = getattr(event, "type", "")
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", "")
                if delta:
                    yield StreamChunk(content=delta)
            elif event_type in {
                "response.completed",
                "response.incomplete",
                "response.failed",
            }:
                response = event.response
                normalized = self._normalize_response(response)
                yield StreamChunk(
                    is_done=True,
                    finish_reason=normalized.finish_reason,
                    output_tokens=normalized.output_tokens,
                )
                done = True
        if not done:
            # A prematurely closed event stream has no trustworthy usage/reason.
            return

    def _build_params(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        thinking_effort: str | None,
        thinking_budget_tokens: int | None,
        extra_params: dict[str, Any] | None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": model,
            "input": self._convert_messages(messages),
            "max_output_tokens": max_tokens,
            # Responses are stored by default. Honcho replays its own history, so
            # retain Chat Completions' stateless behavior and privacy posture.
            "store": False,
        }
        if temperature is not None:
            params["temperature"] = temperature
        if thinking_effort:
            params["reasoning"] = {"effort": thinking_effort}
            # With storage disabled, encrypted reasoning lets a subsequent tool
            # turn replay the provider's reasoning item without server-side state.
            params["include"] = ["reasoning.encrypted_content"]
        # Not native to Responses, but preserve the existing operator escape hatch.
        if thinking_budget_tokens is not None and thinking_budget_tokens > 0:
            params.setdefault("extra_body", {}).setdefault("reasoning", {})[
                "max_tokens"
            ] = thinking_budget_tokens
        if tools:
            params["tools"] = self._convert_tools(tools)
            converted_choice = self._convert_tool_choice(tool_choice)
            if converted_choice is not None:
                params["tool_choice"] = converted_choice
        if extra_params:
            if "top_p" in extra_params:
                params["top_p"] = extra_params["top_p"]
            if extra_params.get("verbosity"):
                params["text"] = {"verbosity": extra_params["verbosity"]}
            apply_sdk_passthroughs(params, extra_params)

        timeout = request_timeout_from_extra_params(extra_params)
        if timeout is not None:
            params["timeout"] = timeout
        return params

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert existing Chat-Completions-shaped history into Response input."""
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "tool":
                converted.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": str(message.get("content", "")),
                    }
                )
                continue
            if role == "assistant":
                for detail in message.get("reasoning_details") or []:
                    if isinstance(detail, dict) and detail.get("type") == "reasoning":
                        # The SDK's response model includes ``status`` and its
                        # input TypedDict currently advertises it too, but the
                        # live Responses endpoint rejects replayed reasoning
                        # items containing that output-only field.
                        converted.append(
                            {
                                key: value
                                for key, value in detail.items()
                                if key != "status"
                            }
                        )
                content = message.get("content")
                if content not in (None, ""):
                    converted.append({"role": "assistant", "content": content})
                for tool_call in message.get("tool_calls") or []:
                    function = tool_call.get("function", {})
                    converted.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call["id"],
                            "name": function.get("name", ""),
                            "arguments": function.get("arguments", ""),
                        }
                    )
                if content in (None, "") and not message.get("tool_calls"):
                    converted.append({"role": "assistant", "content": content or ""})
                continue
            converted.append(
                {
                    key: value
                    for key, value in message.items()
                    if key in {"role", "content"}
                }
            )
        return converted

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            if tool.get("type") == "function" and "function" in tool:
                function = tool["function"]
                item = {
                    "type": "function",
                    "name": function["name"],
                    "parameters": function.get("parameters", {}),
                }
                if function.get("description") is not None:
                    item["description"] = function["description"]
                if function.get("strict") is not None:
                    item["strict"] = function["strict"]
                converted.append(item)
            else:
                item = {
                    "type": "function",
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool["input_schema"],
                }
                if tool.get("strict") is not None:
                    item["strict"] = tool["strict"]
                converted.append(item)
        return converted

    @staticmethod
    def _convert_tool_choice(
        tool_choice: str | dict[str, Any] | None,
    ) -> str | dict[str, Any] | None:
        if tool_choice is None:
            return None
        if isinstance(tool_choice, dict):
            if "name" in tool_choice:
                return {"type": "function", "name": tool_choice["name"]}
            function = tool_choice.get("function")
            if isinstance(function, dict) and "name" in function:
                return {"type": "function", "name": function["name"]}
            return tool_choice
        if tool_choice in {"any", "required"}:
            return "required"
        if tool_choice in {"auto", "none"}:
            return tool_choice
        return {"type": "function", "name": tool_choice}

    @staticmethod
    def _responses_json_format(
        response_format: type[BaseModel], *, json_object: bool = False
    ) -> dict[str, Any]:
        if json_object:
            return {"type": "json_object"}
        return {
            "type": "json_schema",
            "name": response_format.__name__,
            "schema": to_strict_json_schema(response_format),
            "strict": True,
        }

    @staticmethod
    def _convert_response_format(response_format: dict[str, Any]) -> dict[str, Any]:
        if response_format.get("type") != "json_schema":
            return dict(response_format)
        schema = response_format.get("json_schema", {})
        return {
            "type": "json_schema",
            "name": schema.get("name", "response"),
            "schema": schema.get("schema", {}),
            **({"strict": schema["strict"]} if "strict" in schema else {}),
            **(
                {"description": schema["description"]}
                if "description" in schema
                else {}
            ),
        }

    def _normalize_response(
        self, response: Any, *, content_override: Any | None = None
    ) -> CompletionResult:
        usage = getattr(response, "usage", None)
        tool_calls: list[ToolCallResult] = []
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) != "function_call":
                continue
            tool_input: dict[str, Any] = {}
            arguments = getattr(item, "arguments", "")
            if arguments:
                try:
                    parsed = json.loads(arguments)
                    if isinstance(parsed, dict):
                        tool_input = parsed
                except (json.JSONDecodeError, TypeError) as exc:
                    logger.warning(
                        "Malformed tool arguments for %s (id=%s): %s",
                        getattr(item, "name", ""),
                        getattr(item, "call_id", ""),
                        exc.__class__.__name__,
                    )
            tool_calls.append(
                ToolCallResult(
                    id=getattr(item, "call_id", ""),
                    name=getattr(item, "name", ""),
                    input=tool_input,
                )
            )

        cache_creation, cache_read = extract_openai_cache_tokens(usage)
        return CompletionResult(
            content=(
                content_override
                if content_override is not None
                else self._response_text(response)
            ),
            input_tokens=(getattr(usage, "input_tokens", 0) or 0) if usage else 0,
            output_tokens=(getattr(usage, "output_tokens", 0) or 0) if usage else 0,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
            finish_reason=self._finish_reason(response, bool(tool_calls)),
            tool_calls=tool_calls,
            thinking_content=extract_openai_reasoning_content(response),
            reasoning_details=extract_openai_reasoning_details(response),
            raw_response=response,
        )

    @staticmethod
    def _response_text(response: Any) -> str:
        text = getattr(response, "output_text", None)
        if isinstance(text, str) and text:
            return text
        refusal_parts: list[str] = []
        text_parts: list[str] = []
        for item in getattr(response, "output", None) or []:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", None) or []:
                part_type = getattr(part, "type", None)
                value = getattr(part, "text", None)
                if part_type == "output_text" and isinstance(value, str):
                    text_parts.append(value)
                refusal = getattr(part, "refusal", None)
                if part_type == "refusal" and isinstance(refusal, str):
                    refusal_parts.append(refusal)
        return "".join(text_parts) or "\n".join(refusal_parts)

    @staticmethod
    def _response_has_tool_calls(response: Any) -> bool:
        return any(
            getattr(item, "type", None) == "function_call"
            for item in (getattr(response, "output", None) or [])
        )

    @staticmethod
    def _finish_reason(response: Any, has_tool_calls: bool = False) -> str:
        if has_tool_calls:
            return "tool_calls"
        status = getattr(response, "status", None)
        if status == "incomplete":
            reason = getattr(
                getattr(response, "incomplete_details", None), "reason", None
            )
            if reason == "max_output_tokens":
                return "length"
            return reason or "incomplete"
        if status == "failed":
            return "error"
        return "stop"

    @staticmethod
    def _structured_output_mode(extra_params: dict[str, Any] | None) -> str | None:
        return extra_params.get("structured_output_mode") if extra_params else None

    @classmethod
    def _resolve_thinking_conflict(
        cls,
        params: dict[str, Any],
        model: str,
        extra_params: dict[str, Any] | None,
        response_format: type[BaseModel] | dict[str, Any] | None,
    ) -> str | None:
        """Apply provider_params.thinking_tool_choice_conflict to an OpenAI request.

        Anthropic rejects extended thinking alongside a forced tool choice. On
        this transport that conflict reaches Anthropic through an
        OpenAI-compatible proxy, which may implement a json_schema
        response_format as a tool it forces the model to call, so a schema
        request conflicts with thinking too. A proxy that resolves this by
        leaving the schema tool optional lets the model answer in prose.

        Only acts when the operator sets the mode: OpenAI's own reasoning
        models accept reasoning_effort with forced tools and json_schema, so
        there is no default here, unlike the Anthropic backend's "throw".
        Strips thinking from ``params`` in place for override_thinking and
        relaxes a forced tool choice for override_tool.

        Returns:
            The structured output mode the caller should use: "json_object"
            when override_tool moves a schema into the prompt so thinking can
            stay, otherwise the configured mode.
        """
        configured_mode = cls._structured_output_mode(extra_params)
        if not (extra_params or {}).get(
            "thinking_tool_choice_conflict"
        ) or not cls._thinking_requested(params):
            return configured_mode

        tool_choice = params.get("tool_choice")
        forced_tool = tool_choice == "required" or (
            isinstance(tool_choice, dict)
            and cast(dict[str, Any], tool_choice).get("type") == "function"
        )
        schema_requested = (
            isinstance(response_format, type) and configured_mode != "json_object"
        )
        if not (forced_tool or schema_requested):
            return configured_mode

        mode = thinking_tool_choice_conflict_mode(extra_params, None)
        if mode is None:
            return configured_mode

        conflict = f"model {model}: "
        conflict += (
            f"tool_choice {tool_choice} forces tool use"
            if forced_tool
            else "a json_schema response_format is a forced tool call behind proxies"
        )
        conflict += ", which Anthropic does not allow alongside extended thinking"
        if mode == "throw":
            raise ValidationException(f"Cannot send request to {conflict}")
        if mode == "override_tool":
            if forced_tool:
                logger.debug("Relaxing tool_choice to auto for %s", conflict)
                params["tool_choice"] = "auto"
            if schema_requested:
                logger.debug("Requesting the schema as json_object for %s", conflict)
                return "json_object"
            return configured_mode

        logger.debug("Dropping extended thinking for %s", conflict)
        params.pop("reasoning", None)
        params.pop("include", None)
        extra_body = params.get("extra_body")
        if isinstance(extra_body, dict):
            remaining = {
                key: value
                for key, value in cast(dict[str, Any], extra_body).items()
                if key not in _EXTRA_BODY_THINKING_KEYS
            }
            if remaining:
                params["extra_body"] = remaining
            else:
                params.pop("extra_body")
        return configured_mode

    @staticmethod
    def _thinking_requested(params: dict[str, Any]) -> bool:
        """Whether the request asks for thinking: reasoning_effort (top level
        or in extra_body, which the SDK merges into the body), the budget
        Honcho injects as extra_body.reasoning, or an operator-supplied
        extra_body.thinking. Explicitly disabled shapes don't count."""
        if params.get("reasoning", {}).get("effort") not in (None, "none"):
            return True
        extra_body = params.get("extra_body")
        if not isinstance(extra_body, dict):
            return False
        body = cast(dict[str, Any], extra_body)
        if body.get("reasoning_effort") not in (None, "none"):
            return True
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict):
            reasoning_dict = cast(dict[str, Any], reasoning)
            if reasoning_dict.get("enabled") is not False and (
                reasoning_dict.get("effort") != "none"
            ):
                return True
        thinking = body.get("thinking")
        if isinstance(thinking, dict):
            return cast(dict[str, Any], thinking).get("type") != "disabled"
        return False

    @staticmethod
    def _with_json_schema_instructions(
        messages: list[dict[str, Any]],
        response_format: type[BaseModel],
        *,
        tools_present: bool = False,
    ) -> list[dict[str, Any]]:
        instruction = _json_object_instruction(
            response_format, tools_present=tools_present
        )
        new_messages = [dict(message) for message in messages]
        first = new_messages[0] if new_messages else None
        if (
            first
            and first.get("role") == "system"
            and isinstance(first.get("content"), str)
        ):
            first["content"] = f"{first['content']}\n\n{instruction}".strip()
        else:
            new_messages.insert(0, {"role": "system", "content": instruction})
        return new_messages

    @classmethod
    def _parse_or_repair_structured_content(
        cls,
        response: Any,
        response_format: type[BaseModel],
        model: str,
        *,
        empty_on_missing: bool,
    ) -> BaseModel | str:
        raw_content = cls._response_text(response)
        if raw_content:
            try:
                return validate_structured_output(raw_content, response_format)
            except (json.JSONDecodeError, StructuredOutputError, ValidationError):
                return repair_response_model_json(raw_content, response_format, model)
        if not empty_on_missing:
            raise StructuredOutputError("No parsed content in structured response")
        try:
            return empty_structured_output(response_format)
        except ValidationError:
            return ""

    @staticmethod
    def _structured_rejection_result(
        response_format: type[BaseModel], model: str
    ) -> CompletionResult:
        logger.warning(
            "Structured output via json_schema rejected by model %s; set "
            "structured_output_mode=json_object if needed.",
            model,
        )
        try:
            content: Any = empty_structured_output(response_format)
        except ValidationError:
            content = ""
        return CompletionResult(content=content)
