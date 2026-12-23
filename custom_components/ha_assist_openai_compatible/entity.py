"""Base entity for an OpenAI-shaped endpoint."""

import base64
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
import json
from mimetypes import guess_file_type
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

import openai
from openai._streaming import AsyncStream
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    Response,
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseIncompleteEvent,
    ResponseInputFileParam,
    ResponseInputImageParam,
    ResponseInputMessageContentListParam,
    ResponseInputParam,
    ResponseInputTextParam,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseReasoningItem,
    ResponseReasoningItemParam,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseStreamEvent,
    ResponseTextDeltaEvent,
    ResponseUsage,
    ToolChoiceTypesParam,
    ToolParam,
)
from openai.types.responses.response_create_params import (
    Reasoning,
    ResponseCreateParamsStreaming,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
)
from openai.types.responses.response_input_param import (
    FunctionCallOutput,
    ImageGenerationCall as ImageGenerationCallParam,
    ResponseInputItemParam,
)
from openai.types.responses.response_output_item import ImageGenerationCall
from openai.types.responses.tool_param import ImageGeneration
from probatio import to_openapi
import voluptuous as vol

from homeassistant.components import ai_task, conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    floor_registry as fr,
    llm,
    template,
)
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.json import json_dumps
from homeassistant.util import slugify
from homeassistant.util.hass_dict import HassKey

from .const import (
    DEFAULT_REASONING_EFFORT,
    CONF_API_DIALECT,
    CONF_CHAT_MODEL,
    CONF_INCLUDE_PRIOR_THINKING,
    CONF_MAX_HISTORY_ROUNDS,
    EVENT_GENERATION_COMPLETE,
    DIALECT_CHAT,
    DIALECT_RESPONSES,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONTENT_INJECTION_GUARD,
    DEFAULT_CONTEXT_INJECTION_TEMPLATE,
    CONF_CUSTOM_HEADERS,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_CALLS,
    DEFAULT_MAX_TOOL_CALLS,
    CONF_PASS_SESSION_ID,
    CONF_REASONING_EFFORT,
    CONF_REASONING_ONLY_FIRST,
    CONF_REQUEST_PARAMETERS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    TOOL_NAME_STOP_TALKING,
    TOOL_NAME_FOLLOW_UP,
    WEB_TOOL_NAMES,
    CONF_ENABLE_SILENT_RESPONSES,
    CONF_ENABLE_FOLLOW_UP,
    DOMAIN,
    LOGGER,
    RECOMMENDED_MAX_TOKENS,
    expose_session_enabled,
)
from .tools import FollowUpTool, StopTalkingTool
from .tools.web import build_web_tools
from .headers_util import render_merged_headers
from .yaml_util import parse_mapping

if TYPE_CHECKING:
    from . import OpenAIConfigEntry


# assist_pipeline's live-run registry is keyed by the core component's DOMAIN.
# Referenced by key rather than import: pulling that component in at module
# level drags supervisor plumbing into every import of this integration, and
# the registry is runtime internals, not API -- the lookup fails open.
_PIPELINE_REGISTRY_KEY: HassKey[Any] = HassKey("assist_pipeline")

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = DEFAULT_MAX_TOOL_CALLS

# Same tuple HA core's ChatLog.continue_conversation uses: an answer ending
# with one of these keeps the mic open through core's own heuristic, so a
# follow_up call on top of it is redundant. Kept in sync deliberately.
QUESTION_SUFFIXES = ("?", ";", "？")


def _adjust_schema(schema: dict[str, Any]) -> None:
    """Adjust the output schema to be compatible with OpenAI API."""
    if schema["type"] == "object":
        # Strict mode is requested on the response format, not here: `strict` is
        # not a JSON Schema keyword, and Anthropic (e.g. via LiteLLM) rejects it.
        schema.setdefault("additionalProperties", False)
        if "properties" not in schema:
            return

        if "required" not in schema:
            schema["required"] = []

        # Ensure all properties are required
        for prop, prop_info in schema["properties"].items():
            _adjust_schema(prop_info)
            if prop not in schema["required"]:
                prop_info["type"] = [prop_info["type"], "null"]
                schema["required"].append(prop)

    elif schema["type"] == "array":
        if "items" not in schema:
            return

        _adjust_schema(schema["items"])


def _format_structured_output(
    schema: vol.Schema, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """Format the schema to be compatible with OpenAI API."""
    result: dict[str, Any] = to_openapi(
        schema,
        custom_serializer=(
            llm_api.custom_serializer if llm_api else llm.selector_serializer
        ),
    )

    _adjust_schema(result)

    return result


# Names this harness executes itself: the voice-control tools and the
# profile's web tools. Marking them external is what keeps core's ChatLog
# from trying llm_api.async_call_tool on tools that were never registered.
_EXTERNAL_TOOL_NAMES = WEB_TOOL_NAMES | {
    TOOL_NAME_STOP_TALKING,
    TOOL_NAME_FOLLOW_UP,
}


def _format_tool(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> FunctionToolParam:
    """Format tool specification."""
    unsupported_keys = {"oneOf", "anyOf", "allOf", "enum", "not"}
    schema = to_openapi(tool.parameters, custom_serializer=custom_serializer)
    if unsupported_keys.intersection(schema):
        schema = {k: v for k, v in schema.items() if k not in unsupported_keys}

    return FunctionToolParam(
        type="function",
        name=tool.name,
        parameters=schema,
        description=tool.description,
        strict=False,
    )


def _convert_content_to_param(
    chat_content: Iterable[conversation.Content],
) -> ResponseInputParam:
    """Convert any native chat message for this agent to the native format."""
    messages: ResponseInputParam = []
    reasoning_summary: list[str] = []

    for content in chat_content:
        if isinstance(content, conversation.ToolResultContent):
            messages.append(
                FunctionCallOutput(
                    type="function_call_output",
                    call_id=content.tool_call_id,
                    output=json_dumps(content.result.data),
                )
            )
            continue

        if content.content:
            # Roles pass through unchanged: the SDK accepts system as an input
            # item role and engines render it as their top-authority channel.
            role: Literal["user", "assistant", "system", "developer"] = content.role
            messages.append(
                EasyInputMessageParam(
                    type="message", role=role, content=content.content
                )
            )

        if isinstance(content, conversation.AssistantContent):
            if content.tool_calls:
                for tool_call in content.tool_calls:
                    messages.append(
                        ResponseFunctionToolCallParam(
                            type="function_call",
                            name=tool_call.tool_name,
                            arguments=json_dumps(tool_call.tool_args),
                            call_id=tool_call.id,
                        )
                    )

            if content.thinking_content:
                reasoning_summary.append(content.thinking_content)

            if isinstance(content.native, ResponseReasoningItem):
                messages.append(
                    ResponseReasoningItemParam(
                        type="reasoning",
                        id=content.native.id,
                        summary=(
                            [
                                {
                                    "type": "summary_text",
                                    "text": summary,
                                }
                                for summary in reasoning_summary
                            ]
                            if content.thinking_content
                            else []
                        ),
                        encrypted_content=content.native.encrypted_content,
                    )
                )
                reasoning_summary = []
            elif isinstance(content.native, ImageGenerationCall):
                messages.append(
                    cast(ImageGenerationCallParam, content.native.to_dict())
                )

    return messages


def _raise_incomplete(response: Response) -> NoReturn:
    """Raise for a response that stopped before it was finished."""
    if response.incomplete_details and response.incomplete_details.reason:
        reason: str = response.incomplete_details.reason
    else:
        reason = "unknown reason"

    if reason == "max_output_tokens":
        reason = "max output tokens reached"
    elif reason == "content_filter":
        reason = "content filter triggered"

    raise HomeAssistantError(f"Endpoint response incomplete: {reason}")


async def _transform_stream(  # noqa: C901 - This is complex, but better to have it in one place
    chat_log: conversation.ChatLog,
    stream: AsyncStream[ResponseStreamEvent],
) -> AsyncGenerator[
    conversation.AssistantContentDeltaDict | conversation.ToolResultContentDeltaDict
]:
    """Transform an OpenAI-shaped delta stream into HA format."""
    last_summary_index = None
    last_role: Literal["assistant", "tool_result"] | None = None

    async for event in stream:
        LOGGER.debug("Received event: %s", event)

        if isinstance(event, ResponseOutputItemAddedEvent):
            if isinstance(event.item, ResponseFunctionToolCall):
                # OpenAI has tool calls as individual events
                # while HA puts tool calls inside the assistant message.
                # We turn them into individual assistant content for HA
                # to ensure that tools are called as soon as possible.
                yield {"role": "assistant"}
                last_role = "assistant"
                last_summary_index = None
                current_tool_call = event.item
            elif (
                isinstance(event.item, ResponseOutputMessage)
                or (
                    isinstance(event.item, ResponseReasoningItem)
                    and last_summary_index is not None
                )  # Subsequent ResponseReasoningItem
                or last_role != "assistant"
            ):
                yield {"role": "assistant"}
                last_role = "assistant"
                last_summary_index = None
        elif isinstance(event, ResponseOutputItemDoneEvent):
            if isinstance(event.item, ResponseReasoningItem):
                yield {
                    "native": ResponseReasoningItem(
                        type="reasoning",
                        id=event.item.id,
                        summary=[],  # Remove summaries
                        encrypted_content=event.item.encrypted_content,
                    )
                }
                last_summary_index = len(event.item.summary) - 1
            elif isinstance(event.item, ImageGenerationCall):
                if last_summary_index is not None:
                    yield {"role": "assistant"}
                    last_role = "assistant"
                    last_summary_index = None
                yield {"native": event.item}
                last_summary_index = -1  # Trigger new assistant message on next turn
        elif isinstance(event, ResponseTextDeltaEvent):
            data = event.delta
            if data:
                yield {"content": data}
        elif isinstance(event, ResponseReasoningSummaryTextDeltaEvent):
            # Servers can output several reasoning summaries
            # in a single ResponseReasoningItem. We split them as separate
            # AssistantContent messages. Only last of them will have
            # the reasoning `native` field set.
            if (
                last_summary_index is not None
                and event.summary_index != last_summary_index
            ):
                yield {"role": "assistant"}
                last_role = "assistant"
            last_summary_index = event.summary_index
            yield {"thinking_content": event.delta}
        elif isinstance(event, ResponseFunctionCallArgumentsDeltaEvent):
            current_tool_call.arguments += event.delta
        elif isinstance(event, ResponseFunctionCallArgumentsDoneEvent):
            current_tool_call.status = "completed"
            # The internal voice tools (stop_talking, follow_up) are handled
            # by the conversation entity after the stream and are never
            # registered in HA's global API registry. Marking them external
            # keeps core's ChatLog from trying to execute them through
            # llm_api.async_call_tool, which fails with
            # 'Tool "stop_talking" not found' and records an error result.
            yield {
                "tool_calls": [
                    llm.ToolInput(
                        id=current_tool_call.call_id,
                        tool_name=current_tool_call.name,
                        tool_args=json.loads(current_tool_call.arguments),
                        external=current_tool_call.name in _EXTERNAL_TOOL_NAMES,
                    )
                ]
            }
        elif isinstance(event, ResponseCompletedEvent):
            if event.response.usage is not None:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": event.response.usage.input_tokens,
                            "output_tokens": event.response.usage.output_tokens,
                        }
                    }
                )
            # LiteLLM's Responses bridge (non-OpenAI models) reports a cut-off
            # reply as response.completed with status "incomplete" and no
            # incomplete_details, not as a response.incomplete event.
            if event.response.status == "incomplete":
                _raise_incomplete(event.response)
        elif isinstance(event, ResponseIncompleteEvent):
            if event.response.usage is not None:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": event.response.usage.input_tokens,
                            "output_tokens": event.response.usage.output_tokens,
                        }
                    }
                )
            _raise_incomplete(event.response)
        elif isinstance(event, ResponseFailedEvent):
            if event.response.usage is not None:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": event.response.usage.input_tokens,
                            "output_tokens": event.response.usage.output_tokens,
                        }
                    }
                )
            reason: str = "unknown reason"
            if event.response.error is not None:
                reason = event.response.error.message
            raise HomeAssistantError(f"Endpoint response failed: {reason}")
        elif isinstance(event, ResponseErrorEvent):
            raise HomeAssistantError(f"Endpoint response error: {event.message}")


# ---------------------------------------------------------------------------
# Chat Completions dialect.
#
# A per-profile alternative for endpoints that serve /v1/chat/completions but
# not /v1/responses (llama.cpp-class servers, older vLLM). The whole rest of
# this module speaks the Responses shape, so the dialect is implemented here
# as a translation layer: request args are converted down, and the chat chunk
# stream is re-synthesized into Responses-shaped events so `_transform_stream`
# and the tool loop below it stay dialect-agnostic.
# ---------------------------------------------------------------------------


def _chat_messages_from_input(
    items: ResponseInputParam | str, *, include_reasoning: bool = True
) -> list[dict[str, Any]]:
    """Convert Responses input items into Chat Completions messages."""
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    messages: list[dict[str, Any]] = []

    def last_assistant_with_tool_calls() -> dict[str, Any] | None:
        if messages and messages[-1]["role"] == "assistant" and "tool_calls" in messages[-1]:
            return messages[-1]
        return None

    for item in items:
        item_type = item.get("type")
        if item_type == "message":
            message = cast(EasyInputMessageParam, item)
            # Chat Completions has no `developer` role; it is the same
            # top-authority channel as `system` there.
            role = "system" if message["role"] == "developer" else message["role"]
            content: Any = message["content"]
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for part in content:
                    if part["type"] == "input_text":
                        parts.append({"type": "text", "text": part["text"]})
                    elif part["type"] == "input_image":
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": part["image_url"]},
                            }
                        )
                    elif part["type"] == "input_file":
                        file_item = cast(ResponseInputFileParam, part)
                        parts.append(
                            {
                                "type": "file",
                                "file": {
                                    "filename": file_item["filename"],
                                    "file_data": file_item["file_data"],
                                },
                            }
                        )
                content = parts
            messages.append({"role": role, "content": content})
        elif item_type == "function_call":
            call = cast(ResponseFunctionToolCallParam, item)
            assistant = last_assistant_with_tool_calls()
            entry = {
                "id": call["call_id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            if assistant is None:
                messages.append(
                    {"role": "assistant", "content": None, "tool_calls": [entry]}
                )
            else:
                assistant["tool_calls"].append(entry)
        elif item_type == "function_call_output":
            output = cast(FunctionCallOutput, item)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": output["call_id"],
                    "content": output["output"],
                }
            )
        elif item_type == "reasoning":
            # llama.cpp-class servers accept an assistant message's
            # `reasoning_content` field as replayable thinking (approach
            # adopted from skye-harris/hass_local_openai_llm): Qwen3-class
            # builds continue their reasoning from it, servers that do not
            # know the field ignore it. Off for servers that reject it.
            # Encrypted reasoning is a Responses-only continuation and is
            # never replayed.
            if include_reasoning:
                thinking = "\n".join(
                    part["text"]
                    for part in item.get("summary", [])
                    if isinstance(part, dict) and part.get("text")
                )
                if thinking:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": thinking,
                        }
                    )
    return messages


def _chat_kwargs_from_model_args(
    model_args: ResponseCreateParamsStreaming | dict[str, Any],
    *,
    include_reasoning: bool = True,
) -> dict[str, Any]:
    """Convert one built Responses request into Chat Completions kwargs."""
    chat_kwargs: dict[str, Any] = {
        "model": model_args["model"],
        "messages": _chat_messages_from_input(
            model_args["input"], include_reasoning=include_reasoning
        ),
        "stream": True,
        # Usage arrives on the final chunk only when asked for; the trace
        # stats keep working in this dialect.
        "stream_options": {"include_usage": True},
    }
    if "max_output_tokens" in model_args:
        chat_kwargs["max_tokens"] = model_args["max_output_tokens"]
    if "user" in model_args:
        chat_kwargs["user"] = model_args["user"]
    for sampling in ("top_p", "temperature"):
        if sampling in model_args:
            chat_kwargs[sampling] = model_args[sampling]
    if reasoning := model_args.get("reasoning"):
        # The Responses shape only ever sets `effort`; Chat Completions
        # accepts the same vocabulary as a flat `reasoning_effort`.
        chat_kwargs["reasoning_effort"] = reasoning["effort"]
    if text := model_args.get("text"):
        fmt = text.get("format")
        if fmt and fmt["type"] == "json_schema":
            chat_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt["name"],
                    "schema": fmt["schema"],
                    "strict": fmt.get("strict", True),
                },
            }
    tools: list[dict[str, Any]] = []
    for tool in model_args.get("tools", []):
        if tool["type"] == "function":
            function_tool = cast(FunctionToolParam, tool)
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": function_tool["name"],
                        "description": function_tool["description"],
                        "parameters": function_tool["parameters"],
                        "strict": function_tool.get("strict", False),
                    },
                }
            )
        # image_generation is a hosted Responses tool with no chat
        # equivalent; the request-level guard rejects that combination.
    if tools:
        chat_kwargs["tools"] = tools
    # `metadata` is a Responses kwarg; this dialect carries whatever identity
    # the request had (session_id/user_id, custom metadata) in the raw body,
    # where llama.cpp-class servers can still log it.
    extra_body = dict(model_args.get("extra_body", {}))  # type: ignore[typeddict-item]
    if metadata := model_args.get("metadata"):
        extra_body["metadata"] = metadata
    if extra_body:
        chat_kwargs["extra_body"] = extra_body
    return chat_kwargs


def _synth_response(
    model: str,
    status: Literal["completed", "incomplete"],
    usage: Any,
    incomplete_reason: str | None = None,
) -> Response:
    """Build the Response object a completed/incomplete event must carry."""
    mapped_usage: ResponseUsage | None = None
    if usage is not None:
        mapped_usage = ResponseUsage(
            input_tokens=usage.prompt_tokens,
            input_tokens_details=InputTokensDetails(
                cached_tokens=getattr(
                    getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
                )
                or 0,
                # Required by the SDK's InputTokensDetails since openai 3.10;
                # Chat Completions usage carries it only when the server
                # reports it.
                cache_write_tokens=getattr(
                    getattr(usage, "prompt_tokens_details", None),
                    "cache_write_tokens",
                    0,
                )
                or 0,
            ),
            output_tokens=usage.completion_tokens,
            output_tokens_details=OutputTokensDetails(
                reasoning_tokens=getattr(
                    getattr(usage, "completion_tokens_details", None),
                    "reasoning_tokens",
                    0,
                )
                or 0
            ),
            total_tokens=usage.total_tokens,
        )
    return Response(
        id="chat-synth",
        object="response",
        created_at=0,
        model=model,
        output=[],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
        status=status,
        incomplete_details=(
            {"reason": incomplete_reason} if incomplete_reason else None
        ),
        usage=mapped_usage,
    )


async def _chat_stream_as_events(
    stream: Any,
) -> AsyncGenerator[ResponseStreamEvent]:
    """Re-synthesize a Chat Completions chunk stream as Responses events."""
    sequence = 0
    tool_calls: dict[int, ResponseFunctionToolCall] = {}
    accumulated: dict[int, str] = {}
    usage: Any = None
    model = ""

    async for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        model = chunk.model or model
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta

        # llama.cpp-class servers report thinking as `reasoning_content`;
        # surface it as HA thinking (never replayed — chat has no
        # reasoning continuation).
        if reasoning_text := getattr(delta, "reasoning_content", None):
            sequence += 1
            yield ResponseReasoningSummaryTextDeltaEvent(
                type="response.reasoning_summary_text.delta",
                delta=reasoning_text,
                item_id="reasoning-synth",
                output_index=0,
                summary_index=0,
                sequence_number=sequence,
            )

        if delta.content:
            sequence += 1
            yield ResponseTextDeltaEvent(
                type="response.output_text.delta",
                delta=delta.content,
                content_index=0,
                item_id="msg-synth",
                logprobs=[],
                output_index=0,
                sequence_number=sequence,
            )

        for tool_delta in delta.tool_calls or []:
            index = tool_delta.index or 0
            call = tool_calls.get(index)
            if call is None:
                call = ResponseFunctionToolCall(
                    type="function_call",
                    call_id=tool_delta.id or f"call_{index}",
                    name=tool_delta.function.name if tool_delta.function else "",
                    arguments="",
                    status="in_progress",
                )
                tool_calls[index] = call
                accumulated[index] = ""
                sequence += 1
                yield ResponseOutputItemAddedEvent(
                    type="response.output_item.added",
                    item=call,
                    output_index=0,
                    sequence_number=sequence,
                )
            if tool_delta.function and tool_delta.function.arguments:
                # `_transform_stream` accumulates onto the item object we
                # handed it; keep a separate buffer for the Done event so
                # arguments are not appended twice.
                accumulated[index] += tool_delta.function.arguments
                sequence += 1
                yield ResponseFunctionCallArgumentsDeltaEvent(
                    type="response.function_call_arguments.delta",
                    delta=tool_delta.function.arguments,
                    item_id=call.call_id,
                    output_index=0,
                    sequence_number=sequence,
                )

        if choice.finish_reason is not None:
            for index, call in tool_calls.items():
                call.status = "completed"
                sequence += 1
                yield ResponseFunctionCallArgumentsDoneEvent(
                    type="response.function_call_arguments.done",
                    arguments=accumulated[index],
                    item_id=call.call_id,
                    name=call.name,
                    output_index=0,
                    sequence_number=sequence,
                )
            sequence += 1
            if choice.finish_reason == "length":
                yield ResponseIncompleteEvent(
                    type="response.incomplete",
                    response=_synth_response(
                        model, "incomplete", usage, "max_output_tokens"
                    ),
                    sequence_number=sequence,
                )
            else:
                yield ResponseCompletedEvent(
                    type="response.completed",
                    response=_synth_response(model, "completed", usage),
                    sequence_number=sequence,
                )


async def _create_stream(
    client: Any,
    model_args: ResponseCreateParamsStreaming | dict[str, Any],
    dialect: str,
    *,
    include_reasoning: bool = True,
) -> AsyncStream[ResponseStreamEvent] | Any:
    """Issue one streaming request in the profile's dialect."""
    if dialect == "chat":
        return _chat_stream_as_events(
            await client.chat.completions.create(
                **_chat_kwargs_from_model_args(
                    model_args, include_reasoning=include_reasoning
                )
            )
        )
    return await client.responses.create(**model_args)


def _trim_history_rounds(messages: ResponseInputParam, max_rounds: int) -> ResponseInputParam:
    """Keep instructions plus at most `max_rounds` rounds before the current one.

    Rounds are grouped at user boundaries so an assistant's tool calls and
    their results stay one unit — servers handed orphaned tool outputs reject
    them. The current round is always sent; leading system/developer
    instructions are never counted or dropped. (Semantics adopted from
    skye-harris/hass_local_openai_llm.)
    """
    head: list[ResponseInputItemParam] = []
    start = 0
    while (
        start < len(messages)
        and messages[start].get("type", "message") == "message"
        and messages[start].get("role") in ("system", "developer")
    ):
        head.append(messages[start])
        start += 1

    rounds: list[list[ResponseInputItemParam]] = []
    current: list[ResponseInputItemParam] = []
    for item in messages[start:]:
        if item.get("type", "message") == "message" and item.get("role") == "user":
            if current:
                rounds.append(current)
            current = [item]
        else:
            current.append(item)
    if current:
        rounds.append(current)
    if not rounds:
        return messages

    previous = rounds[:-1]
    if len(previous) > max_rounds:
        previous = previous[-max_rounds:] if max_rounds else []
    return cast(
        ResponseInputParam,
        [*head, *[item for r in [*previous, rounds[-1]] for item in r]],
    )


class OpenAIBaseLLMEntity(Entity):
    """Conversation agent for an OpenAI-shaped endpoint."""

    _attr_has_entity_name = True
    _attr_name: str | None = None

    def __init__(self, entry: OpenAIConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        # Set per request in _async_handle_chat_log; used by header rendering.
        self._current_conversation_id: str | None = None
        # Session/pipeline objects for this request's templates; None unless
        # the profile enables session exposure.
        self._current_session: dict[str, Any] | None = None
        self._current_pipeline: dict[str, Any] | None = None
        # Voice follow-up signal for the current turn: None (no opinion),
        # True (follow_up tool called), False (stop_talking called). Read by
        # conversation.py after the chat-log loop finishes.
        self._voice_continue_signal: bool | None = None
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            model=subentry.data.get(CONF_CHAT_MODEL, ""),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    async def _session_context(
        self, user_input: conversation.ConversationInput | None
    ) -> dict[str, Any]:
        """The session behind this request, for the profile's templates.

        Identity as the caller handed it over: conversation, user, device,
        satellite. The display name is resolved only when an authenticated
        user is present — voice satellites act for no user, so their
        sessions stay anonymous.
        """
        session: dict[str, Any] = {
            "id": user_input.conversation_id or self._current_conversation_id
            if user_input
            else self._current_conversation_id,
            "user_id": user_input.context.user_id if user_input else None,
            "user_name": None,
            "device_id": user_input.device_id if user_input else None,
            "satellite_id": user_input.satellite_id if user_input else None,
            "language": user_input.language if user_input else None,
            "agent_id": user_input.agent_id if user_input else None,
        }
        if session["user_id"] and (
            who := await self.hass.auth.async_get_user(session["user_id"])
        ):
            session["user_name"] = who.name
        return session

    def _pipeline_context(
        self, user_input: conversation.ConversationInput | None
    ) -> dict[str, Any] | None:
        """The live pipeline run driving this request, serialized verbatim.

        Core hands the conversation only ``ConversationInput``; the run's
        own trail — which STT engine served, audio metadata, VAD timing —
        lives in assist_pipeline's runtime registry. We find this run by the
        conversation id its ``run-start`` event carries and pass the events
        through untouched, so templates extract whatever they want.

        None when no pipeline drives the request (typed chat) or when core
        internals have moved: the registry is runtime plumbing, not API, and
        context must never break a request.
        """
        conversation_id = (
            user_input.conversation_id or self._current_conversation_id
            if user_input
            else self._current_conversation_id
        )
        if not conversation_id:
            return None
        try:
            pipeline_data = self.hass.data[_PIPELINE_REGISTRY_KEY]
            runs_by_pipeline = pipeline_data.pipeline_runs._pipeline_runs
        except (KeyError, AttributeError):
            return None
        for runs in runs_by_pipeline.values():
            for run in list(runs.values()):
                try:
                    debug = pipeline_data.pipeline_debug[run.pipeline.id][run.id]
                except KeyError:
                    continue
                if any(
                    event.type == "run-start"
                    and isinstance(event.data, dict)
                    and event.data.get("conversation_id") == conversation_id
                    for event in debug.events
                ):
                    return {
                        "run_id": run.id,
                        "pipeline": {"id": run.pipeline.id, "name": run.pipeline.name},
                        "language": run.language,
                        "events": [
                            {
                                "type": event.type,
                                "data": event.data,
                                "timestamp": event.timestamp,
                            }
                            for event in debug.events
                        ],
                    }
        return None

    def _request_template_variables(self) -> Mapping[str, Any] | None:
        """Request-scoped names for request-parameter templates, or None.

        With session exposure on, ``session`` and ``pipeline`` are the same
        objects the context-injection template sees, so identity can be
        authored onto the wire (metadata and beyond) instead of toggles.
        """
        if self._current_session is None:
            return None
        return {"session": self._current_session, "pipeline": self._current_pipeline}

    async def _maybe_inject_context(
        self,
        messages: ResponseInputParam,
        options: dict[str, Any],
        user_input: conversation.ConversationInput | None,
    ) -> ResponseInputParam:
        """Insert rendered context as a message before the final user turn.

        Only live request turns are injected -- the last item must be a user
        message, so the middle of a tool loop is never disturbed. The
        template renders with the requesting device's registry objects
        (``device``, ``area``, ``floor``) and ``now()``; when session
        exposure is on, also ``session`` (conversation id, user id and
        display name, device, satellite) and ``pipeline`` (the live run's
        event trail, None when no pipeline drives the request). Without
        exposure those two names are simply None. A broken template raises
        instead of silently dropping the context.
        """
        role = options.get(CONF_CONTENT_INJECTION_METHOD, "off")
        if role == "off" or not messages or messages[-1].get("role") != "user":
            return messages

        device_id = user_input.device_id if user_input else None
        device = area = floor = None
        if device_id:
            device = dr.async_get(self.hass).async_get(device_id)
            if device:
                effective_area_id = dr.async_get_effective_area_id(self.hass, device)
                if effective_area_id:
                    area = ar.async_get(self.hass).async_get_area(effective_area_id)
                    if area and area.floor_id:
                        floor = fr.async_get(self.hass).async_get_floor(area.floor_id)

        template_str = options.get(
            CONF_CONTEXT_INJECTION_TEMPLATE, DEFAULT_CONTEXT_INJECTION_TEMPLATE
        )
        try:
            rendered = template.Template(template_str, self.hass).async_render(
                {
                    "device": device,
                    "area": area,
                    "floor": floor,
                    # Session and pipeline objects prepared for this request
                    # (None unless the profile exposes them). Templates compose
                    # turns from these; a removed toggle's old ``username``
                    # name simply reads as false, so older templates degrade.
                    "session": self._current_session,
                    "pipeline": self._current_pipeline,
                },
                parse_result=False,
            )
        except Exception as err:
            raise HomeAssistantError(
                f"Failed to render context injection template: {err}"
            ) from err

        content = "\n\n".join([CONTENT_INJECTION_GUARD, rendered])
        LOGGER.debug("Injecting context into the request as %s content", role)
        messages.insert(
            len(messages) - 1,
            EasyInputMessageParam(type="message", role=role, content=content),
        )
        return messages

    def _render_param_value(
        self,
        key: str,
        value: Any,
        variables: Mapping[str, Any] | None = None,
    ) -> Any:
        """Render Jinja templates inside a stored parameter value.

        YAML already carries types (numbers, bools, nested mappings) — those
        pass through untouched. Strings are rendered as templates with
        parse_result=True so a template producing a literal keeps its type.
        ``variables`` are request-scoped names for the template (see
        ``_render_request_parameters``). A broken template raises rather than
        sending a half-built body.
        """
        if isinstance(value, str):
            try:
                return template.Template(value, self.hass).async_render(variables)
            except Exception as err:
                raise HomeAssistantError(
                    f"Failed to render request parameter '{key}': {err}"
                ) from err
        if isinstance(value, dict):
            return {
                sub: self._render_param_value(f"{key}.{sub}", sub_value, variables)
                for sub, sub_value in value.items()
            }
        if isinstance(value, list):
            return [
                self._render_param_value(f"{key}[{i}]", item, variables)
                for i, item in enumerate(value)
            ]
        return value

    def _render_request_parameters(
        self,
        options: Mapping[str, Any],
        variables: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Render the profile's YAML request parameters for this request.

        ``variables`` exposes request-scoped names to string templates; each
        caller documents its own contract. For TTS profiles the caller passes
        ``voice`` and ``speed``, so one endpoint can tune per speaker without
        duplicating the entry; for conversation profiles the caller passes
        ``session`` and ``pipeline`` when session exposure is on.
        """
        return {
            key: self._render_param_value(key, value, variables)
            for key, value in parse_mapping(
                options.get(CONF_REQUEST_PARAMETERS)
            ).items()
        }

    def _custom_headers(self, conversation_id: str | None = None) -> dict[str, str]:
        """Provider headers, overridden per-request by this profile's own.

        Available to every endpoint entity. ``conversation_id`` overrides the
        tracked one (the STT path knows its session without the chat log
        having run); template scope falls back to the conversation this
        entity last served.
        """
        return render_merged_headers(
            self.hass,
            self.entry.data.get(CONF_CUSTOM_HEADERS),
            self.subentry.data.get(CONF_CUSTOM_HEADERS),
            self._current_conversation_id
            if conversation_id is None
            else conversation_id,
        )

    async def _async_handle_chat_log(  # noqa: C901
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: vol.Schema | None = None,
        force_image: bool = False,
        max_iterations: int | None = None,
        user_input: conversation.ConversationInput | None = None,
    ) -> None:
        """Generate an answer for the chat log."""
        options = self.subentry.data
        # The hard cap lives here, not in the prompt: a profile may lower
        # it for chatty agents; an explicit argument (ai_task) still wins.
        # int() guards against float values saved by older builds' UI.
        iteration_cap: int = int(
            max_iterations
            if max_iterations is not None
            else options.get(CONF_MAX_TOOL_CALLS, MAX_TOOL_ITERATIONS)
        )
        self._current_conversation_id = chat_log.conversation_id
        # Session and pipeline context for this request's templates. Built
        # once: the injection template and the request-parameter templates
        # must see the same objects.
        expose_session = expose_session_enabled(options)
        self._current_session = (
            await self._session_context(user_input) if expose_session else None
        )
        self._current_pipeline = (
            self._pipeline_context(user_input) if expose_session else None
        )

        messages = _convert_content_to_param(chat_log.content)
        # History trim (per-profile): keep at most N previous rounds so small
        # context windows stay inside the model's. Unset sends everything;
        # an explicit 0 keeps only the current round.
        if options.get(CONF_MAX_HISTORY_ROUNDS) is not None:
            messages = _trim_history_rounds(
                messages, int(options[CONF_MAX_HISTORY_ROUNDS])
            )
        messages = await self._maybe_inject_context(messages, options, user_input)

        model = options.get(CONF_CHAT_MODEL, "")
        if not model:
            raise HomeAssistantError(
                "No chat model configured for this profile"
            )
        # Wire dialect (per-profile): the Responses shape is the default;
        # Chat Completions serves endpoints without /v1/responses.
        dialect = options.get(CONF_API_DIALECT, DIALECT_RESPONSES)
        model_args = ResponseCreateParamsStreaming(
            model=model,
            input=messages,
            max_output_tokens=options.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS),
            user=chat_log.conversation_id,
            # This layer keeps the whole history client-side and never asks a
            # server to store responses; the only exception is image
            # generation below, which continues by conversation id.
            store=False,
            stream=True,
        )

        # Reasoning effort is the only reasoning knob the shape offers:
        # "default" — and the legacy "none" stored by early entries — sends
        # nothing, so the server applies its own default. "off" explicitly
        # sends effort "none" to disable thinking on models that support it.
        # Vendor-only concepts (reasoning summaries, service tiers, prompt
        # cache retention, hosted tools) are not part of the shape and are
        # never sent.
        effective_effort = options.get(CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT)
        if effective_effort == "none":
            effective_effort = DEFAULT_REASONING_EFFORT
        if effective_effort != DEFAULT_REASONING_EFFORT:
            custom_reasoning: Reasoning = {
                "effort": "none" if effective_effort == "off" else effective_effort
            }
            model_args["reasoning"] = custom_reasoning

        if (
            not model_args["model"].startswith("gpt-5")
            or model_args.get("reasoning", {}).get("effort") == "none"
        ):
            # Only send sampling values the profile stored. A profile on
            # server defaults stores nothing and the endpoint's own defaults
            # answer; an explicit profile sends exactly what it typed, even
            # a value that happens to equal an API default — the choice is
            # the point. Reasoning models reject these parameters, and behind
            # a gateway alias the model name cannot tell us whether a model
            # is one, so the profile owns that decision.
            if options.get(CONF_TOP_P) is not None:
                model_args["top_p"] = options[CONF_TOP_P]
            if options.get(CONF_TEMPERATURE) is not None:
                model_args["temperature"] = options[CONF_TEMPERATURE]

        # Custom request parameters (per-profile): rendered values merged into
        # the body via extra_body. Unset feature stores nothing and adds no key.
        # ``metadata`` is a real Responses kwarg, so it is promoted to the top
        # level (and merged with the session id below) rather than sent in the
        # body where the SDK would ignore it.
        if params := self._render_request_parameters(
            options, self._request_template_variables()
        ):
            user_metadata = params.pop("metadata", None)
            if isinstance(user_metadata, dict):
                model_args["metadata"] = {**model_args.get("metadata", {}), **user_metadata}  # type: ignore[typeddict-item]
            if params:
                model_args["extra_body"] = params  # type: ignore[typeddict-unknown-key]

        # Session id (per-profile toggle): expose the HA conversation id as
        # metadata.session_id, unless the user already set that key explicitly.
        # The former metadata.user_id companion is gone: with session exposure
        # on, identity is authored in the request-parameters template instead
        # ({{ session.user_id }}), so the wire carries exactly what is asked.
        if options.get(CONF_PASS_SESSION_ID) and chat_log.conversation_id:
            metadata = model_args.setdefault("metadata", {})  # type: ignore[typeddict-item]
            metadata.setdefault("session_id", chat_log.conversation_id)

        tools: list[ToolParam] = []
        if chat_log.llm_api:
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]

        if force_image:
            if dialect == DIALECT_CHAT:
                raise HomeAssistantError(
                    "Image generation is a hosted Responses tool; it requires "
                    "the Responses wire dialect"
                )
            image_model = options.get(CONF_IMAGE_MODEL)
            if not image_model:
                raise HomeAssistantError(
                    "No image generation model configured for this AI task agent"
                )
            image_tool = ImageGeneration(
                type="image_generation",
                model=image_model,
                output_format="png",
            )
            if image_model not in ("gpt-image-1-mini", "gpt-image-2"):
                image_tool["input_fidelity"] = "high"
            tools.append(image_tool)
            # Keep image state server-side so follow-up prompts can continue by
            # conversation ID without resending the generated image data.
            model_args["store"] = True
            model_args["tool_choice"] = ToolChoiceTypesParam(type="image_generation")

        # Voice-control internal tools, opt-in per profile (screen B toggles):
        # silent responses expose stop_talking, follow-up exposes follow_up.
        # Neither is registered globally; with no HA APIs enabled this list is
        # all the model sees. Task entities never get them: generate_data has
        # no voice flow to stop or follow up, and llama.cpp-class servers
        # reject json_schema together with any tool -- sending these two to a
        # structured task was enough to 400 the whole request.
        internal_serializer = (
            chat_log.llm_api.custom_serializer if chat_log.llm_api else None
        )
        if not isinstance(self, ai_task.AITaskEntity):
            if options.get(CONF_ENABLE_SILENT_RESPONSES, True):
                tools.append(_format_tool(StopTalkingTool(), internal_serializer))
            if options.get(CONF_ENABLE_FOLLOW_UP, True):
                tools.append(_format_tool(FollowUpTool(), internal_serializer))
            # Profile web tools follow the same contract: opt-in per profile,
            # never registered globally, marked external, executed here after
            # the stream. A profile that enabled nothing yields no tools, so
            # existing agents are untouched.
            web_tools_by_name = {
                tool.name: tool for tool in build_web_tools(options)
            }
            for web_tool in web_tools_by_name.values():
                tools.append(_format_tool(web_tool, internal_serializer))
        else:
            web_tools_by_name = {}
        if tools:
            model_args["tools"] = tools
            # Tell the model its tool budget up front: an agent that knows
            # the ceiling can plan toward it instead of discovering it at the
            # wall. Lives only in this request's input, never in the chat log.
            # Merged into the leading system/developer message rather than sent
            # as a second head item: templates that read only messages[0] for
            # their instructions block (gpt-oss Harmony) silently drop later
            # system messages, so a standalone budget message masks the real
            # instructions. Appended after the persona, not prepended: identity
            # keeps the primacy slot and the constraint lands at the attended
            # tail, beside the tool definitions. Only without an instructions
            # message to merge into does it get its own head item; other
            # features (image generation) expect the user's message to stay
            # last in `messages`.
            # Phrased as a constraint line, not as a sentence addressed to the
            # model. Observed 2026-12-23: a chattier wording ("Plan accordingly
            # and give your final answer…") came back echoed as assistant
            # content — a live run spoke "[System: You should stop making tool
            # calls and give your final answer.]" to the user before answering.
            # Declarative limits read as configuration; prose reads as dialogue.
            budget_text = (
                f"Tool budget: {iteration_cap} consecutive rounds of tool "
                "calls maximum per request; all tool calls issued in one reply "
                "count as one round. Complete the task and reply to the user "
                "within that limit."
            )
            if messages and messages[0].get("role") in ("system", "developer"):
                system_message = cast(EasyInputMessageParam, messages[0])
                content = system_message["content"]
                if isinstance(content, str):
                    system_message["content"] = f"{content}\n\n{budget_text}"
                else:
                    content.append(
                        ResponseInputTextParam(type="input_text", text=budget_text)
                    )
            else:
                messages.insert(0, {"role": "system", "content": budget_text})

        # Custom HTTP headers (provider-level merged with the profile's),
        # rendered per request with conversation_id in scope. Unset feature
        # sends no extra_headers key.
        if custom_headers := self._custom_headers():
            model_args["extra_headers"] = custom_headers  # type: ignore[typeddict-unknown-key]

        last_content = chat_log.content[-1]

        # Handle attachments by adding them to the last user message
        if last_content.role == "user" and last_content.attachments:
            files = await async_prepare_files_for_prompt(
                self.hass,
                [(a.path, a.mime_type) for a in last_content.attachments],
            )
            last_message = messages[-1]
            assert (
                last_message["type"] == "message"
                and last_message["role"] == "user"
                and isinstance(last_message["content"], str)
            )
            last_message["content"] = [
                {"type": "input_text", "text": last_message["content"]},
                *files,
            ]

        if structure and structure_name:
            model_args["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": slugify(structure_name),
                    "schema": _format_structured_output(structure, chat_log.llm_api),
                    "strict": True,
                },
            }

        client = self.entry.runtime_data

        # "Think only on first turn": follow-up tool-loop requests in
        # this turn explicitly disable thinking (effort "none", the same value
        # the effort dropdown's "off" option sends) — regardless of whether a
        # reasoning block was configured. A thinking-by-default server with the
        # effort left at "default" is exactly the case this toggle exists for.
        reasoning_only_first = options.get(CONF_REASONING_ONLY_FIRST, False)
        # Snapshot of the configured reasoning, for the fail-open restore only.
        configured_reasoning = model_args.get("reasoning")
        followup_override_active = False
        # Once the backend rejects the disable we stop trying it for this turn.
        followup_override_rejected = False

        # To prevent infinite loops, we limit the number of iterations
        for _iteration in range(iteration_cap):
            if (
                reasoning_only_first
                and _iteration > 0
                and not followup_override_active
                and not followup_override_rejected
            ):
                # Disable reasoning on follow-up requests after tool results.
                model_args["reasoning"] = {"effort": "none"}
                followup_override_active = True

            # Per-request observability: status, usage and timings are read
            # off the event stream and fired once when the request ends,
            # whichever way it ends. Listeners are optional; the event is a
            # seam for log stores, not a control channel.
            request_started = time.monotonic()
            stats: dict[str, Any] = {
                "status": "error",
                "time_to_first_token_ms": None,
                "input_tokens": None,
                "output_tokens": None,
            }

            def _note(event: ResponseStreamEvent) -> None:
                if stats["time_to_first_token_ms"] is None and isinstance(
                    event, ResponseTextDeltaEvent
                ):
                    stats["time_to_first_token_ms"] = round(
                        (time.monotonic() - request_started) * 1000, 1
                    )
                if isinstance(
                    event,
                    (
                        ResponseCompletedEvent,
                        ResponseIncompleteEvent,
                        ResponseFailedEvent,
                    ),
                ):
                    stats["status"] = event.response.status or "incomplete"
                    if event.response.usage is not None:
                        stats["input_tokens"] = event.response.usage.input_tokens
                        stats["output_tokens"] = event.response.usage.output_tokens

            async def _noted(raw_stream: AsyncStream[ResponseStreamEvent]):
                async for event in raw_stream:
                    _note(event)
                    yield event

            try:
                stream = await _create_stream(
                    client,
                    model_args,
                    dialect,
                    include_reasoning=options.get(CONF_INCLUDE_PRIOR_THINKING, True),
                )

                content_stream = chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    _transform_stream(chat_log, _noted(stream)),
                )
                turn_messages = [
                    content async for content in content_stream
                ]
                messages.extend(_convert_content_to_param(turn_messages))
            except openai.BadRequestError as err:
                # Fail-open: a backend that rejects the follow-up reasoning
                # override (e.g. "reasoning.effort not supported") retries once
                # without it so the conversation continues normally, and stops
                # trying to disable reasoning for the rest of this turn.
                if followup_override_active:
                    LOGGER.warning(
                        "Backend rejected reasoning disabled on follow-up"
                        " request, retrying without the override: %s",
                        err,
                    )
                    if configured_reasoning is not None:
                        model_args["reasoning"] = configured_reasoning
                    else:
                        model_args.pop("reasoning", None)
                    followup_override_active = False
                    followup_override_rejected = True
                    continue
                LOGGER.error("Error talking to the endpoint: %s", err)
                raise HomeAssistantError("Error talking to the endpoint") from err
            except openai.RateLimitError as err:
                LOGGER.error("Rate limited by the endpoint: %s", err)
                raise HomeAssistantError("Rate limited or insufficient funds") from err
            except openai.OpenAIError as err:
                if (
                    isinstance(err, openai.APIError)
                    and err.type == "insufficient_quota"
                ):
                    LOGGER.error("Insufficient quota at the endpoint: %s", err)
                    raise HomeAssistantError("Insufficient quota at the endpoint") from err
                LOGGER.error("Error talking to the endpoint: %s", err)
                raise HomeAssistantError("Error talking to the endpoint") from err
            finally:
                self.hass.bus.async_fire(
                    EVENT_GENERATION_COMPLETE,
                    {
                        "entity_id": self.entity_id,
                        "profile": self.subentry.title,
                        "model": model_args["model"],
                        "dialect": dialect,
                        "conversation_id": chat_log.conversation_id,
                        "iteration": _iteration + 1,
                        "duration_seconds": round(
                            time.monotonic() - request_started, 3
                        ),
                        **stats,
                    },
                )

            # The model asked to stop talking: acknowledge the call with a
            # success result like built-in tools, then end the turn now -- do
            # not run further tools or make another model request. We append an
            # empty assistant message so the chat log ends on AssistantContent
            # (core requires this) and speech is empty, mirroring how an empty
            # reply is handled elsewhere.
            stop_call = next(
                (
                    tc
                    for content in turn_messages
                    if isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                    for tc in content.tool_calls
                    if tc.tool_name == TOOL_NAME_STOP_TALKING
                ),
                None,
            )
            if stop_call is not None:
                chat_log.content.append(
                    conversation.ToolResultContent(
                        agent_id=self.entity_id,
                        tool_call_id=stop_call.id,
                        tool_name=TOOL_NAME_STOP_TALKING,
                        result=llm.ToolResult(data={}),
                    )
                )
                chat_log.content.append(
                    conversation.AssistantContent(agent_id=self.entity_id, content="")
                )
                self._voice_continue_signal = False
                break

            # Built-in web tools: run this turn's calls, answer them in the
            # chat log, and go back to the model so it can use the results.
            web_calls = [
                tc
                for content in turn_messages
                if isinstance(content, conversation.AssistantContent)
                and content.tool_calls
                for tc in content.tool_calls
                if tc.tool_name in WEB_TOOL_NAMES
            ]
            if web_calls:
                llm_context = llm.LLMContext(
                    platform=DOMAIN,
                    context=None,
                    language=None,
                    assistant=DOMAIN,
                    device_id=getattr(self, "device_id", None),
                    agent_id=self.entity_id,
                )
                for tc in web_calls:
                    tool = web_tools_by_name.get(tc.tool_name)
                    if tool is None:
                        result_text = f"{tc.tool_name} is not enabled for this agent."
                    else:
                        result = await tool.async_call(
                            self.hass,
                            llm.ToolInput(
                                id=tc.id, tool_name=tc.tool_name, tool_args=tc.tool_args
                            ),
                            llm_context,
                        )
                        data = (
                            result.data
                            if isinstance(result, llm.ToolResult)
                            else result
                        )
                        result_text = str(data.get("content", ""))
                    chat_log.content.append(
                        conversation.ToolResultContent(
                            agent_id=self.entity_id,
                            tool_call_id=tc.id,
                            tool_name=tc.tool_name,
                            result=llm.ToolResult(data={"content": result_text}),
                        )
                    )
                    # The request messages are extended per turn from the
                    # stream, so the answer must ride on the wire too.
                    messages.append(
                        FunctionCallOutput(
                            type="function_call_output",
                            call_id=tc.id,
                            output=json_dumps({"content": result_text}),
                        )
                    )
                continue

            follow_call = next(
                (
                    tc
                    for content in turn_messages
                    if isinstance(content, conversation.AssistantContent)
                    and content.tool_calls
                    for tc in content.tool_calls
                    if tc.tool_name == TOOL_NAME_FOLLOW_UP
                ),
                None,
            )
            if follow_call is not None:
                # The spoken answer is already merged into the chat log by the
                # stream; acknowledge the tool call and signal the voice layer
                # to keep the microphone open for the user's reply.
                #
                # Redundant-call escape hatch: if the answer itself ends with
                # a question, core's ends-with heuristic already keeps the mic
                # open and the call adds nothing. The signal stays True either
                # way -- the empty assistant message appended below would hide
                # the question from core -- but a redundant call is logged as
                # a no-op instead of a follow-up request.
                answer = next(
                    (
                        content.content
                        for content in reversed(turn_messages)
                        if isinstance(content, conversation.AssistantContent)
                        and content.content
                    ),
                    "",
                )
                redundant = answer.rstrip().endswith(QUESTION_SUFFIXES)
                chat_log.content.append(
                    conversation.ToolResultContent(
                        agent_id=self.entity_id,
                        tool_call_id=follow_call.id,
                        tool_name=TOOL_NAME_FOLLOW_UP,
                        result=llm.ToolResult(data={}),
                    )
                )
                chat_log.content.append(
                    conversation.AssistantContent(agent_id=self.entity_id, content="")
                )
                self._voice_continue_signal = True
                if redundant:
                    LOGGER.debug(
                        "follow_up called on a question-ended answer: mic stays "
                        "open from the question itself, tool signal nullified"
                    )
                break

            if not chat_log.unresponded_tool_results:
                break
        else:
            # Loop exhausted without a final answer: the model kept asking
            # for tools. Rather than speaking for it, give it one last
            # tool-free request and let it report the stop in its own words.
            LOGGER.warning(
                "Reached the tool call limit (%d) for %s, asking for a final answer",
                iteration_cap,
                self.entity_id,
            )
            final_args = {
                key: value
                for key, value in model_args.items()
                if key not in ("tools", "tool_choice")
            }
            final_args["input"] = messages + [
                {
                    "role": "user",
                    "content": (
                        f"You have reached the limit of {iteration_cap} "
                        "consecutive rounds of tool calls for this request "
                        "and cannot call any more. Answer the user now in "
                        "your own words, briefly explaining that you stopped "
                        "because of the tool limit."
                    ),
                }
            ]
            try:
                stream = await _create_stream(client, final_args, dialect)
                async for _ in chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    _transform_stream(chat_log, stream),
                ):
                    pass
            except openai.OpenAIError as err:
                # The graceful exit failed: fall back to a plain notice so the
                # turn still ends on an assistant message.
                LOGGER.error("Final tool-limit answer failed: %s", err)
                chat_log.content.append(
                    conversation.AssistantContent(
                        agent_id=self.entity_id,
                        content=(
                            "I've reached the tool-call limit for this request "
                            "and stopped here."
                        ),
                    )
                )


async def async_prepare_files_for_prompt(
    hass: HomeAssistant, files: list[tuple[Path, str | None]]
) -> ResponseInputMessageContentListParam:
    """Append files to a prompt.

    Caller needs to ensure that the files are allowed.
    """

    def append_files_to_content() -> ResponseInputMessageContentListParam:
        content: ResponseInputMessageContentListParam = []

        for file_path, mime_type in files:
            if not file_path.exists():
                raise HomeAssistantError(f"`{file_path}` does not exist")

            if mime_type is None:
                mime_type = guess_file_type(file_path)[0]

            if not mime_type or not mime_type.startswith(("image/", "application/pdf")):
                raise HomeAssistantError(
                    "Only images and PDF are supported by the OpenAI API,"
                    f"`{file_path}` is not an image file or PDF"
                )

            base64_file = base64.b64encode(file_path.read_bytes()).decode("utf-8")

            if mime_type.startswith("image/"):
                content.append(
                    ResponseInputImageParam(
                        type="input_image",
                        image_url=f"data:{mime_type};base64,{base64_file}",
                        detail="auto",
                    )
                )
            elif mime_type.startswith("application/pdf"):
                content.append(
                    ResponseInputFileParam(
                        type="input_file",
                        filename=str(file_path),
                        file_data=f"data:{mime_type};base64,{base64_file}",
                    )
                )

        return content

    return await hass.async_add_executor_job(append_files_to_content)
