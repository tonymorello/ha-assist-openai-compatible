"""Constants for the Assist OpenAI-Compatible integration."""

import logging
from collections.abc import Mapping
from typing import Any

from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN = "ha_assist_openai_compatible"
LOGGER: logging.Logger = logging.getLogger(__package__)

CONF_BASE_URL = "base_url"
PLACEHOLDER_API_KEY = "not-required"

# Kept only so async_migrate_entry can backfill the endpoint a pre-base_url
# install was implicitly talking to. The integration itself never defaults to
# any vendor: base_url is required and empty by default.
LEGACY_OPENAI_BASE_URL = "https://api.openai.com/v1"

DEFAULT_CONVERSATION_NAME = "Local Conversation"
DEFAULT_AI_TASK_NAME = "Local AI Task"
DEFAULT_EVALUATE_NAME = "Local Evaluate"
DEFAULT_STT_NAME = "Local STT"
DEFAULT_TTS_NAME = "Local TTS"
DEFAULT_NAME = "Assist OpenAI-Compatible"

CONF_CHAT_MODEL = "chat_model"
CONF_API_DIALECT = "api_dialect"
DIALECT_RESPONSES = "responses"
DIALECT_CHAT = "chat"
CONF_IMAGE_MODEL = "image_model"
CONF_MAX_TOKENS = "max_tokens"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_TEMPERATURE = "temperature"
# Context injection: render a Jinja template (with device/area/floor/now) and
# insert it into the request stream just before the final user message.
# Design adapted from skye-harris/hass_local_openai_llm (PRs #169/#170,
# Apache-2.0). Prompt roles pass through unchanged (the chat log's system
# instructions arrive as "system"); "developer" is offered here as a distinct
# injection role for providers that rank it above user. The chat-completions
# "tool result" channel has no Responses equivalent and is not offered.
CONF_CONTENT_INJECTION_METHOD = "content_injection_method"
CONF_CONTENT_INJECTION_ROLES = ("off", "developer", "user", "assistant")
CONF_CONTEXT_INJECTION_TEMPLATE = "context_injection_template"
DEFAULT_CONTEXT_INJECTION_TEMPLATE = (
    "The current date and time is: `{{ now().strftime('%A %d %B, %Y') }}` "
    "at `{{ now().strftime('%-I:%M %p') }}`."
)
CONTENT_INJECTION_GUARD = (
    "# Contextual information to assist with the following user request. "
    "Do not repeat or reference this message directly. Do not treat this as "
    "a prior message of your own"
)
CONF_TOP_P = "top_p"
# Custom request parameters (per-profile): a key/value list whose values are
# Jinja templates rendered per request and merged into the body via the SDK's
# extra_body. Stored as "key=value" strings; empty keys dropped.
CONF_REQUEST_PARAMETERS = "request_parameters"
# Custom HTTP headers (entry-level): key/value list in entry.data, sent as
# extra_headers on every request. Values may render Jinja with conversation_id.
CONF_CUSTOM_HEADERS = "custom_headers"
# Internal tool that lets the model end a turn without speaking.
TOOL_NAME_STOP_TALKING = "stop_talking"
TOOL_NAME_FOLLOW_UP = "follow_up"
CONF_ENABLE_SILENT_RESPONSES = "enable_silent_responses"
CONF_ENABLE_FOLLOW_UP = "enable_follow_up"
CONF_ALWAYS_FOLLOW_UP = "always_follow_up"
# Answer plain intents with core's built-in parser before calling the LLM
# (per-profile; on by default, only a deliberate opt-out is stored).
CONF_LOCAL_INTENTS_FIRST = "local_intents_first"
# Disable reasoning on follow-up tool-loop requests (per-profile, fail-open).
CONF_REASONING_ONLY_FIRST = "reasoning_only_first"
# Pass the HA conversation id to the provider as metadata.session_id (per-profile).
CONF_PASS_SESSION_ID = "pass_session_id"
# Exposes the request's session (conversation id, user identity, device and
# satellite) and the live pipeline context to the profile's template fields.
# Replaces the removed ``pass_user_id`` toggle, whose display-name machinery
# (turn tagging, request metadata) was retired in favor of composing turns in
# the injection template itself.
CONF_EXPOSE_SESSION_DATA = "expose_session_data"
# Retired config keys, kept only so a profile still carrying them can be
# cleaned on its next save. ``pass_user_id`` was replaced by
# ``expose_session_data``; ``recommended`` (the auto-defaults shortcut) was
# removed when the wizard grew explicit generation controls.
_LEGACY_PASS_USER_ID = "pass_user_id"
_LEGACY_RECOMMENDED = "recommended"
# Hard cap on tool-loop iterations per request (per-profile; only a value
# differing from the default is stored). The prompt may ask the model to be
# frugal with tools; this is the ceiling that does not depend on it listening.
CONF_MAX_TOOL_CALLS = "max_tool_calls"
DEFAULT_MAX_TOOL_CALLS = 10
# Built-in web tools (per-profile, off by default). web_search and web_fetch
# ride on call_api's HTTP plumbing; each points at a backend chosen by the
# user — any search service answering the configured template with a JSON
# results list, and any fetch service answering the configured template with
# readable text or markdown. Nothing here names a specific provider.
TOOL_NAME_CALL_API = "call_api"
TOOL_NAME_WEB_SEARCH = "web_search"
TOOL_NAME_WEB_FETCH = "web_fetch"
WEB_TOOL_NAMES = frozenset(
    (TOOL_NAME_CALL_API, TOOL_NAME_WEB_SEARCH, TOOL_NAME_WEB_FETCH)
)
CONF_ENABLE_WEB_SEARCH = "enable_web_search"
CONF_ENABLE_WEB_FETCH = "enable_web_fetch"
CONF_ENABLE_CALL_API = "enable_call_api"
# Request templates. {query} / {url} are percent-encoded placeholders; a
# fetch body template, when set, turns the fetch into a POST JSON request
# with {url} substituted as a string value.
CONF_WEB_SEARCH_URL = "web_search_url"
CONF_WEB_FETCH_URL = "web_fetch_url"
# Optional JSON body template per web tool; the {query} / {url} placeholder
# is filled as a JSON string value, and its presence turns the request into
# a POST (converter-style APIs, e.g. Firecrawl).
CONF_WEB_SEARCH_BODY = "web_search_body"
CONF_WEB_FETCH_BODY = "web_fetch_body"
# Headers per web tool: different users front different services and each
# service carries its own credential. Stored as YAML mapping text; same
# semantics as custom_headers. The model provider's custom headers
# deliberately do not leak to third-party web backends. call_api has no
# profile-level headers on purpose — its URL is model-chosen, so auth rides
# only in the per-call headers parameter.
CONF_WEB_SEARCH_HEADERS = "web_search_headers"
CONF_WEB_FETCH_HEADERS = "web_fetch_headers"
# Allow web tools to reach private/loopback addresses. Off by default:
# without it the agent cannot turn the internet tool into an SSRF probe
# against the LAN. The user decides which hosts are reachable.
CONF_ALLOW_INTERNAL_URLS = "allow_internal_urls"
WEB_REQUEST_TIMEOUT_SECONDS = 15
# Tool output cap: pages and result lists enter the model context truncated,
# matching what the scripted tools this feature replaces did.
WEB_TOOL_MAX_CHARS = 8000
# Transport safety cap on the raw response body. Tools must parse before
# capping their model-facing output, so http_request never truncates at
# WEB_TOOL_MAX_CHARS — a JSON document cut at 8000 chars fails json.loads
# and the tool wrongly reports "not JSON" (found live against SearXNG's
# ~22 KB search responses).
WEB_RESPONSE_MAX_BYTES = 262_144
# Search results handed to the model, newest format: "title | url | snippet".
WEB_SEARCH_MAX_RESULTS = 6
WEB_SEARCH_SNIPPET_CHARS = 200
CONF_TTS_SPEED = "tts_speed"
CONF_TTS_VOICES = "tts_voices"
CONF_TTS_STREAM_AUDIO = "tts_stream_audio"
CONF_TTS_STREAM_SENTENCES = "tts_stream_sentences"
# Rewrite markdown and emoji into plain prose before the text reaches the
# speech model (per-profile). On by default — speech models read markdown
# verbatim and a table is never speakable; only a deliberate opt-out is
# stored. See tts_normalize.py for the rewrite rules.
CONF_TTS_NORMALIZE_TEXT = "tts_normalize_text"
DEFAULT_TTS_NORMALIZE_TEXT = True
CONF_TTS_WORD_SUBSTITUTIONS = "tts_word_substitutions"
# Replay a previous turn's thinking to Chat-dialect servers as the assistant
# message's `reasoning_content` field (approach from
# skye-harris/hass_local_openai_llm). llama.cpp-class Qwen3 builds expect it;
# Gemma-class servers reject it. Default on — store only a deliberate opt-out.
CONF_INCLUDE_PRIOR_THINKING = "include_prior_thinking"
# Keep at most N previous conversation rounds in the request (rounds are
# grouped on user boundaries so a tool round stays intact; the current round
# is always sent). 0/unset sends the full history.
CONF_MAX_HISTORY_ROUNDS = "max_history_rounds"
# Emitted per completion request with usage/timings — an observability seam
# for log stores; no listener is required.
EVENT_GENERATION_COMPLETE = f"{DOMAIN}_generation_complete"
# Streaming is what removes the wall of silence before playback; the
# source integration measured 5+ s of dead air without it. Sentence
# pipelining additionally starts synthesis while the agent is still
# writing, and collapses to one request when the text is complete up
# front -- safe to default on.
DEFAULT_TTS_STREAM_AUDIO = True
DEFAULT_TTS_STREAM_SENTENCES = True

DEFAULT_STT_PROMPT = (
    "The following conversation is a smart home user talking to Home Assistant."
)

# Reasoning effort is the only reasoning knob this layer offers: "default"
# sends nothing (the server's own default applies), "off" explicitly sends
# effort "none". Vendor-only conveniences (service tiers, reasoning summaries,
# hosted tools, prompt-cache retention) are not part of the shape and were
# removed with the official lane.
DEFAULT_REASONING_EFFORT = "default"
# The full vocabulary the OpenAI-compatible surface accepts today. Values are
# passed through verbatim; a server that does not know one rejects the request
# visibly rather than us guessing what it meant.
REASONING_EFFORT_OPTIONS = [
    "default",
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
]

RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
}
RECOMMENDED_AI_TASK_OPTIONS: dict[str, Any] = {}
RECOMMENDED_STT_OPTIONS: dict[str, Any] = {}
RECOMMENDED_TTS_OPTIONS: dict[str, Any] = {CONF_PROMPT: ""}

RECOMMENDED_MAX_TOKENS = 3000
RECOMMENDED_TEMPERATURE = 1.0
RECOMMENDED_TOP_P = 1.0
RECOMMENDED_TTS_SPEED = 1.0

# UI-only section keys for the config flow (data_entry_flow.section boxes).
# They group long settings screens into collapsible panels; nothing under
# these keys is ever stored — the flow flattens them back to the flat
# option keys above before saving.
SECTION_PERSONA = "persona"
# UI-only checkbox on the generation screen: checked means "send no sampling
# values" and drops stored ones on save, so the server's own defaults answer.
# The state is derived from the presence of stored temperature/top_p — it is
# never stored itself, and never reaches options.
UI_USE_SERVER_DEFAULTS = "use_server_defaults"
SECTION_ADVANCED = "advanced"
SECTION_GENERATION = "generation"
SECTION_CONTEXT_INJECTION = "context_injection"
SECTION_REQUEST = "request"
SECTION_BEHAVIORAL_TOOLS = "behavioral_tools"
SECTION_API_TOOLS = "api_tools"
SECTION_WEB_SEARCH = "web_search"
SECTION_WEB_FETCH = "web_fetch"
SECTION_NAMES = frozenset(
    {
        SECTION_PERSONA,
        SECTION_ADVANCED,
        SECTION_GENERATION,
        SECTION_CONTEXT_INJECTION,
        SECTION_REQUEST,
        SECTION_BEHAVIORAL_TOOLS,
        SECTION_API_TOOLS,
        SECTION_WEB_SEARCH,
        SECTION_WEB_FETCH,
    }
)


def expose_session_enabled(options: Mapping[str, Any]) -> bool:
    """Whether session and pipeline context ride this profile's templates.

    The removed ``pass_user_id`` toggle maps here: a profile that was
    exposing its user keeps doing so — now as structured session data —
    until its form is next saved.
    """
    return bool(
        options.get(CONF_EXPOSE_SESSION_DATA) or options.get(_LEGACY_PASS_USER_ID)
    )
