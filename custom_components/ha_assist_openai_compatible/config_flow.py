"""Config flow for the Assist OpenAI-Compatible integration."""

import json
import logging
from collections.abc import Mapping
from typing import Any, override

import openai
import voluptuous as vol
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntry,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_NAME,
    CONF_PROMPT,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import section as flow_section
from homeassistant.helpers import llm
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from homeassistant.helpers.typing import VolDictType

from .const import (
    CONF_ALLOW_INTERNAL_URLS,
    CONF_ALWAYS_FOLLOW_UP,
    CONF_API_DIALECT,
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    CONF_CONTENT_INJECTION_METHOD,
    CONF_CONTENT_INJECTION_ROLES,
    CONF_CONTEXT_INJECTION_TEMPLATE,
    CONF_CUSTOM_HEADERS,
    CONF_ENABLE_CALL_API,
    CONF_ENABLE_FOLLOW_UP,
    CONF_ENABLE_SILENT_RESPONSES,
    CONF_ENABLE_WEB_FETCH,
    CONF_ENABLE_WEB_SEARCH,
    CONF_IMAGE_MODEL,
    CONF_INCLUDE_PRIOR_THINKING,
    CONF_LOCAL_INTENTS_FIRST,
    CONF_MAX_HISTORY_ROUNDS,
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_CALLS,
    CONF_PASS_SESSION_ID,
    CONF_EXPOSE_SESSION_DATA,
    CONF_REASONING_EFFORT,
    CONF_REASONING_ONLY_FIRST,
    CONF_REQUEST_PARAMETERS,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_TTS_NORMALIZE_TEXT,
    CONF_TTS_SPEED,
    CONF_TTS_STREAM_AUDIO,
    CONF_TTS_STREAM_SENTENCES,
    CONF_TTS_VOICES,
    CONF_TTS_WORD_SUBSTITUTIONS,
    CONF_WEB_FETCH_BODY,
    CONF_WEB_FETCH_HEADERS,
    CONF_WEB_FETCH_URL,
    CONF_WEB_SEARCH_BODY,
    CONF_WEB_SEARCH_HEADERS,
    CONF_WEB_SEARCH_URL,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONTEXT_INJECTION_TEMPLATE,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_EVALUATE_NAME,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DEFAULT_TTS_NORMALIZE_TEXT,
    DEFAULT_TTS_STREAM_AUDIO,
    DEFAULT_TTS_STREAM_SENTENCES,
    DIALECT_CHAT,
    DIALECT_RESPONSES,
    DOMAIN,
    PLACEHOLDER_API_KEY,
    REASONING_EFFORT_OPTIONS,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_MAX_TOKENS,
    RECOMMENDED_STT_OPTIONS,
    RECOMMENDED_TEMPERATURE,
    RECOMMENDED_TOP_P,
    _LEGACY_PASS_USER_ID,
    _LEGACY_RECOMMENDED,
    expose_session_enabled,
    RECOMMENDED_TTS_OPTIONS,
    RECOMMENDED_TTS_SPEED,
    SECTION_ADVANCED,
    SECTION_CONTEXT_INJECTION,
    SECTION_GENERATION,
    SECTION_NAMES,
    SECTION_PERSONA,
    SECTION_API_TOOLS,
    SECTION_BEHAVIORAL_TOOLS,
    SECTION_REQUEST,
    SECTION_WEB_FETCH,
    SECTION_WEB_SEARCH,
    UI_USE_SERVER_DEFAULTS,
)
from .model_list import (
    async_fetch_audio_model_ids,
    async_fetch_decision_model_ids,
    async_fetch_image_model_ids,
    async_fetch_model_ids,
    async_fetch_transcription_model_ids,
    default_model,
    model_field,
)
from .url_util import (
    CredentialsInBaseURL,
    InvalidBaseURL,
    normalize_base_url,
    title_from_base_url,
)
from .voice_list import async_fetch_voices
from .yaml_util import YAMLError, dump_mapping, parse_mapping

_LOGGER = logging.getLogger(__name__)

STEP_REAUTH_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_BASE_URL): str,
        vol.Optional(CONF_API_KEY, default=""): str,
    }
)

# The user step additionally names the provider, since there is one entry per
# server and the host alone is a poor label. Reauth deliberately reuses the
# schema *without* the name: that step writes its input straight back into
# entry.data via data_updates, so a name field there would persist the title
# as connection data on every key rotation. Custom headers are likewise kept
# off reauth -- they are per-provider request metadata, not credentials, and
# reauth writing them back would clobber them whenever a key is rotated.
# base_url has no default: this layer talks to any OpenAI-shaped endpoint and
# assumes no vendor. The field description carries an example shape instead.
STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Optional(CONF_NAME, default=""): str,
        vol.Required(CONF_BASE_URL): str,
        vol.Optional(CONF_API_KEY, default=""): str,
        # Entry-level HTTP headers sent on every request. Collected with a
        # TemplateSelector (a code editor; the multiline TextSelector is a
        # plain textarea): a key: value mapping is far easier to read than
        # one "key=value" per line, and it validates at submit time instead of
        # at request time. Values may be Jinja templates with conversation_id
        # in scope; rendered per request. Stored as the YAML text itself --
        # registry labels are global objects, unfit for per-provider
        # connection data, and the typed text is a readable record.
        # TemplateSelector gives the code editor (the multiline TextSelector
        # is a plain textarea). The value is still the YAML text itself; the
        # editor highlights it and its preview resolves the Jinja values.
        vol.Optional(CONF_CUSTOM_HEADERS, default=""): TemplateSelector(),
    }
)

# The reconfigure step mirrors the create step's fields but never asks for a
# name (the title is the entry, not connection data) and only offers the fields
# worth changing.
STEP_RECONFIGURE_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_BASE_URL): str,
        vol.Optional(CONF_API_KEY, default=""): str,
        # Same YAML field as the create step (see there).
        # TemplateSelector gives the code editor (the multiline TextSelector
        # is a plain textarea). The value is still the YAML text itself; the
        # editor highlights it and its preview resolves the Jinja values.
        vol.Optional(CONF_CUSTOM_HEADERS, default=""): TemplateSelector(),
    }
)


def validate_yaml_field(raw: Any) -> str | None:
    """Form-error key when a YAML field is not a mapping, else None.

    The same grammar the runtime reads (yaml_util.parse_mapping), so a typo
    fails with an inline error instead of an opaque request failure later.
    """
    try:
        parse_mapping(raw)
    except YAMLError:
        return "invalid_yaml"
    return None


def validate_json_field(raw: str) -> str | None:
    """Form-error key when the fetch-body field is not a JSON object, else None.

    The template's {url} placeholder rides as a quoted string value, so the
    typed text must parse as JSON exactly as written — a bare {url} outside
    quotes fails here rather than at request time.
    """
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return "invalid_json"
    if not isinstance(parsed, dict):
        return "not_object"
    return None


def yaml_field_text(raw: Any) -> str:
    """Store the field's YAML text as typed; non-text shapes canonicalize."""
    if isinstance(raw, str):
        return raw.strip()
    return dump_mapping(parse_mapping(raw))


def yaml_prefill(stored: Any) -> str:
    """Editor text for stored field content (legacy pair lists render as YAML)."""
    if isinstance(stored, str):
        return stored
    return dump_mapping(parse_mapping(stored))


def custom_headers_field() -> Any:
    """The custom-headers schema entry for the first panel of any endpoint.

    Headers ride on every request this endpoint makes; provider-level
    headers are configured on the entry itself. The profile's values
    override the provider's by name (HTTP names are case-insensitive) and
    an empty value drops an inherited header.

    The default is empty, never the stored value: HA drops cleared
    optional fields from the submitted input, so a stored-value default
    would resurrect whatever the user just deleted and the field could
    never be cleared. Prefill comes from add_suggested_values_to_schema,
    which carries the stored text without blocking the clear.
    """
    return {
        vol.Optional(CONF_CUSTOM_HEADERS, default=""): TemplateSelector()
    }


def _field_name(key: Any) -> str:
    """The plain option key behind a schema marker (or a bare key)."""
    return str(key.schema if isinstance(key, vol.Marker) else key)


def _section_box(
    fields: VolDictType, options: Mapping[str, Any], *, fresh: bool
) -> Any:
    """A collapsible settings group (data_entry_flow.section).

    Collapse state is static per render — the frontend does not re-expand a
    section when its toggle is ticked — so a group opens when the profile is
    being configured fresh (the user deliberately reached it) or when it
    already carries stored values, and stays closed otherwise. The key itself
    is UI-only: nothing under it is ever stored.
    """
    configured = any(_field_name(key) in options for key in fields)
    return flow_section(
        vol.Schema(fields), {"collapsed": not (fresh or configured)}
    )


def _flatten_section_input(user_input: dict[str, Any]) -> dict[str, Any]:
    """Merge the nested section dicts the form submits back into flat keys.

    Storage, validation and the read path all keep the flat option shape;
    sections exist only on screen.
    """
    flat: dict[str, Any] = {}
    for key, value in user_input.items():
        if key in SECTION_NAMES and isinstance(value, Mapping):
            flat.update(value)
        else:
            flat[key] = value
    return flat


def _section_suggestions(
    step_schema: VolDictType, options: Mapping[str, Any]
) -> dict[str, Any]:
    """Fold flat stored values under their section keys.

    add_suggested_values_to_schema recurses a section only when the suggested
    mapping carries a dict under the section key, so the flat stored shape
    must be nested to prefill section fields.
    """
    suggested = dict(options)
    for key, value in step_schema.items():
        name = _field_name(key)
        if isinstance(value, flow_section):
            inner = {
                _field_name(inner_key): options[_field_name(inner_key)]
                for inner_key in value.schema.schema
                if _field_name(inner_key) in options
            }
            if inner:
                suggested[name] = inner
    return suggested


def process_custom_headers(
    user_input: dict[str, Any], options: dict[str, Any], errors: dict[str, str]
) -> None:
    """Validate the custom-headers field and normalize what is stored.

    Malformed YAML fails the form (the typed text survives for the retry);
    an empty mapping stores nothing — clearing the field removes whatever
    was stored before, like every unset-means-nothing field here.
    """
    if CONF_CUSTOM_HEADERS in user_input:
        if error := validate_yaml_field(user_input[CONF_CUSTOM_HEADERS]):
            errors[CONF_CUSTOM_HEADERS] = error
        user_input[CONF_CUSTOM_HEADERS] = yaml_field_text(
            user_input[CONF_CUSTOM_HEADERS]
        )
    if not parse_mapping(user_input.get(CONF_CUSTOM_HEADERS)):
        user_input.pop(CONF_CUSTOM_HEADERS, None)
        options.pop(CONF_CUSTOM_HEADERS, None)


async def validate_input(hass: HomeAssistant, data: dict[str, Any]) -> None:
    """Validate the user input allows us to connect.

    Data has the keys from STEP_USER_DATA_SCHEMA with values provided by the user.
    """
    data[CONF_BASE_URL] = normalize_base_url(data[CONF_BASE_URL])
    client = openai.AsyncOpenAI(
        api_key=data.get(CONF_API_KEY) or PLACEHOLDER_API_KEY,
        base_url=data[CONF_BASE_URL],
        http_client=get_async_client(hass),
    )
    await client.models.list(timeout=10.0)


class OpenAIConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Assist OpenAI-Compatible."""

    VERSION = 2
    MINOR_VERSION = 10

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""

        errors: dict[str, str] = {}

        if user_input is not None:
            # Validate the YAML field up front: a malformed mapping re-shows
            # the form with an inline error and never reaches the network.
            if CONF_CUSTOM_HEADERS in user_input:
                if error := validate_yaml_field(user_input[CONF_CUSTOM_HEADERS]):
                    errors[CONF_CUSTOM_HEADERS] = error
                user_input[CONF_CUSTOM_HEADERS] = yaml_field_text(
                    user_input[CONF_CUSTOM_HEADERS]
                )
            # Deliberately no _async_abort_entries_match(): one entry per
            # provider-side key, or a second entry against the same server kept
            # for a different purpose, are legitimate setups. Duplicate entries
            # are the user's call to make.
            if not errors:
                try:
                    await validate_input(self.hass, user_input)
                except CredentialsInBaseURL:
                    errors["base"] = "credentials_in_url"
                except InvalidBaseURL:
                    errors["base"] = "invalid_base_url"
                except openai.APIConnectionError:
                    errors["base"] = "cannot_connect"
                except openai.AuthenticationError:
                    errors["base"] = "invalid_auth"
                except Exception:
                    _LOGGER.exception("Unexpected exception")
                    errors["base"] = "unknown"
            if not errors:
                if self.source == SOURCE_REAUTH:
                    return self.async_update_reload_and_abort(
                        self._get_reauth_entry(), data_updates=user_input
                    )
                name = (user_input.pop(CONF_NAME, "") or "").strip()
                # "Off stores nothing": headers that parse to an empty mapping
                # are not persisted, so the entry only records what is set.
                if not parse_mapping(user_input.get(CONF_CUSTOM_HEADERS)):
                    user_input.pop(CONF_CUSTOM_HEADERS, None)
                return self.async_create_entry(
                    title=name or title_from_base_url(user_input[CONF_BASE_URL]),
                    data=user_input,
                )

        # A failed submit re-renders the form with what was typed, not an
        # empty shell: the field text goes back verbatim.
        suggested = user_input

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, suggested
            ),
            errors=errors,
            description_placeholders={
                "instructions_url": "https://github.com/tonymorello/ha-assist-openai-compatible#configuration",
            },
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Allow editing the endpoint after an entry is created.

        Reuses the same validation as the entry flow: only base_url, api_key
        (optional; a blank value keeps the entry's current key) and custom
        headers are offered.
        """
        errors: dict[str, str] = {}
        entry = self._get_reconfigure_entry()

        if user_input is not None:
            data_updates = dict(user_input)
            if CONF_CUSTOM_HEADERS in data_updates:
                if error := validate_yaml_field(data_updates[CONF_CUSTOM_HEADERS]):
                    errors[CONF_CUSTOM_HEADERS] = error
                data_updates[CONF_CUSTOM_HEADERS] = yaml_field_text(
                    data_updates[CONF_CUSTOM_HEADERS]
                )
            else:
                # Field omitted == the user cleared the header field: the browser
                # resubmits whatever the form displayed, and empty text arrives
                # as an omitted field. Write "" so the partial update overwrites
                # the stored text; leaving the key absent would preserve it.
                # The runtime treats "" and absent identically.
                data_updates[CONF_CUSTOM_HEADERS] = ""
            # A blank api_key means "keep what's already there".
            if not data_updates.get(CONF_API_KEY):
                data_updates.pop(CONF_API_KEY, None)
            if not errors:
                try:
                    data_updates[CONF_BASE_URL] = normalize_base_url(
                        data_updates[CONF_BASE_URL]
                    )
                    # A blank key means "keep the stored one", so validation must
                    # use it: checking against the placeholder would report
                    # invalid_auth for any server that requires authentication,
                    # contradicting the field's own help text. Normalize in place
                    # first so the stored data keeps the validated URL.
                    validate_data = dict(data_updates)
                    if not validate_data.get(CONF_API_KEY):
                        validate_data[CONF_API_KEY] = entry.data.get(
                            CONF_API_KEY, ""
                        )
                    await validate_input(self.hass, validate_data)
                except CredentialsInBaseURL:
                    errors["base"] = "credentials_in_url"
                except InvalidBaseURL:
                    errors["base"] = "invalid_base_url"
                except openai.APIConnectionError:
                    errors["base"] = "cannot_connect"
                except openai.AuthenticationError:
                    errors["base"] = "invalid_auth"
                except Exception:
                    _LOGGER.exception("Unexpected exception")
                    errors["base"] = "unknown"
            if not errors:
                return self.async_update_reload_and_abort(
                    entry,
                    data_updates=data_updates,
                )

        suggested = {
            CONF_BASE_URL: entry.data.get(CONF_BASE_URL, ""),
            CONF_API_KEY: entry.data.get(CONF_API_KEY, ""),
        }
        if entry.data.get(CONF_CUSTOM_HEADERS):
            # Prefill with the stored YAML text (legacy pair lists render as YAML).
            suggested[CONF_CUSTOM_HEADERS] = yaml_prefill(
                entry.data[CONF_CUSTOM_HEADERS]
            )
        if user_input is not None:
            # A failed validation must re-show what was typed, not the stored
            # connection data: a rejected key or URL returning as the old
            # value reads like the edit was never made. An empty key still
            # falls back to the stored one -- blank means "keep as is" (see
            # the user_input branch above).
            suggested[CONF_BASE_URL] = user_input.get(
                CONF_BASE_URL, suggested[CONF_BASE_URL]
            )
            suggested[CONF_API_KEY] = (
                user_input.get(CONF_API_KEY) or suggested[CONF_API_KEY]
            )
            if CONF_CUSTOM_HEADERS in user_input:
                # Re-show what was typed; non-text shapes canonicalize so
                # either shape re-renders correctly.
                suggested[CONF_CUSTOM_HEADERS] = yaml_field_text(
                    user_input[CONF_CUSTOM_HEADERS]
                )
            else:
                # HA strips empty text fields from the submit, and what the
                # form displayed is what the browser sends back -- so an
                # omitted header field means the user deliberately cleared
                # it. Re-showing the stored headers after that reads as the
                # deletion being ignored, and it would be: the success path
                # treats this same omission as clearing (see the user_input
                # branch above).
                suggested[CONF_CUSTOM_HEADERS] = ""

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                STEP_RECONFIGURE_DATA_SCHEMA, suggested
            ),
            errors=errors,
            description_placeholders={
                "instructions_url": "https://github.com/tonymorello/ha-assist-openai-compatible#configuration",
            },
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Perform reauth upon an API authentication error."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Dialog that informs the user that reauth is required."""
        if not user_input:
            return self.async_show_form(
                step_id="reauth_confirm",
                data_schema=self.add_suggested_values_to_schema(
                    STEP_REAUTH_DATA_SCHEMA, self._get_reauth_entry().data
                ),
            )

        return await self.async_step_user(user_input)

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this integration."""
        return {
            "conversation": OpenAISubentryFlowHandler,
            "ai_task_data": OpenAISubentryFlowHandler,
            "stt": OpenAISubentrySTTFlowHandler,
            "tts": OpenAISubentryTTSFlowHandler,
            "ai_task_evaluate": OpenAISubentryEvaluateFlowHandler,
        }


class OpenAISubentryFlowHandler(ConfigSubentryFlow):
    """Flow for managing agent subentries."""

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    @property
    def _retain_input(self) -> dict[str, Any]:
        """Fields the user deliberately cleared on this flow instance.

        HA drops empty inputs from user_input, so a cleared field reads like
        "untouched" and the suggested-value fallback would resurrect its
        default text on the next render. Recording the clear makes the next
        render show the emptiness the user left. Lives for the flow only.
        """
        retain = getattr(self, "_retained_input", None)
        if retain is None:
            retain = self._retained_input = {}
        return retain

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a subentry."""
        if self._subentry_type == "ai_task_data":
            self.options = RECOMMENDED_AI_TASK_OPTIONS.copy()
        else:
            self.options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Model settings: endpoint, model, persona, caps, request envelope.

        The wire dialect, the model picker, the persona, the output cap, the
        history window and everything this profile adds to every request
        (conversation id, headers, body parameters) answer one question: what
        leaves Home Assistant, and how much of it. The old "recommended model
        settings" shortcut is gone — generation is decided explicitly on the
        next screen, so there is nothing left to shortcut.
        """
        # abort if entry is not loaded
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options

        step_schema: VolDictType = {}

        if self._is_new:
            if self._subentry_type == "ai_task_data":
                default_name = DEFAULT_AI_TASK_NAME
            else:
                default_name = DEFAULT_CONVERSATION_NAME
            step_schema[vol.Required(CONF_NAME, default=default_name)] = str

        # Wire dialect first: the wire the profile speaks shapes how the rest
        # of the wizard reads. The Responses API shape is this layer's native
        # language; Chat Completions serves endpoints that never grew
        # /v1/responses (llama.cpp-class servers, older vLLM). Per-profile,
        # so one gateway can front endpoints of different ages.
        step_schema[
            vol.Optional(
                CONF_API_DIALECT,
                default=options.get(CONF_API_DIALECT, DIALECT_RESPONSES),
            )
        ] = SelectSelector(
            SelectSelectorConfig(
                options=[DIALECT_RESPONSES, DIALECT_CHAT],
                mode=SelectSelectorMode.DROPDOWN,
                translation_key=CONF_API_DIALECT,
            )
        )

        # The model belongs on the first screen. Picking one is the entire
        # point of adding an endpoint: the dropdown lists what the endpoint
        # actually serves (or accepts a typed name when it lists nothing).
        model_ids = await async_fetch_model_ids(self._get_entry().runtime_data)
        step_schema[
            vol.Optional(CONF_CHAT_MODEL, default=default_model(model_ids))
        ] = model_field(model_ids)

        if self._subentry_type == "ai_task_data":
            # Image generation is opt-in: no default model, the picker lists
            # what the endpoint actually serves (like TTS does), and the task
            # only advertises GENERATE_IMAGE once a model is chosen. It sits
            # beside the chat model because it is a model choice.
            image_model_ids = await async_fetch_image_model_ids(
                self._get_entry().runtime_data
            )
            step_schema[
                vol.Optional(
                    CONF_IMAGE_MODEL, default=options.get(CONF_IMAGE_MODEL)
                )
            ] = vol.Any(None, model_field(image_model_ids))

        if self._subentry_type == "conversation":
            # Persona is worth reading once, not on every screen: the
            # instructions ride in a group that opens only when they already
            # carry a stored value. The tool surface moved out of this box to
            # the tools screen, where the tools it enables live.
            step_schema[vol.Optional(SECTION_PERSONA)] = _section_box(
                {
                    vol.Optional(
                        CONF_PROMPT,
                        description={
                            "suggested_value": options.get(
                                CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT
                            )
                        },
                    ): TemplateSelector(),
                },
                options,
                fresh=False,
            )
            # Local intents first: Home Assistant's own intent pipeline gets
            # the hop before this profile's model unless turned off. Default
            # on; a default stores nothing.
            step_schema[
                vol.Optional(
                    CONF_LOCAL_INTENTS_FIRST,
                    default=options.get(CONF_LOCAL_INTENTS_FIRST, True),
                )
            ] = BooleanSelector()

        # The output cap bounds cost on every generation; it reads beside the
        # model it bounds.
        step_schema[
            vol.Optional(
                CONF_MAX_TOKENS,
                default=options.get(CONF_MAX_TOKENS, RECOMMENDED_MAX_TOKENS),
            )
        ] = int

        if self._subentry_type == "conversation":
            # History trim: send at most N previous conversation rounds
            # (tool rounds stay intact, the current request always rides).
            # Blank = full history; 0 = current round only. The absence of
            # the key IS the off state, so the field carries no default.
            step_schema[vol.Optional(CONF_MAX_HISTORY_ROUNDS)] = NumberSelector(
                NumberSelectorConfig(min=0, max=48, step=1, mode="box")
            )

        # Request Parameters: everything this profile adds to every request
        # the endpoint serves — the conversation id on the wire, the headers
        # this profile overrides at the provider, the body parameters. One
        # box because they share one job.
        request_fields: VolDictType = {}
        if self._subentry_type == "conversation":
            request_fields[
                vol.Optional(
                    CONF_PASS_SESSION_ID,
                    default=options.get(CONF_PASS_SESSION_ID, False),
                )
            ] = BooleanSelector()
        request_fields.update(custom_headers_field())
        request_fields[
            vol.Optional(
                CONF_REQUEST_PARAMETERS,
                description={
                    "suggested_value": yaml_field_text(
                        options.get(CONF_REQUEST_PARAMETERS)
                    )
                },
            )
        ] = TemplateSelector()
        step_schema[vol.Optional(SECTION_REQUEST)] = _section_box(
            request_fields, options, fresh=False
        )

        errors: dict[str, str] = {}

        if user_input is not None:
            user_input = _flatten_section_input(user_input)

            if self._is_new and not user_input.get(CONF_NAME):
                errors[CONF_NAME] = "empty_name"

            # Only a Chat Completions profile stores its dialect; the default
            # dialect stores nothing, so created and migrated profiles keep one
            # minimal options shape ("unset stores nothing", as everywhere
            # else in this flow). Removal must clear the stored options too:
            # on reconfigure `options` starts from the saved data, and the
            # save writes merged options — popping only from user_input lets a
            # stored 'chat' survive a save back to Responses.
            if user_input.get(CONF_API_DIALECT, DIALECT_RESPONSES) == DIALECT_RESPONSES:
                user_input.pop(CONF_API_DIALECT, None)
                options.pop(CONF_API_DIALECT, None)

            # Merge before validating: a step that re-renders after an error
            # suggests from `options`, so an unmerged submit reappears as
            # defaults -- the rejected model and the prompt would vanish.
            # Merging first makes the error path show exactly what was
            # submitted.
            options.update(user_input)

            # HA drops empty optional inputs from user_input, so clearing the
            # persona would otherwise leave the previously stored instructions
            # in place. "Unset stores nothing": remove from options too
            # (options is already merged above).
            if not user_input.get(CONF_PROMPT):
                options.pop(CONF_PROMPT, None)
                self._retain_input[CONF_PROMPT] = ""
            if CONF_IMAGE_MODEL in user_input and not user_input.get(CONF_IMAGE_MODEL):
                options.pop(CONF_IMAGE_MODEL, None)
            process_custom_headers(user_input, options, errors)

            # Body parameters: a malformed mapping re-shows the form with an
            # inline error; an empty one stores nothing.
            if CONF_REQUEST_PARAMETERS in user_input:
                if error := validate_yaml_field(user_input[CONF_REQUEST_PARAMETERS]):
                    errors[CONF_REQUEST_PARAMETERS] = error
                user_input[CONF_REQUEST_PARAMETERS] = yaml_field_text(
                    user_input[CONF_REQUEST_PARAMETERS]
                )
            if not parse_mapping(user_input.get(CONF_REQUEST_PARAMETERS)):
                user_input.pop(CONF_REQUEST_PARAMETERS, None)
                options.pop(CONF_REQUEST_PARAMETERS, None)
                self._retain_input[CONF_REQUEST_PARAMETERS] = ""

            # Default-on toggle: store only a deliberate opt-out.
            if user_input.get(CONF_LOCAL_INTENTS_FIRST, True):
                options.pop(CONF_LOCAL_INTENTS_FIRST, None)
            # The conversation id toggle rides only when on.
            if not user_input.get(CONF_PASS_SESSION_ID, False):
                options.pop(CONF_PASS_SESSION_ID, None)
            # Trim: int-typed as written — 0 is a real choice and an absent
            # key is the off state, nothing to drop.
            if CONF_MAX_HISTORY_ROUNDS in options:
                options[CONF_MAX_HISTORY_ROUNDS] = int(options[CONF_MAX_HISTORY_ROUNDS])

            if not errors:
                return await self.async_step_turn_settings()

        suggested = dict(options)
        suggested.update(self._retain_input)
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), _section_suggestions(step_schema, suggested)
            ),
            errors=errors,
        )

    async def async_step_turn_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Turn settings: sampling and per-request context injection.

        Generation is explicit now. "Use server defaults" is the honest
        answer to what the endpoint does when we send nothing: checked (the
        default) sends neither top_p nor temperature and drops any stored
        ones; unchecked sends exactly what you typed. Nothing guesses on the
        profile's behalf anymore — the old recommended shortcut stopped
        applying when this screen grew the checkbox.
        """
        options = self.options
        errors: dict[str, str] = {}

        # The checkbox state derives from the presence of stored sampling
        # values; it is never stored itself, so "server decides" leaves the
        # profile minimal in exactly the way it reads at request time.
        server_defaults = not (
            options.get(CONF_TEMPERATURE) is not None
            or options.get(CONF_TOP_P) is not None
        )

        step_schema: VolDictType = {
            vol.Optional(SECTION_GENERATION): _section_box(
                {
                    vol.Optional(
                        UI_USE_SERVER_DEFAULTS, default=server_defaults
                    ): BooleanSelector(),
                    # The typed values keep the API defaults as their
                    # starting point; they only reach the wire when the
                    # checkbox is off, and then exactly as written.
                    vol.Optional(
                        CONF_TOP_P,
                        default=options.get(CONF_TOP_P, RECOMMENDED_TOP_P),
                    ): NumberSelector(NumberSelectorConfig(min=0, max=1, step=0.05)),
                    vol.Optional(
                        CONF_TEMPERATURE,
                        default=options.get(CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE),
                    ): NumberSelector(NumberSelectorConfig(min=0, max=2, step=0.05)),
                },
                options,
                fresh=False,
            ),
        }

        if self._subentry_type == "conversation":
            # Context injection only makes sense for a live agent: the
            # template is rendered per request and inserted just before the
            # final user message. Session exposure belongs here for the same
            # reason — it is about what this turn's templates can see.
            step_schema[vol.Optional(SECTION_CONTEXT_INJECTION)] = _section_box(
                {
                    vol.Optional(
                        CONF_CONTENT_INJECTION_METHOD, default="off"
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=list(CONF_CONTENT_INJECTION_ROLES),
                            translation_key=CONF_CONTENT_INJECTION_METHOD,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_CONTEXT_INJECTION_TEMPLATE,
                        description={
                            "suggested_value": options.get(
                                CONF_CONTEXT_INJECTION_TEMPLATE,
                                DEFAULT_CONTEXT_INJECTION_TEMPLATE,
                            )
                        },
                    ): TemplateSelector(),
                    vol.Optional(
                        CONF_EXPOSE_SESSION_DATA,
                        # Legacy pass_user_id profiles read as exposed until
                        # the form is saved again, then the old key is dropped
                        # for good on the final save.
                        default=expose_session_enabled(options),
                    ): BooleanSelector(),
                },
                options,
                fresh=False,
            )

        if user_input is not None:
            user_input = _flatten_section_input(user_input)

            def drop(key: str) -> None:
                user_input.pop(key, None)
                options.pop(key, None)

            # Sampling: server defaults drop both stored values and what the
            # form shows; explicit mode stores exactly what was typed, even
            # values that happen to equal an API default — the choice is the
            # point.
            if user_input.get(UI_USE_SERVER_DEFAULTS, True):
                drop(CONF_TOP_P)
                drop(CONF_TEMPERATURE)
            else:
                options[CONF_TOP_P] = user_input.get(CONF_TOP_P, RECOMMENDED_TOP_P)
                options[CONF_TEMPERATURE] = user_input.get(
                    CONF_TEMPERATURE, RECOMMENDED_TEMPERATURE
                )
            user_input.pop(UI_USE_SERVER_DEFAULTS, None)

            # "off" means no stored keys -- the read path treats a missing
            # method as off, so a profile's config only ever records an
            # injection that is actually on.
            if user_input.get(CONF_CONTENT_INJECTION_METHOD, "off") == "off":
                drop(CONF_CONTENT_INJECTION_METHOD)
                drop(CONF_CONTEXT_INJECTION_TEMPLATE)
            if not user_input.get(CONF_EXPOSE_SESSION_DATA):
                drop(CONF_EXPOSE_SESSION_DATA)

            options.update(user_input)

            # HA drops an empty optional template from user_input, so
            # clearing the injection template would otherwise leave the
            # previous one stored. The default template is not stored either:
            # the read path supplies it when the method is on.
            if not user_input.get(CONF_CONTEXT_INJECTION_TEMPLATE):
                options.pop(CONF_CONTEXT_INJECTION_TEMPLATE, None)
                self._retain_input[CONF_CONTEXT_INJECTION_TEMPLATE] = ""

            if not errors:
                if self._subentry_type == "conversation":
                    return await self.async_step_tools_settings()
                return await self.async_step_reasoning_settings()

        suggested = dict(options)
        suggested.update(self._retain_input)
        return self.async_show_form(
            step_id="turn_settings",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), _section_suggestions(step_schema, suggested)
            ),
            errors=errors,
        )

    async def async_step_tools_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Tools settings: the tool-loop budget, Home Assistant's own tools,
        the behavioral tools, and the built-in web tools.

        Reached only by conversation profiles. The web tools are off by
        default and each enabled one requires its endpoint, so a profile
        records a backend only when it actually uses one. The backends are
        user-chosen: any search service answering the URL template with a
        JSON results list, any fetch service answering with readable text.
        """
        options = self.options
        errors: dict[str, str] = {}

        hass_apis: list[SelectOptionDict] = [
            SelectOptionDict(
                label=api.name,
                value=api.id,
            )
            for api in llm.async_get_apis(self.hass)
        ]
        if suggested_llm_apis := options.get(CONF_LLM_HASS_API):
            if isinstance(suggested_llm_apis, str):
                suggested_llm_apis = [suggested_llm_apis]
            valid_apis = {api.id for api in llm.async_get_apis(self.hass)}
            options[CONF_LLM_HASS_API] = [
                api for api in suggested_llm_apis if api in valid_apis
            ]

        step_schema: VolDictType = {
            # Hard ceiling on tool-loop iterations per request. The
            # prompt asks for frugality; this enforces it regardless
            # of whether the model listens. Only deviations from the
            # default are stored.
            vol.Optional(
                CONF_MAX_TOOL_CALLS,
                default=options.get(CONF_MAX_TOOL_CALLS, DEFAULT_MAX_TOOL_CALLS),
            ): NumberSelector(NumberSelectorConfig(min=1, max=50, step=1)),
            # Home Assistant's own tool surface: what this agent can touch
            # natively (device control, the core API, installed skill APIs).
            # It sits on the tools screen because it is the tools list
            # itself, not part of the persona.
            vol.Optional(CONF_LLM_HASS_API): SelectSelector(
                SelectSelectorConfig(options=hass_apis, multiple=True)
            ),
            vol.Optional(SECTION_BEHAVIORAL_TOOLS): _section_box(
                {
                    vol.Optional(
                        CONF_ENABLE_SILENT_RESPONSES,
                        default=options.get(CONF_ENABLE_SILENT_RESPONSES, True),
                    ): BooleanSelector(),
                    vol.Optional(
                        CONF_ENABLE_FOLLOW_UP,
                        default=options.get(CONF_ENABLE_FOLLOW_UP, True),
                    ): BooleanSelector(),
                    vol.Optional(
                        CONF_ALWAYS_FOLLOW_UP,
                        default=options.get(CONF_ALWAYS_FOLLOW_UP, False),
                    ): BooleanSelector(),
                },
                options,
                fresh=self._is_new,
            ),
            vol.Optional(SECTION_API_TOOLS): _section_box(
                {
                    vol.Optional(
                        CONF_ENABLE_CALL_API,
                        default=options.get(CONF_ENABLE_CALL_API, False),
                    ): BooleanSelector(),
                    # Private and loopback targets are refused unless the user
                    # opens this: a general HTTP tool without the guard lets
                    # the agent probe every service on the LAN.
                    vol.Optional(
                        CONF_ALLOW_INTERNAL_URLS,
                        default=options.get(CONF_ALLOW_INTERNAL_URLS, False),
                    ): BooleanSelector(),
                },
                options,
                fresh=self._is_new,
            ),
            # Each web tool is a box complete in itself: its toggle,
            # endpoint, headers and body. Request templates: {query} /
            # {url} are percent-encoded at call time; without a body the
            # request is a GET on the URL template, and a body (with
            # {query} / {url} as string values) turns it into a POST to
            # a converter-style API. Headers per tool: different backends
            # carry different credentials; the model endpoint's custom
            # headers deliberately stay with the model provider. Endpoints
            # render even while the matching tool is off so an existing
            # one stays visible — enabling the tool on this same submit
            # does not lose it.
            vol.Optional(SECTION_WEB_SEARCH): _section_box(
                {
                    vol.Optional(
                        CONF_ENABLE_WEB_SEARCH,
                        default=options.get(CONF_ENABLE_WEB_SEARCH, False),
                    ): BooleanSelector(),
                    vol.Optional(
                        CONF_WEB_SEARCH_URL,
                        description={"suggested_value": options.get(CONF_WEB_SEARCH_URL, "")},
                    ): TextSelector(),
                    vol.Optional(
                        CONF_WEB_SEARCH_HEADERS,
                        default=yaml_prefill(options.get(CONF_WEB_SEARCH_HEADERS, "")),
                    ): TemplateSelector(),
                    vol.Optional(
                        CONF_WEB_SEARCH_BODY,
                        description={"suggested_value": options.get(CONF_WEB_SEARCH_BODY, "")},
                    ): TemplateSelector(),
                },
                options,
                fresh=self._is_new,
            ),
            vol.Optional(SECTION_WEB_FETCH): _section_box(
                {
                    vol.Optional(
                        CONF_ENABLE_WEB_FETCH,
                        default=options.get(CONF_ENABLE_WEB_FETCH, False),
                    ): BooleanSelector(),
                    vol.Optional(
                        CONF_WEB_FETCH_URL,
                        description={"suggested_value": options.get(CONF_WEB_FETCH_URL, "")},
                    ): TextSelector(),
                    vol.Optional(
                        CONF_WEB_FETCH_HEADERS,
                        default=yaml_prefill(options.get(CONF_WEB_FETCH_HEADERS, "")),
                    ): TemplateSelector(),
                    vol.Optional(
                        CONF_WEB_FETCH_BODY,
                        description={"suggested_value": options.get(CONF_WEB_FETCH_BODY, "")},
                    ): TemplateSelector(),
                },
                options,
                fresh=self._is_new,
            ),
        }

        if user_input is not None:
            user_input = _flatten_section_input(user_input)

            def drop(key: str) -> None:
                user_input.pop(key, None)
                options.pop(key, None)

            # NumberSelector hands floats; the cap is an int and range()
            # rejects floats. Store the deviation as a number, then drop it
            # if it equals the default.
            if CONF_MAX_TOOL_CALLS in user_input:
                user_input[CONF_MAX_TOOL_CALLS] = int(user_input[CONF_MAX_TOOL_CALLS])
            if user_input.get(CONF_MAX_TOOL_CALLS, DEFAULT_MAX_TOOL_CALLS) == DEFAULT_MAX_TOOL_CALLS:
                drop(CONF_MAX_TOOL_CALLS)

            if user_input.get(CONF_LLM_HASS_API) is None:
                user_input.pop(CONF_LLM_HASS_API, None)

            # Off means nothing stored, and an enabled tool must name its
            # endpoint — the read path has no provider to fall back on.
            if user_input.get(CONF_ENABLE_WEB_SEARCH):
                url = (user_input.get(CONF_WEB_SEARCH_URL) or "").strip()
                if not url:
                    errors[CONF_WEB_SEARCH_URL] = "missing_endpoint"
                user_input[CONF_WEB_SEARCH_URL] = url
                body = (user_input.get(CONF_WEB_SEARCH_BODY) or "").strip()
                if body:
                    if error := validate_json_field(body):
                        errors[CONF_WEB_SEARCH_BODY] = error
                    user_input[CONF_WEB_SEARCH_BODY] = body
                else:
                    drop(CONF_WEB_SEARCH_BODY)
            else:
                drop(CONF_ENABLE_WEB_SEARCH)
                drop(CONF_WEB_SEARCH_URL)
                drop(CONF_WEB_SEARCH_BODY)
                drop(CONF_WEB_SEARCH_HEADERS)
            if user_input.get(CONF_ENABLE_WEB_FETCH):
                url = (user_input.get(CONF_WEB_FETCH_URL) or "").strip()
                if not url:
                    errors[CONF_WEB_FETCH_URL] = "missing_endpoint"
                user_input[CONF_WEB_FETCH_URL] = url
                body = (user_input.get(CONF_WEB_FETCH_BODY) or "").strip()
                if body:
                    if error := validate_json_field(body):
                        errors[CONF_WEB_FETCH_BODY] = error
                    user_input[CONF_WEB_FETCH_BODY] = body
                else:
                    drop(CONF_WEB_FETCH_BODY)
            else:
                drop(CONF_ENABLE_WEB_FETCH)
                drop(CONF_WEB_FETCH_URL)
                drop(CONF_WEB_FETCH_BODY)
                drop(CONF_WEB_FETCH_HEADERS)
            if not user_input.get(CONF_ENABLE_CALL_API):
                drop(CONF_ENABLE_CALL_API)
            if not user_input.get(CONF_ALLOW_INTERNAL_URLS):
                drop(CONF_ALLOW_INTERNAL_URLS)
            # Per-tool headers: with the matching tool off there is nothing
            # for them to ride on, and an empty mapping is never stored.
            for headers_key in (CONF_WEB_SEARCH_HEADERS, CONF_WEB_FETCH_HEADERS):
                if headers_key in user_input:
                    if error := validate_yaml_field(user_input[headers_key]):
                        errors[headers_key] = error
                    user_input[headers_key] = yaml_field_text(
                        user_input[headers_key]
                    )
                if not parse_mapping(user_input.get(headers_key)):
                    drop(headers_key)

            options.update(user_input)

            # Clearing all APIs submits no key at all (HA drops empty
            # multi-selects); the previously stored list must go with it.
            if CONF_LLM_HASS_API in options and CONF_LLM_HASS_API not in user_input:
                options.pop(CONF_LLM_HASS_API)

            # Tool toggles default to on: store only an explicit opt-out.
            if user_input.get(CONF_ENABLE_SILENT_RESPONSES, True):
                drop(CONF_ENABLE_SILENT_RESPONSES)
            if user_input.get(CONF_ENABLE_FOLLOW_UP, True):
                drop(CONF_ENABLE_FOLLOW_UP)
            if not user_input.get(CONF_ALWAYS_FOLLOW_UP):
                drop(CONF_ALWAYS_FOLLOW_UP)

            if not errors:
                return await self.async_step_reasoning_settings()

        suggested = dict(options)
        for headers_key in (CONF_WEB_SEARCH_HEADERS, CONF_WEB_FETCH_HEADERS):
            if suggested.get(headers_key):
                suggested[headers_key] = yaml_prefill(suggested[headers_key])
        return self.async_show_form(
            step_id="tools_settings",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), _section_suggestions(step_schema, suggested)
            ),
            errors=errors,
            # The frontend localizes descriptions through IntlMessageFormat,
            # which throws on any brace token it cannot resolve. Supply the
            # template placeholders as themselves so they render literally.
            description_placeholders={
                "query": "{query}",
                "url": "{url}",
            },
        )

    async def async_step_reasoning_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reasoning settings: how much the model thinks, and when.

        Reasoning effort is the only reasoning knob of the shape, offered for
        any model: gateway aliases hide the real model, so names cannot gate
        it. "default" sends nothing (the server's own default applies); "off"
        explicitly disables thinking on models that support it. The remaining
        values pass through verbatim — a server that does not know one
        rejects the request visibly rather than us guessing what it meant.
        """
        options = self.options
        errors: dict[str, str] = {}

        step_schema: VolDictType = {
            vol.Optional(
                CONF_REASONING_EFFORT,
                default=options.get(CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT),
            ): SelectSelector(
                SelectSelectorConfig(
                    options=REASONING_EFFORT_OPTIONS,
                    translation_key=CONF_REASONING_EFFORT,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
        }

        if self._subentry_type == "conversation":
            # Reasoning behaviour travels with the reasoning knob itself.
            step_schema.update(
                {
                    # Reasoning is kept on the first request of a turn only;
                    # follow-up tool-loop requests send it disabled. Backends
                    # that reject the disable fall back to the configured value.
                    vol.Optional(
                        CONF_REASONING_ONLY_FIRST,
                        default=options.get(CONF_REASONING_ONLY_FIRST, False),
                    ): BooleanSelector(),
                }
            )
            if options.get(CONF_API_DIALECT, DIALECT_RESPONSES) == DIALECT_CHAT:
                # Chat-dialect only: replay earlier turns' thinking as
                # reasoning_content. On by default (Qwen3-class llama.cpp
                # builds expect it); off for servers that reject the field.
                step_schema[
                    vol.Optional(
                        CONF_INCLUDE_PRIOR_THINKING,
                        default=options.get(CONF_INCLUDE_PRIOR_THINKING, True),
                    )
                ] = BooleanSelector()

        if user_input is not None:
            # "default" sends nothing: store only a deliberate choice.
            if user_input.get(CONF_REASONING_EFFORT, DEFAULT_REASONING_EFFORT) == DEFAULT_REASONING_EFFORT:
                user_input.pop(CONF_REASONING_EFFORT, None)
                options.pop(CONF_REASONING_EFFORT, None)
            # Thinking toggles: off / default-on store nothing (a field not
            # submitted reads as its default, as elsewhere in this flow).
            if not user_input.get(CONF_REASONING_ONLY_FIRST, False):
                user_input.pop(CONF_REASONING_ONLY_FIRST, None)
                options.pop(CONF_REASONING_ONLY_FIRST, None)
            if user_input.get(CONF_INCLUDE_PRIOR_THINKING, True):
                user_input.pop(CONF_INCLUDE_PRIOR_THINKING, None)
                options.pop(CONF_INCLUDE_PRIOR_THINKING, None)

            options.update(user_input)

            # Retired toggles leave for good on the profile's final save:
            # pass_user_id (replaced by expose_session_data, mapped on read
            # until now) and recommended (the auto-defaults shortcut this
            # wizard replaced with explicit controls).
            options.pop(_LEGACY_PASS_USER_ID, None)
            options.pop(_LEGACY_RECOMMENDED, None)

            if not errors:
                if self._is_new:
                    return self.async_create_entry(
                        title=options.pop(CONF_NAME),
                        data=options,
                    )
                return self.async_update_and_abort(
                    self._get_entry(),
                    self._get_reconfigure_subentry(),
                    data=options,
                )

        return self.async_show_form(
            step_id="reasoning_settings",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), options
            ),
            errors=errors,
        )

class OpenAISubentrySTTFlowHandler(ConfigSubentryFlow):
    """Flow for managing STT subentries."""

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a subentry."""
        self.options = RECOMMENDED_STT_OPTIONS.copy()
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage initial options."""
        # abort if entry is not loaded
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options
        errors: dict[str, str] = {}

        step_schema: VolDictType = {}

        if self._is_new:
            step_schema[vol.Required(CONF_NAME, default=DEFAULT_STT_NAME)] = str

        # Ask the provider which of its models can transcribe audio; an
        # endpoint that describes none still accepts a typed name.
        stt_model_ids = await async_fetch_transcription_model_ids(
            self._get_entry().runtime_data
        )
        step_schema.update(
            {
                vol.Optional(
                    CONF_PROMPT,
                    description={
                        # Show only what the profile actually stores. The
                        # built-in default is applied at request time and
                        # must not prefill the field: pre-suggesting it made
                        # a cleared prompt look un-saved (the field re-showed
                        # default text on reopen, 2026-12-23), and it is how
                        # the default ended up stored on profiles nobody
                        # asked to customize.
                        "suggested_value": options.get(CONF_PROMPT, "")
                    },
                ): TextSelector(
                    TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
                ),
                vol.Optional(
                    CONF_CHAT_MODEL, default=default_model(stt_model_ids)
                ): model_field(stt_model_ids),
            }
        )
        # Custom request parameters and HTTP headers ride on every
        # transcription request this endpoint makes. They share the endpoint-
        # tuning box the TTS profile uses: off the screen until a profile
        # actually carries them, open when one is being created fresh or
        # already has values.
        step_schema[vol.Optional(SECTION_ADVANCED)] = _section_box(
            {
                **custom_headers_field(),
                # Same contract as the conversation and TTS profiles — a YAML
                # mapping merged into the transcription body via extra_body
                # (e.g. `text_mode: annotated` for speaker-attributed audio
                # endpoints). String values are Jinja templates rendered per
                # request. Off stores nothing.
                vol.Optional(CONF_REQUEST_PARAMETERS, default=""): TemplateSelector(),
            },
            options,
            fresh=self._is_new,
        )

        if user_input is not None:
            user_input = _flatten_section_input(user_input)
            if CONF_REQUEST_PARAMETERS in user_input:
                if error := validate_yaml_field(user_input[CONF_REQUEST_PARAMETERS]):
                    errors[CONF_REQUEST_PARAMETERS] = error
                user_input[CONF_REQUEST_PARAMETERS] = yaml_field_text(
                    user_input[CONF_REQUEST_PARAMETERS]
                )
            if not parse_mapping(user_input.get(CONF_REQUEST_PARAMETERS)):
                user_input.pop(CONF_REQUEST_PARAMETERS, None)
                options.pop(CONF_REQUEST_PARAMETERS, None)
            # HA drops empty optional inputs from user_input, so clearing the
            # prompt would otherwise leave the previously stored value in
            # place. "Unset stores nothing": remove from user_input AND options.
            if not user_input.get(CONF_PROMPT):
                user_input.pop(CONF_PROMPT, None)
                options.pop(CONF_PROMPT, None)
            options.update(user_input)
            process_custom_headers(user_input, options, errors)
            if not errors:
                if self._is_new:
                    return self.async_create_entry(
                        title=options.pop(CONF_NAME),
                        data=options,
                    )
                return self.async_update_and_abort(
                    self._get_entry(),
                    self._get_reconfigure_subentry(),
                    data=options,
                )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), _section_suggestions(step_schema, options)
            ),
            errors=errors,
        )


class OpenAISubentryEvaluateFlowHandler(ConfigSubentryFlow):
    """Handle a subentry flow for a decision-model evaluation entity.

    Deliberately minimal: name + decision model. Recommended-model machinery,
    reasoning effort, and request-parameter fields are conversation concepts
    that a decision model has no use for.
    """

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an AI task evaluation subentry."""
        self.options = {}
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle a reconfigure of an existing subentry."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Pick the decision model.

        The dropdown lists only models the registry describes as decision
        capable (llama-swap's `decisions` capability or LiteLLM's
        `mode: decisions`); a registry that describes nothing offers all ids.
        """
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options
        errors: dict[str, str] = {}

        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[vol.Required(CONF_NAME, default=DEFAULT_EVALUATE_NAME)] = str

        # Ask the registry which of its models decide.
        step_schema[vol.Optional(CONF_CHAT_MODEL)] = model_field(
            await async_fetch_decision_model_ids(self._get_entry().runtime_data)
        )
        # Headers ride on every evaluation request this endpoint makes.
        step_schema.update(custom_headers_field())

        if user_input is not None:
            # Merge first so a rejected submit re-renders with the entered
            # name instead of the default (the form suggests from options).
            options.update(user_input)
            process_custom_headers(user_input, options, errors)
            if not options.get(CONF_CHAT_MODEL, ""):
                errors[CONF_CHAT_MODEL] = "empty_model"
            elif self._is_new:
                return self.async_create_entry(
                    title=options.pop(CONF_NAME),
                    data=options,
                )
            else:
                return self.async_update_and_abort(
                    self._get_entry(),
                    self._get_reconfigure_subentry(),
                    data=options,
                )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), options
            ),
            errors=errors,
        )


class OpenAISubentryTTSFlowHandler(ConfigSubentryFlow):
    """Flow for managing TTS subentries."""

    options: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == "user"

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a subentry."""
        self.options = RECOMMENDED_TTS_OPTIONS.copy()
        return await self.async_step_init()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init()

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage initial options."""
        # abort if entry is not loaded
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        options = self.options
        errors: dict[str, str] = {}

        # Offer only the models that can speak. When the endpoint describes
        # none of its models with capabilities, all of them stay offered --
        # see async_fetch_audio_model_ids.
        tts_models = await async_fetch_audio_model_ids(
            self._get_entry().runtime_data
        )

        step_schema: VolDictType = {}

        if self._is_new:
            step_schema[vol.Required(CONF_NAME, default=DEFAULT_TTS_NAME)] = str

        step_schema.update(
            {
                vol.Optional(CONF_PROMPT): TextSelector(
                    TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
                ),
                # The model picker defaults to the first voice-capable model
                # the endpoint serves.
                vol.Optional(
                    CONF_CHAT_MODEL,
                    default=default_model(tts_models),
                ): model_field(tts_models),
                vol.Optional(
                    CONF_TTS_SPEED, default=RECOMMENDED_TTS_SPEED
                ): NumberSelector(NumberSelectorConfig(min=0.25, max=4.0, step=0.01)),
                # Latency switches. Streaming removes the dead air before
                # playback; sentence pipelining starts synthesis while the
                # agent is still writing. Both collapse to a single classic
                # request when the endpoint or the text makes that the only
                # sane shape -- see tts.py / tts_streaming.py.
                vol.Optional(
                    CONF_TTS_STREAM_AUDIO, default=DEFAULT_TTS_STREAM_AUDIO
                ): BooleanSelector(),
                vol.Optional(
                    CONF_TTS_STREAM_SENTENCES, default=DEFAULT_TTS_STREAM_SENTENCES
                ): BooleanSelector(),
                # Speech hygiene: markdown, emoji, tables and lists are
                # rewritten into plain prose before the text reaches the
                # speech model (see tts_normalize.py). On by default — only
                # a deliberate opt-out is stored.
                vol.Optional(
                    CONF_TTS_NORMALIZE_TEXT, default=DEFAULT_TTS_NORMALIZE_TEXT
                ): BooleanSelector(),
            }
        )
        # Custom request parameters, pronunciation substitutions and headers
        # are the endpoint-tuning trio: off the screen until a profile
        # actually carries them. Unset stores nothing; the rendered values
        # go to the speech body via extra_body, substitutions apply to the
        # text sent to the speech model only (the chat log keeps the
        # original words), and headers ride on every speech request.
        step_schema[vol.Optional(SECTION_ADVANCED)] = _section_box(
            {
                vol.Optional(
                    CONF_REQUEST_PARAMETERS,
                    default="",
                ): TemplateSelector(),
                vol.Optional(
                    CONF_TTS_WORD_SUBSTITUTIONS,
                    default="",
                ): TemplateSelector(),
                **custom_headers_field(),
            },
            options,
            fresh=False,
        )

        if user_input is not None:
            user_input = _flatten_section_input(user_input)
            process_custom_headers(user_input, options, errors)
            if CONF_REQUEST_PARAMETERS in user_input:
                if error := validate_yaml_field(user_input[CONF_REQUEST_PARAMETERS]):
                    errors[CONF_REQUEST_PARAMETERS] = error
                user_input[CONF_REQUEST_PARAMETERS] = yaml_field_text(
                    user_input[CONF_REQUEST_PARAMETERS]
                )
            if not parse_mapping(user_input.get(CONF_REQUEST_PARAMETERS)):
                # "Unset stores nothing": HA submits an empty optional field
                # as absent, so clearing it must also remove the previously
                # stored mapping from options — merged options are what the
                # save writes.
                user_input.pop(CONF_REQUEST_PARAMETERS, None)
                options.pop(CONF_REQUEST_PARAMETERS, None)
            if CONF_TTS_WORD_SUBSTITUTIONS in user_input:
                if error := validate_yaml_field(
                    user_input[CONF_TTS_WORD_SUBSTITUTIONS]
                ):
                    errors[CONF_TTS_WORD_SUBSTITUTIONS] = error
            if not user_input.get(CONF_TTS_WORD_SUBSTITUTIONS):
                # "Unset stores nothing": HA drops empty optional inputs from
                # user_input, so clearing the field must also remove the
                # previously stored mapping from options.
                user_input.pop(CONF_TTS_WORD_SUBSTITUTIONS, None)
                options.pop(CONF_TTS_WORD_SUBSTITUTIONS, None)
            # Default-on toggle: store only a deliberate opt-out. Removal must
            # clear the stored options too — on reconfigure `options` starts
            # from the saved data, so a stored False would survive a save
            # back to the default.
            if user_input.get(CONF_TTS_NORMALIZE_TEXT, DEFAULT_TTS_NORMALIZE_TEXT):
                user_input.pop(CONF_TTS_NORMALIZE_TEXT, None)
                options.pop(CONF_TTS_NORMALIZE_TEXT, None)
            # HA drops empty optional inputs from user_input, so clearing the
            # prompt would otherwise leave the previously stored value in place.
            # "Unset stores nothing": remove from user_input AND options.
            if not user_input.get(CONF_PROMPT):
                user_input.pop(CONF_PROMPT, None)
                options.pop(CONF_PROMPT, None)
            options.update(user_input)
            if not errors:
                # Populate the voice registry from the endpoint itself so the
                # assist config offers the speakers this model actually serves,
                # instead of a hardcoded list. None means the endpoint did not
                # answer -- keep whatever registry is already stored rather
                # than losing it to a transient failure.
                voices = await async_fetch_voices(
                    self._get_entry().runtime_data, options[CONF_CHAT_MODEL]
                )
                if voices is not None:
                    options[CONF_TTS_VOICES] = voices
                if self._is_new:
                    return self.async_create_entry(
                        title=options.pop(CONF_NAME),
                        data=options,
                    )
                return self.async_update_and_abort(
                    self._get_entry(),
                    self._get_reconfigure_subentry(),
                    data=options,
                )

        # Prefill with the stored YAML text (legacy pair lists render as YAML).
        # Both YAML fields are prefilled into the suggested mapping so the
        # section prefill below carries text, not raw stored dicts.
        suggested = dict(options)
        if suggested.get(CONF_REQUEST_PARAMETERS):
            suggested[CONF_REQUEST_PARAMETERS] = yaml_prefill(
                suggested[CONF_REQUEST_PARAMETERS]
            )
        if suggested.get(CONF_CUSTOM_HEADERS):
            suggested[CONF_CUSTOM_HEADERS] = yaml_prefill(
                suggested[CONF_CUSTOM_HEADERS]
            )
        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                vol.Schema(step_schema), _section_suggestions(step_schema, suggested)
            ),
            errors=errors,
        )
