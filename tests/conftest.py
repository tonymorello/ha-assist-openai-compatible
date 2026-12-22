"""Fixtures for ha_assist_openai_compatible tests."""

from collections.abc import AsyncGenerator, Generator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from openai.types import ResponseFormatText
from openai.types.audio import Transcription
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseError,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseOutputItemDoneEvent,
    ResponseTextConfig,
)
from openai.types.responses.response import IncompleteDetails
import pytest

from custom_components.ha_assist_openai_compatible.const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DOMAIN,
    RECOMMENDED_AI_TASK_OPTIONS,
    RECOMMENDED_STT_OPTIONS,
    RECOMMENDED_TTS_OPTIONS,
)
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from homeassistant.setup import async_setup_component

from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.syrupy import HomeAssistantSnapshotExtension
from syrupy.assertion import SnapshotAssertion

from . import LITELLM_COMPLETED_INCOMPLETE

pytest_plugins = "pytest_homeassistant"

# The integration no longer assumes a vendor endpoint; the URL is plain test
# data now. Kept pointing at the OpenAI host so the mocks (which mock
# that host's routes) keep working unchanged.
TEST_BASE_URL = "https://api.openai.com/v1"


@pytest.fixture
def snapshot(snapshot: SnapshotAssertion) -> SnapshotAssertion:
    """Return the snapshot fixture with Home Assistant's extension.

    Both pytest-homeassistant and syrupy register a
    `snapshot` fixture through the pytest11 entry point, and the plugin that
    happens to load last wins. syrupy's own fixture stores snapshots in
    `__snapshots__/`, while HomeAssistantSnapshotExtension uses `snapshots/`
    -- which is where the .ambr snapshots live. Whichever fixture wins
    is therefore decided by entry-point iteration order, which varies between
    machines: CI resolved the HA one and passed, while a local run resolved
    syrupy's and failed with "snapshot does not exist".

    Redefining it here pins it: a
    conftest fixture always takes precedence over a plugin's.
    """
    return snapshot.use_extension(HomeAssistantSnapshotExtension)


@pytest.fixture
def mock_conversation_subentry_data() -> dict[str, Any]:
    """Mock subentry data."""
    return {}


@pytest.fixture
def mock_config_entry(
    hass: HomeAssistant, mock_conversation_subentry_data: dict[str, Any]
) -> MockConfigEntry:
    """Mock a config entry."""
    entry = MockConfigEntry(
        title="OpenAI",
        domain=DOMAIN,
        data={
            "api_key": "bla",
            CONF_BASE_URL: TEST_BASE_URL,
        },
        version=2,
        minor_version=7,
        subentries_data=[
            ConfigSubentryData(
                data=mock_conversation_subentry_data,
                subentry_type="conversation",
                title=DEFAULT_CONVERSATION_NAME,
                unique_id=None,
            ),
            ConfigSubentryData(
                data=RECOMMENDED_AI_TASK_OPTIONS,
                subentry_type="ai_task_data",
                title=DEFAULT_AI_TASK_NAME,
                unique_id=None,
            ),
            ConfigSubentryData(
                data=RECOMMENDED_STT_OPTIONS,
                subentry_type="stt",
                title=DEFAULT_STT_NAME,
                unique_id=None,
            ),
            ConfigSubentryData(
                data=RECOMMENDED_TTS_OPTIONS,
                subentry_type="tts",
                title=DEFAULT_TTS_NAME,
                unique_id=None,
            ),
        ],
    )
    entry.add_to_hass(hass)
    return entry


@pytest.fixture
async def mock_config_entry_with_assist(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> MockConfigEntry:
    """Mock a config entry with assist."""
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        next(iter(mock_config_entry.subentries.values())),
        data={CONF_LLM_HASS_API: llm.LLM_API_ASSIST},
    )
    await hass.async_block_till_done()
    return mock_config_entry


@pytest.fixture
async def mock_config_entry_with_reasoning_model(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> MockConfigEntry:
    """Mock a config entry with assist."""
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        next(iter(mock_config_entry.subentries.values())),
        data={CONF_LLM_HASS_API: llm.LLM_API_ASSIST, CONF_CHAT_MODEL: "gpt-5-mini"},
    )
    await hass.async_block_till_done()
    return mock_config_entry


@pytest.fixture
async def mock_init_component(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> AsyncGenerator[None]:
    """Initialize integration.

    The patch stays active for the whole test: setup awaits GET /models, and a
    test that changes a subentry reloads the entry, which runs setup again.
    """
    with patch(
        "openai.resources.models.AsyncModels.list",
        new_callable=AsyncMock,
    ):
        assert await async_setup_component(hass, DOMAIN, {})
        await hass.async_block_till_done()
        yield


@pytest.fixture(autouse=True)
async def setup_ha(hass: HomeAssistant) -> None:
    """Set up Home Assistant."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def mock_create_stream() -> Generator[AsyncMock]:
    """Mock stream response."""

    async def mock_generator(events, **kwargs):
        if isinstance(events, Exception):
            raise events
        response = Response(
            id="resp_A",
            created_at=1700000000,
            error=None,
            incomplete_details=None,
            instructions=kwargs.get("instructions"),
            metadata=kwargs.get("metadata", {}),
            model=kwargs.get("model", "gpt-4o-mini"),
            object="response",
            output=[],
            parallel_tool_calls=kwargs.get("parallel_tool_calls", True),
            temperature=kwargs.get("temperature", 1.0),
            tool_choice=kwargs.get("tool_choice", "auto"),
            tools=kwargs.get("tools", []),
            top_p=kwargs.get("top_p", 1.0),
            max_output_tokens=kwargs.get("max_output_tokens", 100000),
            previous_response_id=kwargs.get("previous_response_id"),
            reasoning=kwargs.get("reasoning"),
            status="in_progress",
            text=kwargs.get(
                "text", ResponseTextConfig(format=ResponseFormatText(type="text"))
            ),
            truncation=kwargs.get("truncation", "disabled"),
            usage=None,
            user=kwargs.get("user"),
            store=kwargs.get("store", True),
        )
        yield ResponseCreatedEvent(
            response=response,
            sequence_number=0,
            type="response.created",
        )
        yield ResponseInProgressEvent(
            response=response,
            sequence_number=1,
            type="response.in_progress",
        )
        sequence_number = 2
        response.status = "completed"

        # LiteLLM's Responses bridge (non-OpenAI models) reports a cut-off reply
        # (finish_reason "length") as response.completed with status "incomplete"
        # and no incomplete_details, not as a response.incomplete event.
        completed_incomplete = False

        for value in events:
            if value is LITELLM_COMPLETED_INCOMPLETE:
                response.status = "incomplete"
                completed_incomplete = True
                break
            if isinstance(value, ResponseOutputItemDoneEvent):
                response.output.append(value.item)
            elif isinstance(value, IncompleteDetails):
                response.status = "incomplete"
                response.incomplete_details = value
                break
            if isinstance(value, ResponseError):
                response.status = "failed"
                response.error = value
                break

            value.sequence_number = sequence_number
            sequence_number += 1
            yield value

            if isinstance(value, ResponseErrorEvent):
                return

        if completed_incomplete:
            yield ResponseCompletedEvent(
                response=response,
                sequence_number=sequence_number,
                type="response.completed",
            )
        elif response.status == "incomplete":
            yield ResponseIncompleteEvent(
                response=response,
                sequence_number=sequence_number,
                type="response.incomplete",
            )
        elif response.status == "failed":
            yield ResponseFailedEvent(
                response=response,
                sequence_number=sequence_number,
                type="response.failed",
            )
        else:
            yield ResponseCompletedEvent(
                response=response,
                sequence_number=sequence_number,
                type="response.completed",
            )

    with patch(
        "openai.resources.responses.AsyncResponses.create",
        AsyncMock(),
    ) as mock_create:
        mock_create.side_effect = lambda **kwargs: mock_generator(
            mock_create.return_value.pop(0), **kwargs
        )

        yield mock_create


@pytest.fixture
def mock_create_transcription() -> Generator[AsyncMock]:
    """Mock transcription response."""

    with patch(
        "openai.resources.audio.transcriptions.AsyncTranscriptions.create",
        AsyncMock(return_value=""),
    ) as mock_create:
        mock_create.side_effect = lambda *args, **kwargs: (
            Transcription(text=mock_create.return_value)
            if isinstance(mock_create.return_value, str)
            else mock_create.return_value
        )
        yield mock_create


@pytest.fixture
def mock_create_speech() -> Generator[MagicMock]:
    """Mock stream response."""

    class AsyncIterBytesHelper:
        def __init__(self, chunks) -> None:
            self.chunks = chunks
            self.index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.index >= len(self.chunks):
                raise StopAsyncIteration
            chunk = self.chunks[self.index]
            self.index += 1
            return chunk

    mock_response = MagicMock()
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_response
    mock_create = MagicMock(side_effect=lambda **kwargs: mock_cm)
    with patch(
        "openai.resources.audio.speech.async_to_custom_streamed_response_wrapper",
        return_value=mock_create,
    ):
        mock_response.iter_bytes.side_effect = lambda **kwargs: AsyncIterBytesHelper(
            mock_create.return_value
        )
        yield mock_create


@pytest.fixture(autouse=True)
def frontend_section_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the config UI's nested submission when continuing subentry flows.

    The settings screens group fields into data_entry_flow.section boxes, and
    the frontend submits those fields nested under the section key. Flow tests
    keep the flat *stored* shape for readability; this wrapper converts a flat
    payload into the nested shape whenever the flow's current form actually
    contains the matching section — so every test exercises exactly what a
    real browser sends. Idempotent: an already-nested payload passes through.
    """
    from homeassistant.config_entries import ConfigSubentryFlowManager
    from homeassistant.data_entry_flow import FlowResultType, section

    original = ConfigSubentryFlowManager.async_configure

    def _field_name(key: object) -> str:
        marker = getattr(key, "schema", None)
        return str(marker if marker is not None else key)

    async def patched(self, flow_id, user_input=None):  # noqa: ANN001
        if isinstance(user_input, dict):
            flow = self._progress.get(flow_id)
            step = flow.cur_step if flow else None
            if step and step.get("type") is FlowResultType.FORM:
                schema = step.get("data_schema")
                if schema is not None and hasattr(schema, "schema"):
                    payload = dict(user_input)
                    for key, value in schema.schema.items():
                        if not isinstance(value, section):
                            continue
                        inner = {}
                        for inner_key in value.schema.schema:
                            name = _field_name(inner_key)
                            if name in payload:
                                inner[name] = payload.pop(name)
                        if inner:
                            payload[_field_name(key)] = inner
                    user_input = payload
        return await original(self, flow_id, user_input)

    monkeypatch.setattr(ConfigSubentryFlowManager, "async_configure", patched)
