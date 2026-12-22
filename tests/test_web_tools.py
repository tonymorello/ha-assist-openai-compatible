"""Tests for the built-in web tools: guards, formatting, and the tool loop."""

import json
from collections.abc import Generator
from typing import Any, Self
from unittest.mock import AsyncMock

import pytest
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.common import MockConfigEntry

from custom_components.ha_assist_openai_compatible.const import (
    CONF_ALLOW_INTERNAL_URLS,
    CONF_CHAT_MODEL,
    CONF_ENABLE_CALL_API,
    CONF_ENABLE_WEB_FETCH,
    CONF_ENABLE_WEB_SEARCH,
    CONF_WEB_FETCH_BODY,
    CONF_WEB_FETCH_HEADERS,
    CONF_WEB_FETCH_URL,
    CONF_WEB_SEARCH_BODY,
    CONF_WEB_SEARCH_HEADERS,
    CONF_WEB_SEARCH_URL,
)
from custom_components.ha_assist_openai_compatible.tools import web
from custom_components.ha_assist_openai_compatible.tools.web import (
    CallApiTool,
    WebFetchTool,
    WebSearchTool,
    build_web_tools,
    extract_readable_text,
    is_internal_host,
)

from . import create_function_tool_call_item, create_message_item

MODEL = "gyro-m"


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(
    enable_custom_integrations: None,
) -> Generator[None]:
    """Enable custom integrations defined in the test dir."""
    yield


def _llm_context():
    from homeassistant.helpers import llm

    return llm.LLMContext(
        platform="test", context=None, language=None, assistant="test", device_id=None
    )


# ---------------------------------------------------------------------------
# The internal-URL guard


@pytest.mark.parametrize(
    ("host", "internal"),
    [
        ("localhost", True),
        ("home.local", True),
        ("127.0.0.1", True),
        ("::1", True),
        ("10.40.0.10", True),
        ("192.168.1.1", True),
        ("172.16.0.5", True),
        ("169.254.1.1", True),
        ("fe80::1", True),
        ("example.com", False),
        ("8.8.8.8", False),
        ("2606:4700::1", False),
    ],
)
def test_is_internal_host(host: str, internal: bool) -> None:
    assert is_internal_host(host) is internal


async def test_call_api_refuses_internal_without_toggle(hass: HomeAssistant) -> None:
    result = await CallApiTool({}).async_call(
        hass,
        _tool_input("call_api", {"url": "http://10.0.0.5/api"}),
        _llm_context(),
    )
    assert "not reachable" in str(result.data["content"]).lower()


async def test_call_api_invalid_url(hass: HomeAssistant) -> None:
    result = await CallApiTool({}).async_call(
        hass, _tool_input("call_api", {"url": "ftp://x/y"}), _llm_context()
    )
    assert "not a valid" in str(result.data["content"]).lower()


async def test_call_api_with_toggle_reaches_server(
    hass: HomeAssistant, monkeypatch
) -> None:
    calls: dict[str, Any] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        calls["url"] = url
        calls["method"] = method
        calls["json_body"] = json_body
        return 200, '{"ok": true}'

    monkeypatch.setattr(web, "http_request", fake_request)
    result = await CallApiTool({CONF_ALLOW_INTERNAL_URLS: True}).async_call(
        hass,
        _tool_input(
            "call_api",
            {"url": "http://10.0.0.5/api", "method": "POST", "body": '{"a": 1}'},
        ),
        _llm_context(),
    )
    assert calls["method"] == "POST"
    assert calls["json_body"] == {"a": 1}
    assert result.data["content"].startswith("HTTP 200")


async def test_call_api_per_call_headers_only(
    hass: HomeAssistant, monkeypatch
) -> None:
    """Per-call headers ride; call_api has no profile-level header field —
    its URL is model-chosen and a stored credential must not leak."""
    calls: dict[str, Any] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        calls["headers"] = headers
        return 200, "{}"

    monkeypatch.setattr(web, "http_request", fake_request)
    result = await CallApiTool({CONF_ALLOW_INTERNAL_URLS: True}).async_call(
        hass,
        _tool_input(
            "call_api",
            {
                "url": "http://10.0.0.5/api",
                "headers": '{"Authorization": "Bearer secret"}',
            },
        ),
        _llm_context(),
    )
    assert calls["headers"] == {"Authorization": "Bearer secret"}
    assert str(result.data["content"]).startswith("HTTP 200")


async def test_call_api_headers_accepts_dict_and_rejects_bad(
    hass: HomeAssistant, monkeypatch
) -> None:
    calls: dict[str, Any] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        calls["headers"] = headers
        return 200, "{}"

    monkeypatch.setattr(web, "http_request", fake_request)
    # A parsed dict works too — codecs differ across providers.
    await CallApiTool({CONF_ALLOW_INTERNAL_URLS: True}).async_call(
        hass,
        _tool_input(
            "call_api", {"url": "http://10.0.0.5/api", "headers": {"X-K": "v"}}
        ),
        _llm_context(),
    )
    assert calls["headers"] == {"X-K": "v"}
    # Malformed input is an honest sentence, not an exception.
    result = await CallApiTool({CONF_ALLOW_INTERNAL_URLS: True}).async_call(
        hass,
        _tool_input(
            "call_api", {"url": "http://10.0.0.5/api", "headers": "not json"}
        ),
        _llm_context(),
    )
    assert result.data["content"] == "The request headers are not valid JSON."


# ---------------------------------------------------------------------------
# transport caps: parse before truncate (SearXNG regression, 2026-12-19)


class _FakeResponse:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body

    async def text(self) -> str:
        return self._body

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _FakeSession:
    def __init__(self, status: int, body: str) -> None:
        self._status = status
        self._body = body

    def request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self._status, self._body)


async def test_http_request_keeps_full_json_body(
    hass: HomeAssistant, monkeypatch
) -> None:
    """A >8000-char search JSON must survive to json.loads intact."""
    payload = {
        "results": [
            {"title": f"t{i}", "url": "https://e.com", "content": "x" * 400}
            for i in range(30)
        ]
    }
    body = json.dumps(payload)
    assert len(body) > 8000
    monkeypatch.setattr(
        web, "async_get_clientsession", lambda h: _FakeSession(200, body)
    )
    status, text = await web.http_request(
        hass, "https://search.example.com/search?q=one&format=json"
    )
    assert status == 200
    assert len(text) == len(body)
    json.loads(text)  # the bug: truncating at 8000 made this fail


async def test_web_fetch_truncates_after_extraction(
    hass: HomeAssistant, monkeypatch
) -> None:
    """The output cap applies to extracted content, never to the raw JSON."""
    from custom_components.ha_assist_openai_compatible.const import WEB_TOOL_MAX_CHARS

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        return 200, json.dumps({"data": {"markdown": "m" * 20000}})

    monkeypatch.setattr(web, "http_request", fake_request)
    options = {
        CONF_ENABLE_WEB_FETCH: True,
        CONF_WEB_FETCH_URL: "https://converter.example.com/v2/scrape",
        CONF_WEB_FETCH_BODY: '{"url": "{url}"}',
    }
    result = await WebFetchTool(options).async_call(
        hass,
        _tool_input("web_fetch", {"url": "https://site.example/page"}),
        _llm_context(),
    )
    assert result.data["content"] == "m" * WEB_TOOL_MAX_CHARS


# ---------------------------------------------------------------------------
# web_search result formatting


async def test_web_search_formats_results(hass: HomeAssistant, monkeypatch) -> None:
    payload = {
        "results": [
            {
                "title": f"Result {i}",
                "url": f"https://example.com/{i}",
                "content": "x" * 400,
            }
            for i in range(10)
        ]
    }
    seen: dict[str, str] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        seen["url"] = url
        return 200, json.dumps(payload)

    monkeypatch.setattr(web, "http_request", fake_request)
    options = {
        CONF_ENABLE_WEB_SEARCH: True,
        CONF_WEB_SEARCH_URL: "https://search.example.com/search?q={query}&format=json",
    }
    result = await WebSearchTool(options).async_call(
        hass, _tool_input("web_search", {"query": "two words"}), _llm_context()
    )
    # The template got the percent-encoded query.
    assert "q=two%20words" in seen["url"]
    lines = str(result.data["content"]).splitlines()
    assert lines[0] == "Search results:"
    assert len(lines) == 7  # header + 6 results
    assert lines[1].startswith("- Result 0 | https://example.com/0 | ")
    snippet = lines[1].split(" | ", 2)[2]
    assert len(snippet) == 200


async def test_web_search_post_body_and_firecrawl_shape(
    hass: HomeAssistant, monkeypatch
) -> None:
    """A body template turns search into POST; data.web answers are parsed."""
    seen: dict[str, Any] = {}
    payload = {
        "success": True,
        "data": {
            "web": [
                {"url": "https://a.example", "title": "First", "description": "d1"},
                {"url": "https://b.example", "title": "Second", "description": "d2"},
            ]
        },
    }

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        seen["url"] = url
        seen["method"] = method
        seen["headers"] = headers
        seen["json_body"] = json_body
        return 200, json.dumps(payload)

    monkeypatch.setattr(web, "http_request", fake_request)
    options = {
        CONF_ENABLE_WEB_SEARCH: True,
        CONF_WEB_SEARCH_URL: "https://converter.example.com/v2/search",
        CONF_WEB_SEARCH_BODY: '{"query": "{query}", "limit": 5}',
        CONF_WEB_SEARCH_HEADERS: "Authorization: Bearer key",
    }
    result = await WebSearchTool(options).async_call(
        hass,
        _tool_input("web_search", {"query": 'he said "hi"'}),
        _llm_context(),
    )
    assert seen["method"] == "POST"
    # The query rides escaped once as a JSON string value, quotes intact.
    assert seen["json_body"] == {"query": 'he said "hi"', "limit": 5}
    assert seen["headers"] == {"Authorization": "Bearer key"}
    assert seen["url"] == "https://converter.example.com/v2/search"
    lines = str(result.data["content"]).splitlines()
    assert lines[1] == "- First | https://a.example | d1"
    assert lines[2] == "- Second | https://b.example | d2"


async def test_web_search_bad_configured_body(
    hass: HomeAssistant, monkeypatch
) -> None:
    async def unused(hass_, url, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("request must not be attempted")

    monkeypatch.setattr(web, "http_request", unused)
    options = {
        CONF_ENABLE_WEB_SEARCH: True,
        CONF_WEB_SEARCH_URL: "https://x.example/search",
        CONF_WEB_SEARCH_BODY: "{query}",
    }
    result = await WebSearchTool(options).async_call(
        hass, _tool_input("web_search", {"query": "q"}), _llm_context()
    )
    assert result.data["content"] == "The configured search body is not valid JSON."


async def test_web_search_no_results_and_errors(hass: HomeAssistant, monkeypatch) -> None:
    async def empty(hass_, url, **kwargs):
        return 200, '{"results": []}'

    monkeypatch.setattr(web, "http_request", empty)
    options = {CONF_ENABLE_WEB_SEARCH: True, CONF_WEB_SEARCH_URL: "https://x/?q={query}"}
    result = await WebSearchTool(options).async_call(
        hass, _tool_input("web_search", {"query": "q"}), _llm_context()
    )
    assert result.data["content"] == "No results."

    async def down(hass_, url, **kwargs):
        return 500, ""

    monkeypatch.setattr(web, "http_request", down)
    result = await WebSearchTool(options).async_call(
        hass, _tool_input("web_search", {"query": "q"}), _llm_context()
    )
    assert "HTTP 500" in str(result.data["content"])


# ---------------------------------------------------------------------------
# web_fetch


async def test_web_fetch_get_template_and_html(hass: HomeAssistant, monkeypatch) -> None:
    seen: dict[str, Any] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        seen["url"] = url
        seen["method"] = method
        return 200, "<html><head><style>x{}</style></head><body><p>hello page</p></body></html>"

    monkeypatch.setattr(web, "http_request", fake_request)
    options = {
        CONF_ENABLE_WEB_FETCH: True,
        CONF_WEB_FETCH_URL: "https://proxy.example.com/{url}",
    }
    result = await WebFetchTool(options).async_call(
        hass,
        _tool_input("web_fetch", {"url": "https://site.example/a/b?c=1"}),
        _llm_context(),
    )
    assert seen["method"] == "GET"
    assert seen["url"] == "https://proxy.example.com/https://site.example/a/b?c=1"
    assert result.data["content"] == "hello page"


async def test_web_fetch_post_body_and_markdown(
    hass: HomeAssistant, monkeypatch
) -> None:
    seen: dict[str, Any] = {}

    async def fake_request(hass_, url, *, method="GET", headers=None, json_body=None):
        seen["url"] = url
        seen["method"] = method
        seen["json_body"] = json_body
        return 200, '{"data": {"markdown": "# Title\\nbody text"}}'

    monkeypatch.setattr(web, "http_request", fake_request)
    options = {
        CONF_ENABLE_WEB_FETCH: True,
        CONF_WEB_FETCH_URL: "https://converter.example.com/v2/scrape",
        CONF_WEB_FETCH_BODY: '{"url": "{url}", "formats": ["markdown"]}',
    }
    result = await WebFetchTool(options).async_call(
        hass,
        _tool_input("web_fetch", {"url": "https://site.example/page"}),
        _llm_context(),
    )
    assert seen["method"] == "POST"
    assert seen["json_body"] == {
        "url": "https://site.example/page",
        "formats": ["markdown"],
    }
    assert result.data["content"] == "# Title\nbody text"


async def test_web_fetch_unreachable_reports_text(hass: HomeAssistant, monkeypatch) -> None:
    async def dead(hass_, url, **kwargs):
        return 0, "Could not reach that URL."

    monkeypatch.setattr(web, "http_request", dead)
    options = {CONF_ENABLE_WEB_FETCH: True, CONF_WEB_FETCH_URL: "https://x/{url}"}
    result = await WebFetchTool(options).async_call(
        hass, _tool_input("web_fetch", {"url": "https://site.example"}), _llm_context()
    )
    assert result.data["content"] == "Could not reach that URL."


def test_extract_readable_text_shapes() -> None:
    assert extract_readable_text('{"markdown": "md text"}') == "md text"
    assert extract_readable_text('{"content": "plain"}') == "plain"
    assert extract_readable_text('{"weird": 1}') == '{"weird": 1}'
    assert extract_readable_text("<html><script>f()</script><p>body</p></html>") == "body"
    assert extract_readable_text("just text") == "just text"


# ---------------------------------------------------------------------------
# Listing: only enabled tools appear


def test_build_web_tools_respects_toggles() -> None:
    assert build_web_tools({}) == []
    tools = build_web_tools(
        {
            CONF_ENABLE_CALL_API: True,
            CONF_ENABLE_WEB_SEARCH: True,
        }
    )
    assert [type(t).__name__ for t in tools] == ["CallApiTool", "WebSearchTool"]


# ---------------------------------------------------------------------------
# The conversation loop executes the tool and feeds the result back


def _tool_input(name: str, args: dict[str, Any]):
    from homeassistant.helpers import llm

    return llm.ToolInput(tool_name=name, tool_args=args)


async def _prepare_profile(
    hass: HomeAssistant, entry: MockConfigEntry, extra: dict[str, Any]
) -> None:
    subentry = next(iter(entry.subentries.values()))
    data = {**subentry.data, CONF_CHAT_MODEL: MODEL}
    data.update(extra)
    hass.config_entries.async_update_subentry(entry, subentry, data=data)
    await hass.config_entries.async_reload(entry.entry_id)


async def test_conversation_executes_enabled_web_search(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_init_component,
    mock_create_stream: AsyncMock,
    monkeypatch,
) -> None:
    """Model calls web_search; the harness runs it and the model answers."""
    await _prepare_profile(
        hass,
        mock_config_entry,
        {
            CONF_ENABLE_WEB_SEARCH: True,
            CONF_WEB_SEARCH_URL: "https://search.example.com/search?q={query}",
        },
    )

    async def fake_request(hass_, url, **kwargs):
        return 200, '{"results": [{"title": "T", "url": "https://e/1", "content": "S"}]}'

    monkeypatch.setattr(web, "http_request", fake_request)

    search_round = tuple(
        create_function_tool_call_item(
            id="fc_1",
            arguments='{"query": "anything"}',
            call_id="call_1",
            name="web_search",
            output_index=0,
        )
    )
    answer_round = tuple(
        create_message_item(id="msg_2", text="It is T.", output_index=0)
    )
    mock_create_stream.return_value = [search_round, answer_round]

    result = await conversation.async_converse(
        hass,
        "look this up",
        "mock-web-conversation-id",
        Context(),
        agent_id=mock_config_entry.entry_id,
    )

    assert result.response.speech["plain"]["speech"] == "It is T."
    # Second request carried our tool result back to the model.
    assert mock_create_stream.call_count == 2
    second_input = mock_create_stream.mock_calls[1][2]["input"]
    carried = [
        item
        for item in second_input
        if "Search results:" in str(item)
    ]
    assert carried, "tool result was not sent back to the model"


# ---------------------------------------------------------------------------
# Config flow: the tools step


async def _reach_tools(
    hass: HomeAssistant, entry: MockConfigEntry
) -> dict[str, Any]:
    flow = await entry.start_subentry_reconfigure_flow(
        hass, next(iter(entry.subentries.values())).subentry_id
    )
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            "recommended": False,
            "chat_model": MODEL,
            "prompt": "Hello",
            "llm_hass_api": ["assist"],
        },
    )
    assert flow["step_id"] == "additional"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools"
    return flow


async def test_tools_step_requires_endpoint_when_enabled(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    flow = await _reach_tools(hass, mock_config_entry)
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_ENABLE_WEB_SEARCH: True}
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools"
    assert flow["errors"] == {CONF_WEB_SEARCH_URL: "missing_endpoint"}

    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_ENABLE_WEB_SEARCH: True,
            CONF_WEB_SEARCH_URL: "https://search.example.com/search?q={query}",
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "model"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.ABORT

    subentry = mock_config_entry.subentries[
        next(iter(mock_config_entry.subentries))
    ]
    assert subentry.data[CONF_ENABLE_WEB_SEARCH] is True
    assert subentry.data[CONF_WEB_SEARCH_URL] == (
        "https://search.example.com/search?q={query}"
    )


async def test_tools_step_off_removes_everything(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    """Disabling drops the endpoint, body and headers with the toggle."""
    subentry = next(iter(mock_config_entry.subentries.values()))
    hass.config_entries.async_update_subentry(
        mock_config_entry,
        subentry,
        data={
            **subentry.data,
            CONF_ENABLE_WEB_FETCH: True,
            CONF_WEB_FETCH_URL: "https://c.example/x",
            CONF_WEB_FETCH_BODY: '{"url": "{url}"}',
            CONF_WEB_FETCH_HEADERS: "Authorization: Bearer ***",
            CONF_ALLOW_INTERNAL_URLS: True,
        },
    )
    await hass.async_block_till_done()

    flow = await _reach_tools(hass, mock_config_entry)
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_ENABLE_WEB_FETCH: False,
            CONF_ALLOW_INTERNAL_URLS: False,
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "model"
    flow = await hass.config_entries.subentries.async_configure(flow["flow_id"], {})
    assert flow["type"] is FlowResultType.ABORT

    stored = mock_config_entry.subentries[subentry.subentry_id]
    for key in (
        CONF_ENABLE_WEB_FETCH,
        CONF_WEB_FETCH_URL,
        CONF_WEB_FETCH_BODY,
        CONF_WEB_FETCH_HEADERS,
        CONF_ALLOW_INTERNAL_URLS,
    ):
        assert key not in stored.data


async def test_tools_step_rejects_bad_fetch_body(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry, mock_init_component
) -> None:
    flow = await _reach_tools(hass, mock_config_entry)
    flow = await hass.config_entries.subentries.async_configure(
        flow["flow_id"],
        {
            CONF_ENABLE_WEB_FETCH: True,
            CONF_WEB_FETCH_URL: "https://c.example/x",
            CONF_WEB_FETCH_BODY: "{url}",
        },
    )
    assert flow["type"] is FlowResultType.FORM
    assert flow["step_id"] == "tools"
    assert flow["errors"] == {CONF_WEB_FETCH_BODY: "invalid_json"}
