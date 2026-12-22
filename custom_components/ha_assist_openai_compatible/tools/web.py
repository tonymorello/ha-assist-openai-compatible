"""Built-in web tools exposed by this integration but not registered globally.

call_api is the HTTP substrate; web_search and web_fetch are configured
wrappers over the same plumbing. The backends are the user's choice: the
search tool expects any service that answers its configured URL template
with a JSON results list, and the fetch tool any service that answers with
readable text, markdown, or a JSON document carrying one of the common
content fields. No provider is named here on purpose.

Like the voice-control tools in this package, these are appended to the
exposed tool list by the entity when the profile enables them, marked
external so core's ChatLog does not try to execute them through
llm_api.async_call_tool, and dispatched by the harness after the stream.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
from collections.abc import Mapping
from html.parser import HTMLParser
from typing import Any, ClassVar
from urllib.parse import quote

import probatio
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)
from yarl import URL

from ..const import (
    CONF_ALLOW_INTERNAL_URLS,
    CONF_ENABLE_CALL_API,
    CONF_ENABLE_WEB_FETCH,
    CONF_ENABLE_WEB_SEARCH,
    CONF_WEB_FETCH_BODY,
    CONF_WEB_FETCH_HEADERS,
    CONF_WEB_FETCH_URL,
    CONF_WEB_SEARCH_BODY,
    CONF_WEB_SEARCH_HEADERS,
    CONF_WEB_SEARCH_URL,
    DOMAIN,
    LOGGER,
    TOOL_NAME_CALL_API,
    TOOL_NAME_WEB_FETCH,
    TOOL_NAME_WEB_SEARCH,
    WEB_REQUEST_TIMEOUT_SECONDS,
    WEB_RESPONSE_MAX_BYTES,
    WEB_SEARCH_MAX_RESULTS,
    WEB_SEARCH_SNIPPET_CHARS,
    WEB_TOOL_MAX_CHARS,
)
from ..headers_util import render_merged_headers


def is_internal_host(host: str) -> bool:
    """Return True for loopback, private, link-local, or local-name hosts.

    Literal IP addresses are classified precisely; names are matched by
    their local-suffix convention. A public name that resolves to a
    private address is not caught -- DNS is deliberately not consulted
    per tool call.
    """
    host = host.lower()
    if host.endswith((".localhost", ".local", ".internal")) or host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_target_url(raw: str) -> tuple[URL, str] | None:
    """Return (parsed URL, host) when it is a plain http(s) target, else None."""
    try:
        url = URL(raw)
    except (ValueError, TypeError):
        return None
    host = url.host
    if url.scheme not in ("http", "https") or not host:
        return None
    return url, host


def _parse_json_object(
    raw: Any, label: str, *, plural: bool = False
) -> tuple[dict[str, Any] | None, str | None]:
    """Accept a mapping or its JSON text, reporting failures as tool text.

    Models hand arguments in whatever shape the provider's tool-call codec
    produces — some send parsed dicts, some send JSON strings — so both are
    accepted here rather than forcing one.
    """
    verb = "are" if plural else "is"
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None, f"The request {label} {verb} not valid JSON."
        if isinstance(parsed, dict):
            return parsed, None
    return None, f"The request {label} must be a JSON object."


def web_headers(
    hass: HomeAssistant, options: Mapping[str, Any], header_key: str
) -> dict[str, str]:
    """Render one web tool's header field.

    Each web tool carries its own headers: users front different services
    and each service carries its own credential. The model endpoint's
    custom headers are deliberately NOT merged in: they belong to the model
    provider, and leaking them to a third-party search or fetch service
    would hand a stranger our API key.
    """
    return render_merged_headers(hass, None, options.get(header_key))


async def http_request(
    hass: HomeAssistant,
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> tuple[int, str]:
    """Perform a web-tool request, returning status and raw body text.

    The body is capped only at a transport safety limit, never at the tool
    output cap: search and fetch must parse the document first and truncate
    afterwards, or a long JSON response would break json.loads on the cut.

    Transport failures collapse into a (0, message) pair: the tools report
    reachability problems to the model as readable text rather than
    raising, because a small model handles "Could not reach that URL"
    better than an exception buried in a tool-error envelope.
    """
    try:
        async with asyncio.timeout(WEB_REQUEST_TIMEOUT_SECONDS):
            session = async_get_clientsession(hass)
            async with session.request(
                method.upper(),
                url,
                headers=headers or None,
                json=json_body,
            ) as resp:
                text = await resp.text()
                return resp.status, text[:WEB_RESPONSE_MAX_BYTES]
    except TimeoutError:
        return 0, f"Request timed out after {WEB_REQUEST_TIMEOUT_SECONDS} seconds."
    except Exception as err:  # noqa: BLE001 - reported to the model as text
        LOGGER.debug("Web tool request failed: %s", err)
        return 0, "Could not reach that URL."


def extract_readable_text(text: str) -> str:
    """Pull readable content out of a fetch response body.

    Order of trust: JSON docs carrying a common content field
    (``data.markdown``, ``markdown``, ``content``, ``data.content``,
    ``text``) pass through first — that is the shape document-converter
    services answer with; otherwise HTML is stripped to text and anything
    else is returned as-is.
    """
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return text
        for path in (("data", "markdown"), ("markdown",), ("content",), ("data", "content"), ("text",)):
            node: Any = payload
            for key in path:
                if not isinstance(node, dict) or key not in node:
                    node = None
                    break
                node = node[key]
            if isinstance(node, str) and node.strip():
                return node
        return text
    if "<html" in stripped[:500].lower() or stripped.startswith("<!doctype"):
        return _html_to_text(stripped)
    return text


class _TextExtractor(HTMLParser):
    """Collect visible text from HTML, skipping style/script/head."""

    _SKIP: ClassVar[set[str]] = {"script", "style", "head", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())

    @property
    def text(self) -> str:
        return "\n".join(self.parts)


def _html_to_text(html: str) -> str:
    extractor = _TextExtractor()
    try:
        extractor.feed(html)
        extractor.close()
    except Exception as err:  # noqa: BLE001 - malformed HTML still yields what it yields
        LOGGER.debug("HTML extraction stopped early: %s", err)
    return "\n".join(extractor.parts) or "(the page contained no readable text)"


def _fill_template(template: str, placeholder: str, value: str) -> str:
    """Substitute a {placeholder} with a percent-encoded value."""
    return template.replace("{" + placeholder + "}", quote(value, safe=":/?&=%#"))


class _ProfileTool(llm.Tool):
    """Base for profile-configured tools: carries the subentry options."""

    integration = DOMAIN

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.options = options

    def _enabled(self, key: str) -> bool:
        return bool(self.options.get(key, False))


class CallApiTool(_ProfileTool):
    """General HTTP request tool — the substrate for the other two.

    Returns the status line plus response body, truncated. Errors are
    reported as text so the model can re-plan rather than fail."""

    name = TOOL_NAME_CALL_API
    description = (
        "Make an HTTP GET or POST request to a URL and return the response "
        "text (truncated to about 8000 characters). Optional headers is a "
        "JSON object of request headers, for services that need an API key "
        "or an auth token. Use it for plain API calls; prefer web_search "
        "and web_fetch when they are available and fit the need."
    )
    parameters = probatio.Schema(
        {
            probatio.Required("url"): str,
            probatio.Optional("method", default="GET"): SelectSelector(
                SelectSelectorConfig(
                    options=["GET", "POST"],
                    mode=SelectSelectorMode.DROPDOWN,
                ),
            ),
            probatio.Optional("body"): str,
            probatio.Optional("headers"): str,
        }
    )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Perform the request the model asked for."""
        parsed = validate_target_url(str(tool_input.tool_args.get("url", "")))
        if parsed is None:
            return llm.ToolResult(data={"content": "That is not a valid http(s) URL."})
        url, host = parsed
        if not self.options.get(CONF_ALLOW_INTERNAL_URLS, False) and is_internal_host(
            host
        ):
            return llm.ToolResult(
                data={
                    "content": (
                        "Internal (private or loopback) addresses are not "
                        "reachable from this tool by default."
                    )
                }
            )
        json_body: dict[str, Any] | None = None
        raw_body = tool_input.tool_args.get("body")
        method = str(tool_input.tool_args.get("method", "GET")).upper()
        if raw_body:
            parsed, err = _parse_json_object(raw_body, "body")
            if err:
                return llm.ToolResult(data={"content": err})
            json_body = parsed
        headers: dict[str, str] = {}
        # No profile-level headers for call_api: its URL is model-chosen,
        # so a stored credential would leak to whichever service the model
        # happens to call. Auth rides only in the per-call headers.
        raw_headers = tool_input.tool_args.get("headers")
        if raw_headers:
            parsed_h, err = _parse_json_object(raw_headers, "headers", plural=True)
            if parsed_h is None:
                return llm.ToolResult(
                    data={"content": err or "The request headers are invalid."}
                )
            # Per-call headers win over the profile's: the model named the
            # target service and its credential with full intent.
            headers.update({str(k): str(v) for k, v in parsed_h.items()})
        status, text = await http_request(
            hass,
            str(url),
            method=method,
            headers=headers,
            json_body=json_body,
        )
        if status == 0:
            return llm.ToolResult(data={"content": text})
        body = text[:WEB_TOOL_MAX_CHARS]
        content = f"HTTP {status}\n{body}" if body else f"HTTP {status} (empty body)"
        return llm.ToolResult(data={"content": content})


class WebSearchTool(_ProfileTool):
    """Search the configured search backend and return a short result list."""

    name = TOOL_NAME_WEB_SEARCH
    description = (
        "Searches the internet and returns a short list of results: title, "
        "URL, snippet. Use this whenever the answer needs current or outside "
        "information - news, prices, documentation, 'look up X'. After it "
        "runs, answer from the most relevant result."
    )
    parameters = probatio.Schema({probatio.Required("query"): str})

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Query the configured search endpoint."""
        if not self._enabled(CONF_ENABLE_WEB_SEARCH):
            return llm.ToolResult(data={"content": "Web search is not enabled."})
        template = self.options.get(CONF_WEB_SEARCH_URL, "")
        if not template:
            return llm.ToolResult(
                data={"content": "No search endpoint is configured."}
            )
        query = str(tool_input.tool_args.get("query", ""))
        headers = web_headers(hass, self.options, CONF_WEB_SEARCH_HEADERS)
        body_template = self.options.get(CONF_WEB_SEARCH_BODY, "")
        if body_template:
            # A body template makes this a POST search API (e.g. Firecrawl,
            # itself fronting a SearXNG); the query rides as a JSON string
            # value, escaped once by dumps.
            filled = body_template.replace("{query}", json.dumps(query)[1:-1])
            try:
                json_body = json.loads(filled)
            except json.JSONDecodeError:
                return llm.ToolResult(
                    data={"content": "The configured search body is not valid JSON."}
                )
            if not isinstance(json_body, dict):
                return llm.ToolResult(
                    data={"content": "The configured search body must be a JSON object."}
                )
            status, text = await http_request(
                hass, template, method="POST", headers=headers, json_body=json_body
            )
        else:
            status, text = await http_request(
                hass,
                _fill_template(template, "query", query),
                headers=headers,
            )
        if status != 200:
            return llm.ToolResult(
                data={"content": f"Search failed (HTTP {status or 'unreachable'})." if status else text}
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return llm.ToolResult(
                data={"content": "Search returned something that is not JSON."}
            )
        results = payload.get("results") or payload.get("organic") or []
        if not results and isinstance(payload.get("data"), dict):
            # Firecrawl-style search responses: {"data": {"web": [...]}}.
            results = payload["data"].get("web") or []
        if not isinstance(results, list):
            results = []
        lines: list[str] = []
        for item in results[:WEB_SEARCH_MAX_RESULTS]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "(untitled)")
            link = str(item.get("url") or item.get("link") or "")
            snippet = str(
                item.get("content") or item.get("snippet") or item.get("description") or ""
            )[:WEB_SEARCH_SNIPPET_CHARS]
            lines.append(f"- {title} | {link} | {snippet}")
        if not lines:
            return llm.ToolResult(data={"content": "No results."})
        return llm.ToolResult(data={"content": "Search results:\n" + "\n".join(lines)})


class WebFetchTool(_ProfileTool):
    """Fetch one page through the configured backend as readable text."""

    name = TOOL_NAME_WEB_FETCH
    description = (
        "Fetches one web page and returns its readable text (up to about "
        "8000 characters). Use after web_search, when the snippet is not "
        "enough and you need the page content."
    )
    parameters = probatio.Schema({probatio.Required("url"): str})

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Fetch the page the model named."""
        if not self._enabled(CONF_ENABLE_WEB_FETCH):
            return llm.ToolResult(data={"content": "Web fetch is not enabled."})
        template = self.options.get(CONF_WEB_FETCH_URL, "")
        if not template:
            return llm.ToolResult(
                data={"content": "No fetch endpoint is configured."}
            )
        target = str(tool_input.tool_args.get("url", ""))
        headers = web_headers(hass, self.options, CONF_WEB_FETCH_HEADERS)
        body_template = self.options.get(CONF_WEB_FETCH_BODY, "")
        if body_template:
            # A body template makes this a POST converter-style API; the URL
            # rides as a JSON string value, escaped once by dumps.
            filled = body_template.replace(
                "{url}", json.dumps(target)[1:-1]
            )
            try:
                json_body = json.loads(filled)
            except json.JSONDecodeError:
                return llm.ToolResult(
                    data={"content": "The configured fetch body is not valid JSON."}
                )
            if not isinstance(json_body, dict):
                return llm.ToolResult(
                    data={"content": "The configured fetch body must be a JSON object."}
                )
            status, text = await http_request(
                hass, template, method="POST", headers=headers, json_body=json_body
            )
        else:
            status, text = await http_request(
                hass,
                _fill_template(template, "url", target),
                headers=headers,
            )
        if status == 0:
            return llm.ToolResult(data={"content": text})
        if status != 200:
            return llm.ToolResult(
                data={"content": f"Could not read that page (HTTP {status})."}
            )
        return llm.ToolResult(
            data={"content": extract_readable_text(text)[:WEB_TOOL_MAX_CHARS]}
        )


def build_web_tools(options: Mapping[str, Any]) -> list[_ProfileTool]:
    """Instantiate the web tools this profile enabled, in listing order."""
    tools: list[_ProfileTool] = []
    if options.get(CONF_ENABLE_CALL_API, False):
        tools.append(CallApiTool(options))
    if options.get(CONF_ENABLE_WEB_SEARCH, False):
        tools.append(WebSearchTool(options))
    if options.get(CONF_ENABLE_WEB_FETCH, False):
        tools.append(WebFetchTool(options))
    return tools
