# Assist OpenAI-Compatible for Home Assistant

[![Add this integration via HACS in your Home Assistant](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=tonymorello&repository=ha-assist-openai-compatible&category=integration)
[![Configure this integration](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=ha_assist_openai_compatible)

Home Assistant's conversation agent, AI Task, speech-to-text and text-to-speech pointed
at **any OpenAI-shaped endpoint**: LiteLLM, vLLM, llama.cpp, a gateway of your own, or
OpenAI itself. The integration speaks the **Responses API request shape** — the wire
format — and nothing else: no hardcoded model names, no vendor-specific request
conventions, no options inferred from model-name prefixes. What your profile asks for is
exactly what gets sent.

## Why this exists

OpenAI-shaped endpoints are everywhere — LiteLLM, vLLM, llama.cpp, your own gateway —
but the integrations that talk to them tend to hardcode OpenAI's conventions: service
tiers, hosted web-search and code-interpreter tools, reasoning summaries, verbosity,
model-name lists for feature support. If you run a proxy or self-host models, those
conventions either mean nothing to your server or actively break requests. This
integration keeps the request shape — the useful, portable part of the API — and drops
the rest.

## How it is organised

**One entry per server or provider**, and **one endpoint per model** underneath it.
Setup asks only for the connection; nothing is created on your behalf. You then add
endpoints yourself, picking the type and the model each time — so a single LiteLLM entry
can carry a conversation agent on one model, another on a second, and a TTS endpoint on
a third.

Each endpoint is one of four types, and each becomes its own Home Assistant entity:

- **Conversation agent** — an Assist conversation entity, with the LLM Assist API,
  tool calling, and the option set that the shape actually supports: model,
  temperature, top-p, max tokens, reasoning effort, context injection, custom request
  parameters and custom headers (entered as YAML mappings — typed values and nested
  objects are sent as written, string values render as Jinja templates per request;
  headers appear on the first panel of every endpoint type, where profile headers
  override provider headers of the same name — HTTP names are case-insensitive —
  and an empty value drops the inherited one),
  session-id metadata, tool-call budget, history trimming (send at most N previous
  conversation rounds, tool rounds kept whole — for small-context servers), prior
  reasoning replay toggle for the Chat dialect, and a
  `ha_assist_openai_compatible_generation_complete` event per request (status,
  token usage, time-to-first-token) for observability
- **AI Task** — for `ai_task.generate_data` / image generation
- **Speech-to-text** — an STT entity. After each request the entity's attributes
  are the endpoint's response body, verbatim: every field the endpoint emitted
  appears at attribute root under the name the endpoint chose, so custom STT
  metadata reaches templates and automators without adapter code. Fields named
  after Home Assistant's own entity API (`friendly_name`, `icon`, …) are dropped
  rather than shadowing the entity — what is published is the endpoint's
  configuration, and the entity's identity stays the integration's
- **Text-to-speech** — a TTS entity, with speed control

## Requirements

- Home Assistant **2026.12.0** or newer
- An OpenAI-compatible endpoint (see [Endpoint compatibility](#endpoint-compatibility))

## Installation

### Marketplace

Home Assistant 2026.11 replaced HACS with the built-in
[Marketplace](https://www.home-assistant.io/integrations/marketplace/), which moves
existing HACS installs over by itself. Every supported Home Assistant release has it.

1. **Settings → Marketplace → Add from link**
2. Enter `tonymorello/ha-assist-openai-compatible` under **GitHub link** and select **Add** (the
   first time, Marketplace asks you to connect GitHub with a device sign-in code)
3. Open the repository's page, select **Install**, and restart Home Assistant if the
   Marketplace asks you to
4. **Settings → Devices & services → Add integration → Assist OpenAI-Compatible**

Marketplace reads this repository's GitHub releases and its `hacs.json`, which
refuses installs on unsupported Home Assistant versions.

### Manual

Copy `custom_components/ha_assist_openai_compatible/` into your Home Assistant
`config/custom_components/` directory and restart. Nothing enforces the version
floor on a manual install — check **Settings → About** first.

## Configuration

### 1. Add the provider

| Field | Notes |
| --- | --- |
| **Name** | Label for this provider, e.g. `LiteLLM`. Leave blank to use the endpoint's host. |
| **Base URL** | Full URL including any version path, e.g. `http://host:port/v1`. Passed to the OpenAI SDK as-is. |
| **API key** | Optional — **leave blank** for an endpoint that does not authenticate. |

Submitting it checks the connection with `GET /v1/models` and creates the entry. No
entities are created yet, deliberately: guessing them would mean pointing STT and TTS at
OpenAI model names your provider probably does not serve.

You can add **several entries for the same server** — one per provider-side key, say.
Multiple entries against one server are a legitimate setup here; nothing is
refused as a duplicate.

### 2. Add endpoints for the models you want

On the entry, use **Add conversation agent** / **Add AI task** / **Add speech-to-text** /
**Add text-to-speech**. Each flow offers a **model dropdown populated from that
provider's own `GET /v1/models`**, read when you open the form, so it lists what is
actually available right then. The dropdown also accepts a typed-in name, for a provider
that routes models it does not advertise (LiteLLM wildcard routes, for instance), and
falls back to a plain text box if the endpoint will not list models at all.

Repeat per model. Name each endpoint something you will recognise in Assist — the
subentry title becomes the entity name.

The conversation wizard is four screens, each one kind of decision:

1. **Model Settings** — the wire dialect, the model, the persona, local-intent
   routing, the output cap, the history window, and one **Request Parameters**
   box for everything the profile adds to every request (conversation id,
   headers, body parameters).
2. **Turn Settings** — sampling (server defaults, or explicit top-p and
   temperature), and context injection with session exposure.
3. **Tools Settings** — the tool-loop budget, Home Assistant's own tool
   surface, behavioral tools, the API-call tool, and the web tools.
4. **Reasoning Settings** — how much the model thinks, and when.

Nothing is decided for you: "use server defaults" is a real checkbox, and an
unchecked one sends exactly what you type.

### Base URL rules

- Only `http` and `https` are accepted; the URL must include a host.
- Whitespace and trailing slashes are stripped.
- **Include the version path** if your server expects one. Most do: `/v1`.
- Credentials embedded in the URL (`https://user:pass@host/v1`) are **rejected**. Put
  the token in the API key field — it is stored as a secret and kept out of logs, while
  a base URL is echoed back in error and log messages.
- Re-authenticating (rotating the API key) **keeps** your configured base URL.

### Empty API keys

Local endpoints often require no auth. Leave the API key blank and the integration sends
the placeholder `not-required` — the OpenAI SDK refuses to build a client with no key at
all, so something has to be sent, and servers that ignore auth ignore it.

### Endpoint examples

| Server | Typical base URL |
| --- | --- |
| OpenAI | `https://api.openai.com/v1` |
| LiteLLM | `http://litellm.local:4000/v1` |
| vLLM | `http://vllm.local:8000/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Azure OpenAI (via a proxy) | your proxy's URL |

### Template variables in request fields

Values entered as Jinja render per request. The scope depends on the field:

| Field | Variables beyond Home Assistant's template environment |
| --- | --- |
| Custom headers (entry) | `conversation_id` |
| Custom headers (every endpoint type) | `conversation_id` where the request carries a conversation — merged over the entry's: same name overrides, empty value drops |
| Request parameters (conversation endpoint) | `session`, `pipeline` when "Expose session data" is on |
| Request parameters (TTS endpoint) | `voice`, `speed` |
| Context injection (conversation endpoint) | `device`, `area`, `floor`; plus `session`, `pipeline` when "Expose session data" is on |

With session data exposed, `session` carries the conversation id, the
authenticated user's id and display name (`None` for voice-satellite requests,
which carry no user), and the requesting device and satellite. `pipeline`
carries the assist pipeline run driving the request — its id, name and event
trail (`run-start`, `stt-start`, …) — or `None` when no pipeline drives it,
such as typed chat. Identity, speaker attribution and any per-request wire
values are composed from these in the template; nothing is injected
automatically.

The TTS variables mean one endpoint can tune each speaker differently instead of
duplicating the entry for every voice:

```yaml
temperature: "{{ 0.9 if voice == 'jinx' else 0.7 }}"
```

Template values must be quoted in YAML (`{% … %}` cannot start a bare value).
A template that produces a number keeps its type, so the request body receives
`0.9`, not the string `"0.9"`.

## Endpoint compatibility

This integration speaks OpenAI's **Responses API** natively. Conversation and AI Task
profiles also offer a **Chat Completions** wire dialect (an endpoint dropdown when you
add or edit the profile) for servers that do not implement `/v1/responses` —
the request, the stream, and the tool round trip are translated on the wire. Streaming,
tool calls, usage accounting and structured output carry over; the Responses-only bits
that Chat Completions has no equivalent for (`store`, encrypted reasoning) are dropped.

| Feature | Endpoint the server must implement |
| --- | --- |
| Setup / connection test | `GET /v1/models` |
| Conversation, AI Task | `POST /v1/responses`, or `POST /v1/chat/completions` when the profile is set to the Chat dialect |
| Text-to-speech | `POST /v1/audio/speech` |
| Speech-to-text | `POST /v1/audio/transcriptions` |

You only need the endpoints for the subentries you actually add. Check your server's
docs for Responses API support before filing a bug — LiteLLM and vLLM have it in recent
versions; several popular local servers still do not.

### Model names

Pick from the dropdown — the list comes from the endpoint's own `GET /v1/models`,
filtered by capability where the registry describes one (transcribe, speak, image,
decide). Nothing is preselected from a vendor's catalog: when discovery yields nothing,
the field is free-text and you name your own model.

- Temperature and top-p are only sent when you change them from 1.0 (the API default).
  Reasoning models reject both, and a gateway alias such as LiteLLM's `openai-mid` gives
  no hint that it is one, so leave them at 1.0 for an alias that routes to a reasoning
  model.
- Structured AI Task output asks for strict mode on the response format, not inside
  the JSON schema, so the schema also works for Anthropic models through LiteLLM.
- A reply cut off before it finished raises "Endpoint response incomplete", including
  LiteLLM's form of it (a completed response with status `incomplete`). An AI Task reply
  with no text raises "The model returned no text". Both are common with thinking models,
  whose reasoning counts toward **Maximum tokens**: raise it on the AI Task endpoint (4096
  or more for Claude with thinking) if you see them.

## What the layer does NOT do

The integration sends only what your profile explicitly asks for. Concretely it never
sends: service tiers, response storage flags, hosted web-search or code-interpreter
tools, reasoning summaries, verbosity, prompt-cache retention, or encrypted-reasoning
includes. There are no model-name checks anywhere — nothing is offered or withheld based
on a name prefix, so a gateway alias behaves exactly like the model behind it.

Reasoning effort is the single reasoning knob: **Server default** sends nothing (the
endpoint decides), **off** sends `reasoning: {"effort": "none"}`, other levels pass
through as-is.

## Credit

This integration is based on the OpenAI Conversation integration that ships with Home
Assistant core (Apache-2.0) — the API request/response handling follows its design.

Several features were inspired by projects that explored this territory first:

- [adamjs83/ha-openai-compatible](https://github.com/adamjs83/ha-openai-compatible) —
  the shape of pointing conversation, AI Task, STT and TTS at any user-configurable
  OpenAI-compatible base URL.
- [skye-harris/hass_local_openai_llm](https://github.com/skye-harris/hass_local_openai_llm) —
  generation knobs, the `stop_talking` control, and Qwen3-class request quirks adopted
  from its design and pull requests.
- [danfulton72/ha_llama_ai_task](https://github.com/danfulton72/ha_llama_ai_task) —
  running AI Tasks against a local llama.cpp endpoint.

With thanks — those projects charted this territory first.

The manifest requires `openai>=2.45.0` rather than an exact pin: Home Assistant
installs custom-integration requirements against its own package constraints, so an
exact pin stops the integration loading whenever core bumps `openai`.

Base-URL handling lives in its own module,
[`url_util.py`](custom_components/ha_assist_openai_compatible/url_util.py).

Installing this alongside other OpenAI integrations is fine — different domain, separate
config entries. So is installing it next to other local OpenAI integrations: this one's
domain is `ha_assist_openai_compatible`, chosen to coexist. This is **not** an official
Home Assistant integration and is not affiliated with or endorsed by OpenAI.

## Development

Requires Python 3.14+ (Home Assistant 2026.12's floor).

```bash
pip install -r requirements_test.txt
pytest tests/ -v
```

The suite is a regression net over the config flow, request building, and entity
behavior — snapshots pin exactly what goes on the wire.

## Releases

Marketplace (and HACS before it) falls back to the default branch when a repository has no releases, so
every download looks identical and there is no way to tell what is installed. Tagged
releases fix that, and Home Assistant shows `manifest.json`'s version on the
integration page.

Versions are `0.x` while the config entry shape is still changing; `1.0.0` when it
settles.

To cut one:

```bash
python scripts/release.py 0.2.0
git push origin main --follow-tags
```

The script bumps `manifest.json`, commits, and creates the annotated tag `v0.2.0`; if the
manifest was already bumped (alongside its [CHANGELOG](CHANGELOG.md) entry), it only tags. It
deliberately does not push — pushing the tag is what publishes. The tag version and the
manifest version must agree (Marketplace reads the tag, HA reads the manifest; when they
drift you install "v0.2.0" and it reports 0.1.0). A release workflow enforcing this is
re-added when the repo is published.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
