# Changelog

Versions match `custom_components/ha_assist_openai_compatible/manifest.json` and the `v*` release
tags.

## 0.3.0 — 2026-12-23

- New **Expose session data** toggle on conversation endpoints. When on, the
  context-injection and request-parameter templates receive `session` (the
  conversation id, the authenticated user's id and display name, the
  requesting device and satellite) and `pipeline` (the live assist pipeline
  run driving the request — its id, name and event trail, found by the
  conversation id the run carries). The context is passed as it exists and
  extracted in the template, so any backend shape is the user's to read:
  which speech-to-text engine served the turn, its audio metadata, or a
  speaker composed into the prompt. No pipeline (typed chat) or core
  internals moved means `pipeline` is `None`, never a failed request.
- **Pass user id** is removed: its automatic wire value (`metadata.user_id`),
  the per-turn name stamp and the `username` template variable are all
  replaced by composing turns from `session` in the injection template —
  one mechanism instead of three hidden ones. Profiles that stored the old
  toggle keep their exposure (it maps to the new one on read) until saved,
  and the legacy key leaves storage on that save. **Pass session id** is
  unchanged: it remains the one-click way to send the conversation id to the
  server.
- **The configuration wizard is reorganised into four screens** — Model
  Settings, Turn Settings, Tools Settings, Reasoning Settings — each holding
  one kind of decision. Request envelope (conversation id, headers, body
  parameters) now lives together in one box on the first screen; the Home
  Assistant tool surface moved to the tools screen, where the tools it
  enables live; the reasoning vocabulary grew `minimal`, `max` and `ultra`
  beside the existing levels, passed through verbatim. **Recommended model
  settings is removed**: generation is explicit now, with a **Use server
  defaults** checkbox that sends neither top-p nor temperature (and drops
  stored ones), while an unchecked box sends exactly what you type —
  including values equal to an API default, because the choice is yours.
  Profiles that never tuned sampling behave as before: nothing was sent.

## 0.2.0 — 2026-12-23

- The STT entity's attributes are now the endpoint's response body verbatim:
  declared `text` plus every undeclared field the endpoint emitted, each at
  attribute root under the name the endpoint chose. Nothing is filtered,
  renamed or nested — what the endpoint outputs is the user's configuration
  choice, and custom metadata reaches templates and automations without
  adapter code. Fields named after Home Assistant's own entity API
  (`friendly_name`, `icon`, `device_class`, …) are dropped with a debug log
  rather than shadowing the entity. The previous hardcoded side-channel names
  (`speaker`, `confidence`) are no longer special: they appear because the
  endpoint emits them, and a stock endpoint yields just its text.
- The tool-budget instruction is phrased as a declarative constraint line
  instead of a sentence addressed to the model. Chatty instructions came back
  echoed as assistant content — a live run spoke
  `[System: You should stop making tool calls and give your final answer.]`
  before the actual answer, and assistant content is what gets spoken and
  stored. Declarative limits read as configuration; prose reads as dialogue.
- The speech-to-text config form groups custom HTTP headers and custom request
  parameters in a collapsible *Advanced settings* box, the same shape the
  text-to-speech profile already used: the endpoint-tuning fields stay off the
  screen until a profile actually carries them, and open when one is being
  created or already has values.
- Clearing the STT instructions or a conversation persona now removes the
  stored value instead of silently re-persisting it. Home Assistant submits an
  empty optional field as absent, so a field with no explicit removal survives
  the save — the same cleared-field bug this release fixes elsewhere. The
  instructions field also no longer re-presents the built-in default on
  reopen: an empty field now renders empty, and the default is applied at
  request time as before.

## 0.1.1 — 2026-12-22

- Voice transcripts carrying diarization speaker tags (`[Tony] dim the lights`) no
  longer block sentence triggers and hassil intents: the local-first engine receives
  the untagged utterance aimed at the assistant (the last non-empty tagged segment),
  so trigger-sentence automations fire from voice again. The model, chat log, memory
  and dashboard keep the tagged text; typed input passes through untouched.

## 0.1.0 — 2026-12-22 (first public release)

First release of the standalone repository: a layer that speaks the OpenAI Responses API
**shape** against any compatible endpoint — LiteLLM, vLLM, llama.cpp, your own gateway —
and no vendor conventions.

Requires **Home Assistant 2026.12.0 or newer** — older releases are not supported
(earlier releases carry known vulnerabilities, and the integration is built against
the 2026.12 LLM API registry). `hacs.json` refuses installs below the floor; there
are no compatibility shims for older releases.

- Conversation agent, AI Task, STT and TTS entities; model discovery from the endpoint
  itself (`/v1/models` filtered by capability, `/v1/audio/voices` for speakers)
- Reasoning effort as a single knob (server default sends nothing; off sends
  `effort: none`; levels pass through). No model-name checks anywhere: nothing is
  offered or withheld based on a name prefix.
- No default endpoint or model: `base_url` is required (field description shows the
  `http://host:port/v1` shape); model fields preselect only from what the endpoint
  advertises.
- Per-profile request parameters and custom headers on the first panel of every
  endpoint type (profile headers merge over entry-level ones: same name
  overrides, empty value drops), edited as YAML
  mappings: nesting sends nested objects, numbers and booleans are sent as written,
  and string values are Jinja templates rendered per request (headers with
  `conversation_id` in scope).
  tool-call budget, local-intents-first, history round trimming (explicit N, blank
  sends everything), prior-thinking replay toggle (Chat dialect),
  `ha_assist_openai_compatible_generation_complete` observability event,
  `stop_talking`/`follow_up` voice controls,
  sentence-pipelined streaming TTS with per-profile pronunciation word substitutions
  (a YAML mapping applied to the request only — chat logs keep the original words)
  and a text-normalization toggle (default on) that rewrites markdown, emoji, tables
  and lists into plain prose before the text reaches the speech model,
  decision-model evaluation entities.
- Per-profile wire dialect: conversation and AI Task speak the Responses API by default
  and can be switched to Chat Completions for endpoints without `/v1/responses`.
- Config entries written by earlier builds migrate automatically (entry minor 9:
  `api_mode` and the removed OpenAI-only option keys are dropped; entry minor 10:
  stored `key=value` pair lists become YAML text).
- The openai SDK's lazily-resolved resource modules are pre-imported when the
  integration is loaded (in the loader's executor), so no first request ever runs
  a blocking `import_module` inside Home Assistant's event loop.
