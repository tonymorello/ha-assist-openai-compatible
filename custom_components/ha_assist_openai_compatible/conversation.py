"""Conversation support for OpenAI."""

import logging
import re
from typing import Literal, override

from homeassistant.components import conversation
from homeassistant.components.conversation import chat_log as chat_log_module
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.intent import INTENT_RESPOND, IntentResponseErrorCode

from . import OpenAIConfigEntry
from .const import CONF_ALWAYS_FOLLOW_UP, CONF_LOCAL_INTENTS_FIRST, DOMAIN
from .entity import OpenAIBaseLLMEntity

PARALLEL_UPDATES = 0
_LOGGER = logging.getLogger(__name__)

# Built-in-parser errors that mean "the local engine could not answer this"
# and therefore belong to the LLM. Anything else is a local success or a
# hard failure, and is returned without calling the model.
_ESCALATE_ERROR_CODES = frozenset(
    {
        IntentResponseErrorCode.NO_INTENT_MATCH,
        IntentResponseErrorCode.NO_VALID_TARGETS,
        IntentResponseErrorCode.FAILED_TO_HANDLE,
    }
)

# Diarization speaker tag as the STT side-channel merges it into the
# transcript body: a bracketed name at the start of a line, e.g.
# "[Tony] dim the lights". Sentence triggers and hassil templates match
# the whole text, so a tagged line can never match one; the local intent
# engine must see the untagged utterance instead.
_SPEAKER_TAG_RE = re.compile(r"^\[[^\]]+\]\s*(.*)$")


def _local_intent_text(text: str) -> str:
    """The transcript to hand the local intent engine.

    Voice transcripts arrive with per-segment speaker tags; the utterance
    directed at the assistant is the last non-empty tagged segment
    (earlier ones are ambient speech caught in the capture window, and a
    trailing empty one carries no request). Untagged text — typed input,
    or any transcript the tags did not shape — passes through untouched,
    and so does an all-empty transcript, so we never feed the engine
    nothing.
    """
    segments = [
        match.group(1).strip()
        for line in text.splitlines()
        if (match := _SPEAKER_TAG_RE.match(line))
    ]
    if not segments:
        return text
    return next((seg for seg in reversed(segments) if seg), text)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue

        async_add_entities(
            [OpenAIConversationEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenAIConversationEntity(
    conversation.ConversationEntity,
    conversation.AbstractConversationAgent,
    OpenAIBaseLLMEntity,
):
    """OpenAI conversation agent."""

    _attr_supports_streaming = True

    def __init__(self, entry: OpenAIConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the agent."""
        super().__init__(entry, subentry)
        if self.subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    @override
    async def async_added_to_hass(self) -> None:
        """When entity is added to Home Assistant."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    @override
    async def async_will_remove_from_hass(self) -> None:
        """When entity will be removed from Home Assistant."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process the user input and call the API."""
        options = self.subentry.data

        # Local-first (default on, opt-out per profile): plain intents —
        # sentence triggers, hassil templates, gazetteer fallback — are
        # answered by core's built-in engine, which never calls an LLM.
        # Only when it declines to answer do we spend a model call.
        # async_converse(HOME_ASSISTANT_AGENT) reaches core's DefaultAgent;
        # the active chat-session contextvar makes it share our conversation
        # id, so its own session context stays in sync.
        if options.get(CONF_LOCAL_INTENTS_FIRST, True):
            # Run the local engine behind a shadow chat log: its decline text
            # ("Sorry, I couldn't understand that") would otherwise land in
            # our history and shift the request shape. The conversation id is
            # kept so core's per-conversation context (gazetteer targets)
            # still carries; successful exchanges are bridged below.
            shadow_token = chat_log_module.current_chat_log.set(
                chat_log_module.ChatLog(self.hass, chat_log.conversation_id)
            )
            try:
                local_result = await conversation.async_converse(
                    self.hass,
                    _local_intent_text(user_input.text),
                    chat_log.conversation_id,
                    user_input.context,
                    language=user_input.language,
                    agent_id=conversation.HOME_ASSISTANT_AGENT,
                    device_id=user_input.device_id,
                    satellite_id=user_input.satellite_id,
                )
            except (ValueError, HomeAssistantError) as err:
                _LOGGER.debug("Local intent engine unavailable: %s", err)
            else:
                matched_conversation = (
                    local_result.response.intent is not None
                    and local_result.response.intent.intent_type == INTENT_RESPOND
                )
                if (
                    local_result.response.error_code not in _ESCALATE_ERROR_CODES
                    and not matched_conversation
                ):
                    speech = local_result.response.speech.get("plain", {}).get(
                        "speech", ""
                    )
                    # Bridge the exchange into our chat log so later LLM turns
                    # keep the referent ("now set it to 50%") even though the
                    # answer came from the local engine.
                    chat_log.async_add_assistant_content_without_tools(
                        conversation.AssistantContent(
                            agent_id=user_input.agent_id, content=speech
                        )
                    )
                    return conversation.ConversationResult(
                        response=local_result.response,
                        conversation_id=chat_log.conversation_id,
                    )
            finally:
                chat_log_module.current_chat_log.reset(shadow_token)

        try:
            await chat_log.async_provide_llm_data(
                # Pass our entity id, not the integration domain: LLM APIs
                # (e.g. Assist Memory) use it to scope per agent, so memory
                # follows the agent's name across provider changes.
                user_input.as_llm_context(self.entity_id),
                options.get(CONF_LLM_HASS_API),
                options.get(CONF_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        self._voice_continue_signal = None
        await self._async_handle_chat_log(chat_log, user_input=user_input)

        result = conversation.async_get_result_from_chat_log(user_input, chat_log)
        # Explicit tool signals win over the profile toggle: stop_talking
        # closes the follow-up even when always-continue is on, and follow_up
        # opens it even when the answer did not end in a question. With no
        # signal and the toggle off, HA core's own heuristic applies.
        if self._voice_continue_signal is not None:
            result.continue_conversation = self._voice_continue_signal
        elif options.get(CONF_ALWAYS_FOLLOW_UP, False):
            result.continue_conversation = True
        return result
