"""Internal LLM tools exposed by this integration but not registered globally."""

import probatio

from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm

from ..const import DOMAIN, LOGGER, TOOL_NAME_FOLLOW_UP, TOOL_NAME_STOP_TALKING


class FollowUpTool(llm.Tool):
    """Keep the voice conversation open when the model calls this tool.

    The counterpart of stop_talking: the model finishes its spoken answer and
    calls this as its last action to signal that it expects the user's reply —
    the mic reopens without the answer having to end in a question. The
    description names the consequence (the mic closes otherwise) because
    models under-use no-argument tools when the effect of skipping them is
    invisible. Handled by the conversation entity (sets
    ConversationResult.continue_conversation); never registered in HA's global
    API registry.
    """

    integration = DOMAIN

    name = TOOL_NAME_FOLLOW_UP
    description = (
        "Call this as your last action when your answer ends WITHOUT a "
        "question mark but you want the user's reply — e.g. you stated "
        "something they might correct, confirm, or build on. Without this "
        "call the microphone closes and the user must use the wake word "
        "again. If your answer ends in a question the mic stays open on "
        "its own; call this only when it does not."
    )
    parameters = probatio.Schema({})

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Acknowledge the call; the conversation entity opens the follow-up."""
        LOGGER.debug("FollowUpTool called by LLM")
        return llm.ToolResult(data={})


class StopTalkingTool(llm.Tool):
    """End the conversation turn silently when the model calls this tool.

    Replaces the "produce a single dot to stay quiet" prompt workaround: the
    model calls it by itself and the harness ends the turn with empty speech.
    This is an internal tool -- it is appended to the exposed tool list in the
    conversation entity and handled there, never registered in HA's global API
    registry (so MergedAPI namespacing does not apply). The reference design is
    hass_local_openai_llm's tools/stop_talking.py.
    """

    integration = DOMAIN

    name = TOOL_NAME_STOP_TALKING
    description = (
        "Call this tool by itself if the user has requested that you stop "
        "talking, when you choose to stay silent, or in situations where "
        "you are instructed to not respond."
    )
    parameters = probatio.Schema({})

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Acknowledge the call; the conversation entity halts the turn."""
        LOGGER.debug("StopTalkingTool called by LLM")
        return llm.ToolResult(data={})
