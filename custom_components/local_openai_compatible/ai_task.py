"""AI Task integration for OpenAI."""

from __future__ import annotations

import base64
import json
from json import JSONDecodeError
import logging
from typing import TYPE_CHECKING, Any, override

import openai
from openai.types.responses.response_output_item import ImageGenerationCall

from homeassistant.components import ai_task, conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util.json import json_loads

from .const import CONF_CHAT_MODEL, CONF_IMAGE_MODEL
from .entity import OpenAIBaseLLMEntity

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenAIConfigEntry

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0

# Decision inference is a single encoder pass -- fast even on modest GPUs --
# but it rides whatever proxy fronts it, so allow for hop latency.
SYSTEMONE_TIMEOUT = 30.0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI Task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type == "ai_task_data":
            entities: list[ai_task.AITaskEntity] = [OpenAITaskEntity(config_entry, subentry)]
        elif subentry.subentry_type == "ai_task_evaluate":
            entities = [OpenAIEvaluateEntity(config_entry, subentry)]
        else:
            continue

        async_add_entities(
            entities,
            config_subentry_id=subentry.subentry_id,
        )


class OpenAITaskEntity(
    ai_task.AITaskEntity,
    OpenAIBaseLLMEntity,
):
    """OpenAI AI Task entity."""

    def __init__(self, entry: OpenAIConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        self._attr_supported_features = (
            ai_task.AITaskEntityFeature.GENERATE_DATA
            | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        )
        # Image generation is opt-in: advertised only when the subentry
        # selects an image model, never inferred from the chat model's name.
        if self.subentry.data.get(CONF_IMAGE_MODEL):
            self._attr_supported_features |= ai_task.AITaskEntityFeature.GENERATE_IMAGE

    @override
    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        await self._async_handle_chat_log(
            chat_log, task.name, task.structure, max_iterations=1000
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        text = chat_log.content[-1].content or ""
        if not text.strip():
            # A thinking model can spend its whole reply on reasoning and send
            # no text (content None); say so instead of returning "".
            raise HomeAssistantError("The model returned no text")

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )
        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            _LOGGER.error(
                "Failed to parse JSON response: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError("Error with OpenAI structured response") from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    @override
    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle a generate image task."""
        await self._async_handle_chat_log(chat_log, task.name, force_image=True)

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        image_call: ImageGenerationCall | None = None
        for content in reversed(chat_log.content):
            if not isinstance(content, conversation.AssistantContent):
                break
            if isinstance(content.native, ImageGenerationCall):
                if image_call is None or image_call.result is None:
                    image_call = content.native
                else:  # Remove image data from chat log to save memory
                    content.native.result = None

        if image_call is None or image_call.result is None:
            raise HomeAssistantError("No image returned")

        image_data = base64.b64decode(image_call.result)
        image_call.result = None

        if hasattr(image_call, "output_format") and (
            output_format := image_call.output_format
        ):
            mime_type = f"image/{output_format}"
        else:
            mime_type = "image/png"

        if hasattr(image_call, "size") and (size := image_call.size):
            width, height = tuple(size.split("x"))
        else:
            width, height = None, None

        return ai_task.GenImageTaskResult(
            image_data=image_data,
            conversation_id=chat_log.conversation_id,
            mime_type=mime_type,
            width=int(width) if width else None,
            height=int(height) if height else None,
            model=self.subentry.data.get(CONF_IMAGE_MODEL),
            revised_prompt=image_call.revised_prompt
            if hasattr(image_call, "revised_prompt")
            else None,
        )


def _systemone_url(client: openai.AsyncOpenAI) -> str:
    """Absolute URL for the System One endpoint, under the client's /v1 prefix.

    Same construction as the voice registry URL: resolved from the SDK's own
    base_url (HA hands the OpenAI client a shared httpx client, which does not
    carry the base_url), returned as a plain string.
    """
    base = client.base_url
    if not base.path.endswith("/"):
        base = base.copy_with(path=base.path + "/")
    return str(base.join("systemone"))


def _systemone_question(question_id: str, question: Any) -> dict[str, Any]:
    """Build a System One question from an evaluation question.

    The shapes are identical by design -- HA's noul/choice/score types mirror
    llama.cpp's decision schema, so this only attaches the question name.
    """
    built: dict[str, Any] = {
        "name": question_id,
        "type": question["type"],
        "instructions": question["instructions"],
    }
    if "criteria" in question:
        built["criteria"] = question["criteria"]
    return built


def _systemone_answer(
    question_id: str, question: Any, raw: Any
) -> ai_task.EvaluationAnswer:
    """Validate one raw answer against its question."""
    if not isinstance(raw, dict):
        raise HomeAssistantError(f"Invalid answer for question {question_id}")

    qtype = question["type"]
    if qtype == "noul":
        value = raw.get("noul")
        if raw.get("type") != "noul" or not isinstance(value, (int, float)) or isinstance(value, bool):
            raise HomeAssistantError(
                f"Endpoint returned a non-noul answer for {question_id}"
            )
        return ai_task.NoulAnswer(noul=float(value))

    if qtype == "choice":
        probabilities = raw.get("probabilities")
        choice = raw.get("choice")
        if (
            raw.get("type") != "choice"
            or not isinstance(choice, str)
            or choice not in question["criteria"]
            or not isinstance(probabilities, dict)
            or probabilities.keys() != question["criteria"].keys()
        ):
            raise HomeAssistantError(
                f"Endpoint returned an invalid choice answer for {question_id}"
            )
        return ai_task.ChoiceAnswer(
            choice=choice,
            probabilities={
                option: float(prob) for option, prob in probabilities.items()
            },
        )

    # score
    probabilities = raw.get("probabilities")
    score = raw.get("score")
    if (
        raw.get("type") != "score"
        or not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not isinstance(probabilities, dict)
        or len(probabilities) != len(question["criteria"])
    ):
        raise HomeAssistantError(
            f"Endpoint returned an invalid score answer for {question_id}"
        )
    try:
        ordered = sorted(probabilities.items(), key=lambda item: int(item[0]))
        levels = [float(prob) for _, prob in ordered]
    except (ValueError, TypeError) as err:
        raise HomeAssistantError(
            f"Endpoint returned unkeyed score probabilities for {question_id}"
        ) from err
    return ai_task.ScoreAnswer(score=float(score), probabilities=levels)


class OpenAIEvaluateEntity(
    ai_task.AITaskEntity,
    OpenAIBaseLLMEntity,
):
    """Decision-model evaluator over the llama.cpp System One endpoint.

    Unlike the generative task entity, this answers questions against a
    discriminative model: the request carries the options, the response
    carries calibrated probabilities -- no generation, no chat log.
    The endpoint is the native /v1/systemone route, served directly by
    llama.cpp (behind llama-swap) and also exposed by LiteLLM, so this
    speaks to either without a format conversion.
    """

    def __init__(self, entry: OpenAIConfigEntry, subentry: ConfigSubentry) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        # Text-only for now: llama.cpp accepts image state, but a vision
        # decision model (OpenJev class) is not wired up yet.
        self._attr_supported_features = ai_task.AITaskEntityFeature.EVALUATE

    @override
    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Answer the task's questions with the decision model."""
        state = task.state
        state_text = state if isinstance(state, str) else json.dumps(state)
        body = {
            "model": self.subentry.data.get(CONF_CHAT_MODEL),
            "state": state_text,
            "questions": [
                _systemone_question(question_id, question)
                for question_id, question in task.questions.items()
            ],
        }

        client = self.entry.runtime_data
        # Custom HTTP headers (provider merged with this profile's) ride on
        # the raw post too; the Authorization built from the entry's key
        # stays unless an explicitly configured header names it.
        headers = {"Authorization": f"Bearer {client.api_key}"}
        headers.update(self._custom_headers())
        try:
            # The SDK has no typed route for this path, so borrow its
            # underlying httpx client and pass the Authorization header
            # explicitly -- same as the voice registry fetch (see voice_list).
            response = await client._client.post(
                _systemone_url(client),
                json=body,
                headers=headers,
                timeout=SYSTEMONE_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as err:  # noqa: BLE001 - surfaced as HA error below
            raise HomeAssistantError(f"Error during evaluation: {err}") from err

        raw_answers = payload.get("answers") if isinstance(payload, dict) else None
        if not isinstance(raw_answers, dict):
            raise HomeAssistantError("The endpoint returned no answers")

        answers: dict[str, ai_task.EvaluationAnswer] = {}
        for question_id, question in task.questions.items():
            if question_id not in raw_answers:
                raise HomeAssistantError(
                    f"The endpoint returned no answer for {question_id}"
                )
            answers[question_id] = _systemone_answer(
                question_id, question, raw_answers[question_id]
            )

        return ai_task.EvaluationTaskResult(answers=answers)
