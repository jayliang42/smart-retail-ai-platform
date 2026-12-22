"""Claude (Anthropic Messages API) implementation of the Copilot ``AgentModel``.

It plugs into the same ``AgentRunner`` as the OpenAI implementation: the runner keeps the
step limit, retries, tool gateway, approvals and citation checks; this module only translates
one model turn to and from the Messages API.

* Tools are sent with ``strict: true`` using the same strict schemas as the OpenAI path.
* The final answer uses structured output (``output_config.format``) with the
  ``GeneratedCopilotAnswer`` schema, so citations can be validated as before.
* Thinking stays on (adaptive); ``effort`` controls depth and cost.
* ``fallbacks: "default"`` lets the API re-run a request that the model declines for policy
  reasons on Anthropic's default fallback model, instead of the turn simply stopping.
* Assistant turns are appended unchanged (thinking blocks included), as the API requires.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Literal, cast

from anthropic import (
    Anthropic,
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from anthropic.types.beta import (
    BetaContentBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaOutputConfigParam,
    BetaToolParam,
    BetaToolResultBlockParam,
)
from pydantic import ValidationError
from pydantic_core import to_jsonable_python

from smart_retail.copilot.agent import (
    SYSTEM_INSTRUCTIONS,
    AgentProtocolError,
    AgentSession,
    AgentTurn,
    ModelUsage,
    TransientAgentError,
    render_initial_message,
)
from smart_retail.copilot.models import ConversationMessage, GeneratedCopilotAnswer
from smart_retail.copilot.tools import (
    ToolDefinition,
    ToolExecutionResult,
    ToolInvocation,
    ToolStatus,
    strict_tool_schema,
)
from smart_retail.knowledge.models import KnowledgeSearchResult

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-6"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeAgentModel:
    def __init__(
        self,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        client: Anthropic | None = None,
        *,
        effort: str = "medium",
        max_tokens: int = 16_000,
        request_timeout_seconds: float = 120.0,
        mission: str | None = None,
        use_fallbacks: bool = True,
    ) -> None:
        if effort not in _EFFORTS:
            raise ValueError(f"effort must be one of {sorted(_EFFORTS)}")
        if request_timeout_seconds <= 0 or max_tokens <= 0:
            raise ValueError("request_timeout_seconds and max_tokens must be positive")
        self._model = model
        # The AgentRunner owns retries, so the SDK's own retries are turned off.
        self._client = (client or Anthropic()).with_options(
            max_retries=0,
            timeout=request_timeout_seconds,
        )
        self._effort = cast(Effort, effort)
        self._max_tokens = max_tokens
        self._use_fallbacks = use_fallbacks
        self._instructions = SYSTEM_INSTRUCTIONS
        if mission and mission.strip():
            self._instructions += (
                "\nDeployment mission and standing rules, set by the operator of this "
                f"deployment:\n{mission.strip()}\n"
            )
        self._output_config: BetaOutputConfigParam = {
            "effort": self._effort,
            "format": {"type": "json_schema", "schema": strict_tool_schema(GeneratedCopilotAnswer)},
        }
        self.name = f"anthropic_messages_agent:{model}"

    def start(
        self,
        question: str,
        context: Sequence[KnowledgeSearchResult],
        tools: Sequence[ToolDefinition],
        *,
        requester: str,
        history: Sequence[ConversationMessage] = (),
    ) -> AgentSession:
        messages: list[BetaMessageParam] = []
        for message in history:
            if message.role == "user":
                messages.append({"role": "user", "content": message.content})
            else:
                messages.append({"role": "assistant", "content": message.content})
        messages.append(
            {"role": "user", "content": render_initial_message(question, context, requester)}
        )
        return _ClaudeAgentSession(self, messages, tools)

    def create(
        self,
        messages: Sequence[BetaMessageParam],
        tools: Sequence[BetaToolParam],
    ) -> BetaMessage:
        try:
            if self._use_fallbacks:
                return self._client.beta.messages.create(
                    model=self._model,
                    max_tokens=self._max_tokens,
                    system=self._instructions,
                    messages=messages,
                    tools=tools,
                    thinking={"type": "adaptive"},
                    output_config=self._output_config,
                    betas=[_FALLBACK_BETA],
                    fallbacks="default",
                )
            return self._client.beta.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._instructions,
                messages=messages,
                tools=tools,
                thinking={"type": "adaptive"},
                output_config=self._output_config,
            )
        except (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        ) as exc:
            raise TransientAgentError(f"transient Anthropic error: {type(exc).__name__}") from exc
        except BadRequestError as exc:
            raise AgentProtocolError(f"Anthropic rejected the request: {exc.message}") from exc


class _ClaudeAgentSession:
    def __init__(
        self,
        model: ClaudeAgentModel,
        messages: list[BetaMessageParam],
        tools: Sequence[ToolDefinition],
    ) -> None:
        self._model = model
        self._messages = messages
        self._tools: list[BetaToolParam] = [
            {
                "name": definition.name,
                "description": definition.description,
                "input_schema": cast(dict[str, object], definition.parameters),
                "strict": True,
            }
            for definition in tools
        ]
        self._submitted_tool_results: set[str] = set()

    def next_turn(self, tool_results: Sequence[ToolExecutionResult]) -> AgentTurn:
        new_results = [
            result for result in tool_results if result.call_id not in self._submitted_tool_results
        ]
        if new_results:
            # All results of one assistant turn go back in a single user message.
            self._messages.append(
                {"role": "user", "content": [_tool_result_block(result) for result in new_results]}
            )
            self._submitted_tool_results.update(result.call_id for result in new_results)

        response = self._model.create(self._messages, self._tools)
        usage = ModelUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        stop_reason = response.stop_reason
        if stop_reason == "schema_enforcement_failed":
            # Billed but unusable output; the runner's bounded retry sends the request again.
            raise TransientAgentError("Claude output did not match the schema")
        if stop_reason == "refusal":
            raise AgentProtocolError("Claude declined this request")
        if stop_reason == "max_tokens":
            raise AgentProtocolError("Claude reached max_tokens before finishing the turn")

        # Keep the assistant turn exactly as returned (thinking and fallback blocks included).
        self._messages.append(
            {
                "role": "assistant",
                "content": [
                    cast(BetaContentBlockParam, block.to_dict()) for block in response.content
                ],
            }
        )

        if stop_reason == "tool_use":
            calls = tuple(
                ToolInvocation(
                    call_id=block.id,
                    name=block.name,
                    arguments=dict(block.input),
                )
                for block in response.content
                if block.type == "tool_use"
            )
            if not calls:
                raise AgentProtocolError("Claude stopped for tool use without a tool call")
            return AgentTurn(tool_calls=calls, usage=usage)

        if stop_reason != "end_turn":
            raise AgentProtocolError(f"unexpected Claude stop reason: {stop_reason}")
        texts = [block.text for block in response.content if block.type == "text"]
        if not texts:
            raise AgentProtocolError("Claude returned no final answer")
        try:
            answer = GeneratedCopilotAnswer.model_validate(json.loads(texts[-1]))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise AgentProtocolError("Claude's final answer did not match the schema") from exc
        return AgentTurn(answer=answer, usage=usage)


def _tool_result_block(result: ToolExecutionResult) -> BetaToolResultBlockParam:
    payload = cast(dict[str, object], to_jsonable_python(asdict(result)))
    payload["evidence_id"] = result.citation
    return {
        "type": "tool_result",
        "tool_use_id": result.call_id,
        "content": json.dumps(payload, sort_keys=True),
        "is_error": result.status is ToolStatus.ERROR,
    }
