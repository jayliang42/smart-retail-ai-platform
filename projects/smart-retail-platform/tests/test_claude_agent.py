"""Tests for the Claude (Anthropic Messages API) agent model and provider selection."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import Anthropic
from pydantic import BaseModel, Field

from smart_retail.copilot.agent import (
    AgentProtocolError,
    AgentRunner,
    ModelCostRates,
    OpenAIAgentModel,
    TransientAgentError,
)
from smart_retail.copilot.anthropic_agent import ClaudeAgentModel
from smart_retail.copilot.models import ConversationMessage
from smart_retail.copilot.providers import (
    ProviderConfigurationError,
    agent_model_from_environment,
    configured_provider,
    cost_rates_from_environment,
)
from smart_retail.copilot.tools import ToolGateway, strict_tool_schema
from smart_retail.domain import InventoryAdjustment, Sku, Store
from smart_retail.knowledge.embedding import HashingEmbeddingProvider
from smart_retail.repositories.memory import InMemoryRetailRepository


@dataclass
class _Block:
    data: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.data[name]
        except KeyError:
            raise AttributeError(name) from None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


def _message(stop_reason: str, *blocks: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[_Block(block) for block in blocks],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def _thinking() -> dict[str, Any]:
    return {"type": "thinking", "thinking": "", "signature": "sig"}


def _final(answer: str, citations: list[str]) -> dict[str, Any]:
    payload = {"answer": answer, "citations": citations, "insufficient_evidence": False}
    return {"type": "text", "text": json.dumps(payload)}


Script = Callable[[dict[str, Any]], SimpleNamespace]


@dataclass
class _FakeMessages:
    script: list[Script]
    calls: list[dict[str, Any]] = field(default_factory=lambda: [])

    def create(self, **kwargs: Any) -> SimpleNamespace:
        # Copy the messages so later appends by the session do not change what was sent.
        kwargs = {**kwargs, "messages": json.loads(json.dumps(kwargs["messages"]))}
        self.calls.append(kwargs)
        return self.script[len(self.calls) - 1](kwargs)


class _FakeAnthropic:
    def __init__(self, script: list[Script]) -> None:
        self.messages = _FakeMessages(script)
        self.beta = SimpleNamespace(messages=self.messages)
        self.options: dict[str, Any] = {}

    def with_options(self, **options: Any) -> "_FakeAnthropic":
        self.options = options
        return self


def _repository() -> InMemoryRetailRepository:
    repository = InMemoryRetailRepository()
    repository.create_store(Store("store-1", "Chicago Loop"))
    repository.create_sku(Sku("sku-1", "Whole Milk"))
    repository.adjust_inventory(InventoryAdjustment("seed-1", "store-1", "sku-1", 12, "seed"))
    return repository


def _model(client: _FakeAnthropic, **kwargs: Any) -> ClaudeAgentModel:
    return ClaudeAgentModel(client=cast(Anthropic, client), **kwargs)


def _evidence_from_last_tool_result(request: dict[str, Any]) -> str:
    last = request["messages"][-1]
    assert last["role"] == "user"
    result = last["content"][0]
    assert result["type"] == "tool_result"
    return json.loads(result["content"])["evidence_id"]


def test_claude_agent_runs_tools_and_returns_a_grounded_answer() -> None:
    client = _FakeAnthropic(
        [
            lambda _: _message(
                "tool_use",
                _thinking(),
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_inventory",
                    "input": {"store_id": "store-1", "sku": "sku-1"},
                },
            ),
            lambda request: _message(
                "end_turn",
                _thinking(),
                _final(
                    "Chicago Loop has 12 Whole Milk.",
                    [_evidence_from_last_tool_result(request)],
                ),
            ),
        ]
    )
    model = _model(client, effort="high", mission="Keep dairy cold.")

    result = AgentRunner(
        _repository(),
        HashingEmbeddingProvider(),
        model,
        sleep=lambda _: None,
        cost_rates=ModelCostRates(Decimal(4), Decimal(20)),
    ).run(
        "How much whole milk does store-1 have?",
        requester="manager-1",
        history=[
            ConversationMessage(role="user", content="Hi"),
            ConversationMessage(role="assistant", content="Hello"),
        ],
    )

    assert result.answer.answer == "Chicago Loop has 12 Whole Milk."
    assert result.telemetry.input_tokens == 200
    assert result.telemetry.estimated_cost_usd == Decimal("0.0016")
    assert model.name == "anthropic_messages_agent:claude-opus-5-6"
    assert client.options == {"max_retries": 0, "timeout": 120.0}

    first, second = client.messages.calls
    assert first["model"] == "claude-opus-5-6"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"]["effort"] == "high"
    assert first["output_config"]["format"]["type"] == "json_schema"
    assert first["fallbacks"] == "default"
    assert first["betas"] == ["server-side-fallback-2026-07-01"]
    assert "Keep dairy cold." in first["system"]
    assert [message["role"] for message in first["messages"]] == ["user", "assistant", "user"]
    tools = {tool["name"]: tool for tool in first["tools"]}
    assert tools["get_inventory"]["strict"] is True
    assert tools["get_inventory"]["input_schema"]["additionalProperties"] is False

    # The assistant turn is replayed unchanged, thinking block included, then the results.
    assistant, results = second["messages"][-2:]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0]["type"] == "thinking"
    assert results["content"][0]["tool_use_id"] == "toolu_1"
    assert results["content"][0]["is_error"] is False


def test_claude_agent_retries_output_that_failed_the_schema() -> None:
    client = _FakeAnthropic(
        [
            lambda _: _message("schema_enforcement_failed", {"type": "text", "text": "{"}),
            lambda _: _message(
                "end_turn",
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "answer": "Which store do you mean?",
                            "citations": [],
                            "insufficient_evidence": True,
                        }
                    ),
                },
            ),
        ]
    )

    result = AgentRunner(
        _repository(), HashingEmbeddingProvider(), _model(client), sleep=lambda _: None
    ).run("Check the milk", requester="manager-1")

    assert result.answer.insufficient_evidence
    assert len(client.messages.calls) == 2
    # The discarded response was never appended to the conversation.
    assert [m["role"] for m in client.messages.calls[1]["messages"]] == ["user"]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "pause_turn"])
def test_claude_agent_does_not_run_tools_after_an_unusable_stop(stop_reason: str) -> None:
    client = _FakeAnthropic([lambda _: _message(stop_reason)])
    session = _model(client).start(
        "Check the milk", [], ToolGateway(_repository()).definitions, requester="manager-1"
    )

    with pytest.raises(AgentProtocolError):
        session.next_turn([])


def test_schema_enforcement_failure_is_retryable() -> None:
    client = _FakeAnthropic([lambda _: _message("schema_enforcement_failed")])
    session = _model(client).start("Check the milk", [], [], requester="manager-1")

    with pytest.raises(TransientAgentError):
        session.next_turn([])


def test_claude_agent_rejects_an_unknown_effort() -> None:
    with pytest.raises(ValueError, match="effort"):
        _model(_FakeAnthropic([]), effort="extreme")


def test_provider_is_chosen_explicitly_or_from_the_available_key() -> None:
    assert configured_provider({}) is None
    assert configured_provider({"ANTHROPIC_API_KEY": "a"}) == "anthropic"
    assert configured_provider({"OPENAI_API_KEY": "o", "ANTHROPIC_API_KEY": "a"}) == "openai"
    assert (
        configured_provider(
            {"SMART_RETAIL_LLM_PROVIDER": "Claude", "OPENAI_API_KEY": "o"}
        )
        == "anthropic"
    )
    with pytest.raises(ProviderConfigurationError):
        configured_provider({"SMART_RETAIL_LLM_PROVIDER": "gemini"})
    with pytest.raises(ProviderConfigurationError):
        agent_model_from_environment({"SMART_RETAIL_LLM_PROVIDER": "openai"})


def test_agent_model_from_environment_builds_the_configured_model() -> None:
    assert agent_model_from_environment({}) is None

    claude = agent_model_from_environment(
        {"ANTHROPIC_API_KEY": "a", "ANTHROPIC_MODEL": "claude-sonnet-5-6"}
    )
    assert isinstance(claude, ClaudeAgentModel)
    assert claude.name == "anthropic_messages_agent:claude-sonnet-5-6"

    openai = agent_model_from_environment({"OPENAI_API_KEY": "o"}, model="gpt-test")
    assert isinstance(openai, OpenAIAgentModel)
    assert openai.name == "openai_responses_agent:gpt-test"


def test_cost_rates_accept_generic_and_legacy_names() -> None:
    assert cost_rates_from_environment({}) is None
    generic = cost_rates_from_environment(
        {
            "SMART_RETAIL_INPUT_COST_PER_MILLION_USD": "4",
            "SMART_RETAIL_OUTPUT_COST_PER_MILLION_USD": "20",
        }
    )
    legacy = cost_rates_from_environment(
        {
            "OPENAI_INPUT_COST_PER_MILLION_USD": "4",
            "OPENAI_OUTPUT_COST_PER_MILLION_USD": "20",
        }
    )
    assert generic == legacy
    with pytest.raises(ValueError):
        cost_rates_from_environment({"SMART_RETAIL_INPUT_COST_PER_MILLION_USD": "4"})


def test_strict_schema_drops_keywords_but_keeps_fields_with_keyword_names() -> None:
    class Note(BaseModel):
        title: str = Field(min_length=1, pattern="^[a-z]+$")
        pattern: str | None = None

    schema = strict_tool_schema(Note)
    properties = cast(dict[str, dict[str, object]], schema["properties"])

    assert set(properties) == {"title", "pattern"}
    assert properties["title"] == {"type": "string"}
    assert schema["required"] == ["title", "pattern"]
