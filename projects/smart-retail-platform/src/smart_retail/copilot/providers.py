"""Pick the model provider for the tool-calling Copilot from environment variables.

``SMART_RETAIL_LLM_PROVIDER`` chooses explicitly (``openai`` or ``anthropic``). When it is
unset, the provider is inferred from which API key is present, OpenAI first, so existing
deployments keep their behaviour. With neither, the Copilot runs in knowledge-only mode.
"""

from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Literal

from openai import OpenAI

from smart_retail.copilot.agent import AgentModel, ModelCostRates, OpenAIAgentModel

Provider = Literal["openai", "anthropic"]
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"
_ALIASES: dict[str, Provider] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
}
MISSING_PROVIDER_MESSAGE = (
    "OPENAI_API_KEY or ANTHROPIC_API_KEY is required for the live tool-calling agent"
)


class ProviderConfigurationError(ValueError):
    """The provider environment variables contradict each other or are incomplete."""


def configured_provider(env: Mapping[str, str]) -> Provider | None:
    explicit = env.get("SMART_RETAIL_LLM_PROVIDER", "").strip().casefold()
    if explicit:
        try:
            return _ALIASES[explicit]
        except KeyError:
            raise ProviderConfigurationError(
                "SMART_RETAIL_LLM_PROVIDER must be 'openai' or 'anthropic'"
            ) from None
    if env.get("OPENAI_API_KEY"):
        return "openai"
    if env.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def agent_model_from_environment(
    env: Mapping[str, str],
    *,
    model: str | None = None,
) -> AgentModel | None:
    """Build the configured agent model, or ``None`` when no provider is configured."""

    provider = configured_provider(env)
    if provider is None:
        return None
    mission = env.get("SMART_RETAIL_COPILOT_MISSION")
    if provider == "openai":
        if not env.get("OPENAI_API_KEY"):
            raise ProviderConfigurationError(
                "SMART_RETAIL_LLM_PROVIDER=openai needs OPENAI_API_KEY"
            )
        return OpenAIAgentModel(
            model=model or env.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
            client=OpenAI(api_key=env["OPENAI_API_KEY"]),
            mission=mission,
        )

    # Imported here so OpenAI-only deployments never load the Anthropic SDK.
    from anthropic import Anthropic

    from smart_retail.copilot.anthropic_agent import DEFAULT_ANTHROPIC_MODEL, ClaudeAgentModel

    # Without ANTHROPIC_API_KEY the SDK looks for other credentials itself
    # (ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile), so there is no key check here.
    api_key = env.get("ANTHROPIC_API_KEY")
    return ClaudeAgentModel(
        model=model or env.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL,
        client=Anthropic(api_key=api_key) if api_key else Anthropic(),
        effort=env.get("ANTHROPIC_EFFORT") or "medium",
        mission=mission,
    )


def cost_rates_from_environment(env: Mapping[str, str]) -> ModelCostRates | None:
    """Per-million-token prices used for run cost estimates.

    ``SMART_RETAIL_*_COST_PER_MILLION_USD`` applies to any provider; the older
    ``OPENAI_*_COST_PER_MILLION_USD`` names still work.
    """

    input_rate = env.get("SMART_RETAIL_INPUT_COST_PER_MILLION_USD") or env.get(
        "OPENAI_INPUT_COST_PER_MILLION_USD"
    )
    output_rate = env.get("SMART_RETAIL_OUTPUT_COST_PER_MILLION_USD") or env.get(
        "OPENAI_OUTPUT_COST_PER_MILLION_USD"
    )
    if input_rate is None and output_rate is None:
        return None
    if input_rate is None or output_rate is None:
        raise ValueError("both input and output cost-rate environment variables must be set")
    try:
        return ModelCostRates(Decimal(input_rate), Decimal(output_rate))
    except InvalidOperation as error:
        raise ValueError("cost-rate environment variables must be decimals") from error
