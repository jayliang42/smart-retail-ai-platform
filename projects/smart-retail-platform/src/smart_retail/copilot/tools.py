"""Typed business tools and a policy-aware execution gateway.

Tool design follows a few rules that make the agent usable from plain language:

* Discovery tools (``find_stores``, ``find_skus``, ``list_store_devices``) let the model turn
  names such as "Chicago Loop" or "milk" into IDs instead of asking the user for exact IDs.
* Write tools never ask the model for an idempotency key. The gateway derives one from the
  conversation scope and the model's call ID, so a retried call cannot create a second write.
* Model-facing schemas satisfy OpenAI strict function calling: every property is required and
  optional values are expressed as ``null``. Length limits stay enforced server-side by Pydantic.
* Errors explain what to do next, so the model can recover without the user's help.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import to_jsonable_python

from smart_retail.copilot.triage import triage_stores
from smart_retail.domain import (
    ActorRole,
    ApprovalRequest,
    ApprovalStatus,
    Device,
    DomainValidationError,
    InventoryAdjustment,
    PriceChange,
    WorkOrderPriority,
    WorkOrderRequest,
)
from smart_retail.knowledge.embedding import EmbeddingProvider
from smart_retail.knowledge.models import KnowledgeSearchResult
from smart_retail.repositories.base import (
    IdempotencyConflictError,
    ResourceNotFoundError,
    RetailRepository,
)

DISCOVERY_LIMIT = 10
DEVICE_LIMIT = 50
KNOWLEDGE_LIMIT = 4


class ToolRisk(StrEnum):
    READ = "read"
    LOW_WRITE = "low_write"
    HIGH_WRITE = "high_write"


class ToolStatus(StrEnum):
    SUCCESS = "success"
    ERROR = "error"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, object]
    risk: ToolRisk

    def as_openai_tool(self) -> dict[str, object]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "strict": True,
        }


@dataclass(frozen=True, slots=True)
class ToolInvocation:
    call_id: str
    name: str
    arguments: dict[str, object]
    requester: str = "copilot-user"
    scope: str = ""
    """Conversation or run identifier used to derive server-side idempotency keys."""


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    call_id: str
    name: str
    status: ToolStatus
    output: dict[str, object] | None = None
    error: str | None = None
    approval_id: str | None = None

    @property
    def citation(self) -> str:
        return f"tool:{self.name}#{self.call_id}"


class _ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


_STORE_ID_HELP = "Exact store ID, e.g. 'store-1'. Use find_stores to look one up by name."
_SKU_HELP = "Exact SKU ID, e.g. 'sku-1'. Use find_skus to look one up by name."
_REQUEST_ID_HELP = "Idempotency key. The server generates one when it is omitted."


class GetInventoryArguments(_ToolArguments):
    store_id: str = Field(min_length=1, max_length=64, description=_STORE_ID_HELP)
    sku: str = Field(min_length=1, max_length=64, description=_SKU_HELP)


class GetDeviceArguments(_ToolArguments):
    device_id: str = Field(min_length=1, max_length=128, description="Exact device ID.")


class GetPriceArguments(GetInventoryArguments):
    pass


class GetWorkOrderArguments(_ToolArguments):
    ticket_id: str = Field(min_length=1, max_length=128, description="Work-order ticket ID.")


class FindStoresArguments(_ToolArguments):
    query: str | None = Field(
        default=None,
        max_length=200,
        description="Part of a store name or ID, e.g. 'loop'. Null lists all stores.",
    )


class FindSkusArguments(_ToolArguments):
    query: str | None = Field(
        default=None,
        max_length=200,
        description="Part of a product name or SKU, e.g. 'milk'. Null lists all products.",
    )


class ListStoreDevicesArguments(_ToolArguments):
    store_id: str = Field(min_length=1, max_length=64, description=_STORE_ID_HELP)


class GetRecentDeviceEventsArguments(_ToolArguments):
    device_id: str = Field(min_length=1, max_length=128, description="Exact device ID.")
    limit: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="How many of the newest events to return, 1 to 20. Null returns 5.",
    )


class ReviewStoreHealthArguments(_ToolArguments):
    store_id: str | None = Field(
        default=None,
        max_length=64,
        description="Exact store ID to check. Null checks every store.",
    )


class SearchKnowledgeArguments(_ToolArguments):
    query: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Search phrase in English, because the procedures are written in English. "
            "Translate the user's words first if needed."
        ),
    )


class CreateWorkOrderArguments(_ToolArguments):
    request_id: str | None = Field(
        default=None, min_length=1, max_length=128, description=_REQUEST_ID_HELP
    )
    store_id: str = Field(min_length=1, max_length=64, description=_STORE_ID_HELP)
    category: str = Field(
        min_length=1,
        max_length=100,
        description="Short category such as 'refrigeration' or 'pos'.",
    )
    priority: WorkOrderPriority
    summary: str = Field(min_length=1, max_length=500, description="What is wrong, in a sentence.")


class AdjustInventoryArguments(_ToolArguments):
    request_id: str | None = Field(
        default=None, min_length=1, max_length=128, description=_REQUEST_ID_HELP
    )
    store_id: str = Field(min_length=1, max_length=64, description=_STORE_ID_HELP)
    sku: str = Field(min_length=1, max_length=64, description=_SKU_HELP)
    quantity_delta: int = Field(description="Signed change, e.g. -2 removes two units.")
    reason: str = Field(min_length=1, max_length=500, description="Why the count changes.")


class SetPriceArguments(_ToolArguments):
    request_id: str | None = Field(
        default=None, min_length=1, max_length=128, description=_REQUEST_ID_HELP
    )
    store_id: str = Field(min_length=1, max_length=64, description=_STORE_ID_HELP)
    sku: str = Field(min_length=1, max_length=64, description=_SKU_HELP)
    new_price: Decimal = Field(gt=0, description="New shelf price as a decimal, e.g. 3.49.")
    reason: str = Field(min_length=1, max_length=500, description="Why the price changes.")
    currency: str | None = Field(
        default=None,
        min_length=3,
        max_length=3,
        description="ISO currency code. Null means USD.",
    )


_TOOL_MODELS: dict[str, type[_ToolArguments]] = {
    "find_stores": FindStoresArguments,
    "find_skus": FindSkusArguments,
    "get_inventory": GetInventoryArguments,
    "get_price": GetPriceArguments,
    "list_store_devices": ListStoreDevicesArguments,
    "get_device": GetDeviceArguments,
    "get_recent_device_events": GetRecentDeviceEventsArguments,
    "review_store_health": ReviewStoreHealthArguments,
    "get_work_order": GetWorkOrderArguments,
    "search_knowledge": SearchKnowledgeArguments,
    "create_work_order": CreateWorkOrderArguments,
    "adjust_inventory": AdjustInventoryArguments,
    "set_price": SetPriceArguments,
}

_TOOL_METADATA = {
    "find_stores": (
        "Find stores by part of their name or ID. Use it first whenever the user names a "
        "store instead of giving an exact store ID.",
        ToolRisk.READ,
    ),
    "find_skus": (
        "Find products (SKUs) by part of their name or ID. Use it first whenever the user "
        "names a product instead of giving an exact SKU.",
        ToolRisk.READ,
    ),
    "get_inventory": ("Read the on-hand quantity for one store and SKU.", ToolRisk.READ),
    "get_price": ("Read the current shelf price for one store and SKU.", ToolRisk.READ),
    "list_store_devices": (
        "List the registered devices in a store (sensors, refrigeration units, POS, cameras) "
        "with type, display name and status.",
        ToolRisk.READ,
    ),
    "get_device": ("Read one registered device and its current status.", ToolRisk.READ),
    "get_recent_device_events": (
        "Read the newest events from one device, newest first, including payloads such as "
        "temperature readings.",
        ToolRisk.READ,
    ),
    "review_store_health": (
        "Run the store patrol: check device readings against the refrigeration manual, the "
        "latest inventory signals and recent price changes (abrupt, far from other stores or "
        "in an unexpected currency), and return prioritised findings (P0 most urgent), each with "
        "options and a recommended choice. Use it for questions like 'what needs attention?'.",
        ToolRisk.READ,
    ),
    "get_work_order": ("Read a work order by ticket ID.", ToolRisk.READ),
    "search_knowledge": (
        "Search the store operating procedures, incident playbook and equipment manuals. "
        "Use it when the sources already provided do not cover the question.",
        ToolRisk.READ,
    ),
    "create_work_order": (
        "Open an operational work order, e.g. a refrigeration repair. Runs at once, "
        "without approval.",
        ToolRisk.LOW_WRITE,
    ),
    "adjust_inventory": (
        "Request an inventory correction. Stock does not change until a manager or admin "
        "approves it; the result is approval_required.",
        ToolRisk.HIGH_WRITE,
    ),
    "set_price": (
        "Request a shelf-price change. The price does not change until a pricing lead or "
        "admin approves it; the result is approval_required.",
        ToolRisk.HIGH_WRITE,
    ),
}

_SERVER_FILLED_FIELDS = frozenset({"request_id"})

_APPROVER_ROLES: dict[str, frozenset[ActorRole]] = {
    "adjust_inventory": frozenset({ActorRole.MANAGER, ActorRole.ADMIN}),
    "set_price": frozenset({ActorRole.PRICING_LEAD, ActorRole.ADMIN}),
}


class ToolPermissionError(PermissionError):
    """Raised when an actor cannot approve a high-risk tool."""


def role_can_approve(tool_name: str, role: ActorRole) -> bool:
    """Return the server-side approval policy decision for a tool and role."""

    return role in _APPROVER_ROLES.get(tool_name, frozenset())


def approver_roles(tool_name: str) -> tuple[ActorRole, ...]:
    """Roles that may approve ``tool_name``, in a stable order."""

    roles = _APPROVER_ROLES.get(tool_name, frozenset())
    return tuple(sorted(roles, key=lambda role: role.value))


def approvable_tools(role: ActorRole) -> tuple[str, ...]:
    """High-risk tools that ``role`` may approve."""

    return tuple(sorted(name for name, roles in _APPROVER_ROLES.items() if role in roles))


def describe_approval(approval: ApprovalRequest) -> str:
    """One readable sentence describing what an approval would do."""

    arguments = approval.arguments
    if approval.tool_name == "set_price":
        currency = arguments.get("currency") or "USD"
        return (
            f"Set the price of {arguments.get('sku')} at {arguments.get('store_id')} to "
            f"{arguments.get('new_price')} {currency} ({approval.reason})"
        )
    if approval.tool_name == "adjust_inventory":
        delta = arguments.get("quantity_delta", 0)
        sign = "+" if isinstance(delta, int) and delta > 0 else ""
        return (
            f"Change inventory of {arguments.get('sku')} at {arguments.get('store_id')} by "
            f"{sign}{delta} units ({approval.reason})"
        )
    return f"{approval.tool_name} ({approval.reason})"


def strict_tool_schema(
    model: type[BaseModel],
    *,
    hidden_fields: frozenset[str] = frozenset(),
) -> dict[str, object]:
    """Build a strict-mode tool schema (OpenAI and Anthropic) from a Pydantic model.

    Strict mode requires every property to be listed in ``required`` and
    ``additionalProperties: false`` on every object; optional values must accept ``null``.
    Only keywords that both providers support are kept. Pydantic still validates the full
    contract (lengths, ranges, patterns) when the call arrives.
    """

    schema = cast(dict[str, object], model.model_json_schema())
    properties = cast(dict[str, object], schema.get("properties", {}))
    for name in hidden_fields:
        properties.pop(name, None)
    required = [name for name in cast(list[str], schema.get("required", [])) if name in properties]
    schema["properties"] = properties
    schema["required"] = required
    return cast(dict[str, object], _strictify(schema))


_DROPPED_KEYWORDS = frozenset(
    {
        "default",
        "title",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
    }
)
_NAME_MAPS = frozenset({"properties", "$defs"})
"""Keys whose values map user-chosen names to schemas; the names are never keywords."""


def _strictify(node: object) -> object:
    if isinstance(node, list):
        return [_strictify(item) for item in cast(list[object], node)]
    if not isinstance(node, dict):
        return node
    source = cast(dict[str, object], node)
    result: dict[str, object] = {}
    for key, value in source.items():
        if key in _DROPPED_KEYWORDS:
            continue
        if key in _NAME_MAPS and isinstance(value, dict):
            named = cast(dict[str, object], value)
            result[key] = {name: _strictify(schema) for name, schema in named.items()}
        else:
            result[key] = _strictify(value)
    if source.get("type") == "object" and "properties" in source:
        properties = cast(dict[str, object], result["properties"])
        originally_required = set(cast(list[str], source.get("required", [])))
        for name, prop in list(properties.items()):
            if name not in originally_required:
                properties[name] = _nullable(cast(dict[str, object], prop))
        result["required"] = list(properties)
        result["additionalProperties"] = False
    return result


def _nullable(prop: dict[str, object]) -> dict[str, object]:
    variants = prop.get("anyOf")
    if isinstance(variants, list):
        typed = cast(list[dict[str, object]], variants)
        if not any(variant.get("type") == "null" for variant in typed):
            prop["anyOf"] = [*typed, {"type": "null"}]
        return prop
    if "$ref" in prop:
        reference = {"$ref": prop.pop("$ref")}
        return {**prop, "anyOf": [reference, {"type": "null"}]}
    kind = prop.get("type")
    if isinstance(kind, str):
        prop["type"] = [kind, "null"]
    elif isinstance(kind, list) and "null" not in kind:
        prop["type"] = [*cast(list[str], kind), "null"]
    return prop


class ToolGateway:
    def __init__(
        self,
        repository: RetailRepository,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self.retrieved_knowledge: list[KnowledgeSearchResult] = []
        """Knowledge chunks returned by ``search_knowledge`` during this gateway's lifetime."""

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name=name,
                description=_TOOL_METADATA[name][0],
                parameters=strict_tool_schema(model, hidden_fields=_SERVER_FILLED_FIELDS),
                risk=_TOOL_METADATA[name][1],
            )
            for name, model in _TOOL_MODELS.items()
            if name != "search_knowledge" or self._embedder is not None
        ]

    def execute(
        self,
        invocation: ToolInvocation,
    ) -> ToolExecutionResult:
        arguments_model = _TOOL_MODELS.get(invocation.name)
        if arguments_model is None:
            available = ", ".join(definition.name for definition in self.definitions)
            return self._error(
                invocation,
                f"unknown tool: {invocation.name}. Available tools: {available}",
            )
        raw_arguments = _without_nulls(invocation.arguments)
        if "request_id" in arguments_model.model_fields and not raw_arguments.get("request_id"):
            raw_arguments["request_id"] = _derived_request_id(invocation)
        try:
            arguments = arguments_model.model_validate(raw_arguments)
        except ValidationError as error:
            return self._error(invocation, f"invalid tool arguments: {error}")

        risk = _TOOL_METADATA[invocation.name][1]
        if risk is ToolRisk.HIGH_WRITE:
            stored_arguments = arguments.model_dump(mode="json", exclude_none=True)
            reason_value = stored_arguments.get("reason")
            approval = self._repository.create_approval(
                ApprovalRequest(
                    approval_id=_approval_id(invocation.name, stored_arguments),
                    tool_name=invocation.name,
                    call_id=invocation.call_id,
                    arguments=stored_arguments,
                    requester=invocation.requester,
                    reason=str(reason_value or f"Copilot requested {invocation.name}"),
                )
            )
            return ToolExecutionResult(
                call_id=invocation.call_id,
                name=invocation.name,
                status=ToolStatus.APPROVAL_REQUIRED,
                output={
                    "arguments": stored_arguments,
                    "summary": describe_approval(approval),
                    "approver_roles": [role.value for role in approver_roles(invocation.name)],
                    "note": "Nothing has changed yet. A person must approve this request.",
                },
                approval_id=approval.approval_id,
            )
        try:
            output = self._dispatch(invocation.name, arguments)
        except ResourceNotFoundError as error:
            return self._error(invocation, f"{error}. {_NOT_FOUND_HINT}")
        except (IdempotencyConflictError, DomainValidationError) as error:
            return self._error(invocation, str(error))
        return ToolExecutionResult(
            call_id=invocation.call_id,
            name=invocation.name,
            status=ToolStatus.SUCCESS,
            output=output,
        )

    def decide_and_execute(
        self,
        approval_id: str,
        *,
        approved: bool,
        actor_id: str,
        actor_role: ActorRole,
    ) -> ApprovalRequest:
        approval = self._repository.get_approval(approval_id)
        if approval is None:
            raise ResourceNotFoundError(f"approval not found: {approval_id}")
        if not role_can_approve(approval.tool_name, actor_role):
            raise ToolPermissionError(
                f"role {actor_role.value} cannot approve tool {approval.tool_name}"
            )
        decided = self._repository.decide_approval(
            approval_id,
            approved=approved,
            actor_id=actor_id,
            actor_role=actor_role,
        )
        if decided.status is ApprovalStatus.REJECTED:
            return decided

        claimed = self._repository.claim_approval_execution(approval_id)
        arguments_model = _TOOL_MODELS[claimed.tool_name]
        arguments = arguments_model.model_validate(dict(claimed.arguments))
        try:
            output = self._dispatch(claimed.tool_name, arguments)
        except (ResourceNotFoundError, IdempotencyConflictError, DomainValidationError) as error:
            return self._repository.complete_approval_execution(
                approval_id,
                result=None,
                error=str(error),
            )
        return self._repository.complete_approval_execution(
            approval_id,
            result=output,
            error=None,
        )

    def _dispatch(
        self,
        name: str,
        arguments: _ToolArguments,
    ) -> dict[str, object]:
        if name == "find_stores":
            parsed = cast(FindStoresArguments, arguments)
            stores = self._repository.find_stores(parsed.query, limit=DISCOVERY_LIMIT + 1)
            return _listing(
                "stores",
                [{"store_id": store.store_id, "name": store.name} for store in stores],
                limit=DISCOVERY_LIMIT,
                hint="Use a more specific query to see other stores.",
            )
        if name == "find_skus":
            parsed = cast(FindSkusArguments, arguments)
            skus = self._repository.find_skus(parsed.query, limit=DISCOVERY_LIMIT + 1)
            return _listing(
                "skus",
                [{"sku": sku.sku, "name": sku.name} for sku in skus],
                limit=DISCOVERY_LIMIT,
                hint="Use a more specific query to see other products.",
            )
        if name == "get_inventory":
            parsed = cast(GetInventoryArguments, arguments)
            snapshot = self._repository.get_inventory(parsed.store_id, parsed.sku)
            if snapshot is None:
                raise ResourceNotFoundError(
                    f"inventory not found for store={parsed.store_id}, sku={parsed.sku}"
                )
            return _json_output(asdict(snapshot))
        if name == "get_price":
            parsed = cast(GetPriceArguments, arguments)
            price = self._repository.get_price(parsed.store_id, parsed.sku)
            if price is None:
                raise ResourceNotFoundError(
                    f"price not found for store={parsed.store_id}, sku={parsed.sku}"
                )
            return _json_output(asdict(price))
        if name == "list_store_devices":
            parsed = cast(ListStoreDevicesArguments, arguments)
            devices = self._repository.list_store_devices(parsed.store_id, limit=DEVICE_LIMIT + 1)
            return _listing(
                "devices",
                [_device_output(device) for device in devices],
                limit=DEVICE_LIMIT,
                hint="Ask about one device at a time to see the rest.",
            )
        if name == "get_device":
            parsed = cast(GetDeviceArguments, arguments)
            device = self._repository.get_device(parsed.device_id)
            if device is None:
                raise ResourceNotFoundError(f"device not found: {parsed.device_id}")
            return _device_output(device)
        if name == "get_recent_device_events":
            parsed = cast(GetRecentDeviceEventsArguments, arguments)
            events = self._repository.list_device_events(parsed.device_id, parsed.limit or 5)
            return _json_output(
                {
                    "device_id": parsed.device_id,
                    "events": [
                        {
                            "event_id": event.event_id,
                            "event_type": event.event_type,
                            "observed_at": event.observed_at,
                            "received_at": event.received_at,
                            "payload": dict(event.payload),
                        }
                        for event in events
                    ],
                }
            )
        if name == "review_store_health":
            parsed = cast(ReviewStoreHealthArguments, arguments)
            findings = triage_stores(self._repository, store_id=parsed.store_id)
            return _json_output(
                {
                    "findings": [asdict(finding) for finding in findings[:DISCOVERY_LIMIT]],
                    "count": len(findings),
                    "note": (
                        "Present the recommended option and why. Do not act on an option "
                        "until the user chooses it."
                        if findings
                        else "No issues found in the checked devices, inventory signals and prices."
                    ),
                }
            )
        if name == "get_work_order":
            parsed = cast(GetWorkOrderArguments, arguments)
            work_order = self._repository.get_work_order(parsed.ticket_id)
            if work_order is None:
                raise ResourceNotFoundError(f"work order not found: {parsed.ticket_id}")
            return _json_output(asdict(work_order))
        if name == "search_knowledge":
            parsed = cast(SearchKnowledgeArguments, arguments)
            if self._embedder is None:
                raise DomainValidationError("knowledge search is not configured")
            embedding = self._embedder.embed_texts([parsed.query])[0]
            results = self._repository.search_knowledge(
                embedding,
                source_ids=None,
                limit=KNOWLEDGE_LIMIT,
            )
            self.retrieved_knowledge.extend(results)
            return {
                "results": [
                    {
                        "evidence_id": result.citation,
                        "title": result.title,
                        "section": result.section,
                        "content": result.content,
                        "score": round(result.score, 4),
                    }
                    for result in results
                ],
                "note": "Cite these evidence_id values directly when you rely on them.",
            }
        if name == "create_work_order":
            parsed = cast(CreateWorkOrderArguments, arguments)
            work_order = self._repository.create_work_order(
                WorkOrderRequest(
                    request_id=_required_request_id(parsed.request_id),
                    store_id=parsed.store_id,
                    category=parsed.category,
                    priority=parsed.priority,
                    summary=parsed.summary,
                )
            )
            return _json_output(asdict(work_order))
        if name == "adjust_inventory":
            parsed = cast(AdjustInventoryArguments, arguments)
            snapshot = self._repository.adjust_inventory(
                InventoryAdjustment(
                    request_id=_required_request_id(parsed.request_id),
                    store_id=parsed.store_id,
                    sku=parsed.sku,
                    quantity_delta=parsed.quantity_delta,
                    reason=parsed.reason,
                )
            )
            return _json_output(asdict(snapshot))
        if name == "set_price":
            parsed = cast(SetPriceArguments, arguments)
            price = self._repository.set_price(
                PriceChange(
                    request_id=_required_request_id(parsed.request_id),
                    store_id=parsed.store_id,
                    sku=parsed.sku,
                    new_price=parsed.new_price,
                    reason=parsed.reason,
                    currency=parsed.currency or "USD",
                )
            )
            return _json_output(asdict(price))
        raise RuntimeError(f"tool dispatcher is missing an implementation: {name}")

    @staticmethod
    def _error(invocation: ToolInvocation, message: str) -> ToolExecutionResult:
        return ToolExecutionResult(
            call_id=invocation.call_id,
            name=invocation.name,
            status=ToolStatus.ERROR,
            error=message,
        )


_NOT_FOUND_HINT = (
    "Do not guess IDs: look them up with find_stores, find_skus or list_store_devices, "
    "and ask the user when several match."
)


def _listing(
    key: str,
    items: Sequence[dict[str, object]],
    *,
    limit: int,
    hint: str,
) -> dict[str, object]:
    output: dict[str, object] = {key: list(items[:limit]), "count": min(len(items), limit)}
    if len(items) > limit:
        output["truncated"] = True
        output["hint"] = hint
    elif not items:
        output["hint"] = "No match. Try a shorter or different query, or ask the user."
    return _json_output(output)


def _device_output(device: Device) -> dict[str, object]:
    return _json_output({
        "device_id": device.device_id,
        "store_id": device.store_id,
        "device_type": device.device_type.value,
        "display_name": device.display_name,
        "status": device.status.value,
        "registered_at": device.registered_at,
    })


def _without_nulls(arguments: dict[str, object]) -> dict[str, object]:
    """Strict mode sends ``null`` for omitted optional values; treat them as absent."""

    return {key: value for key, value in arguments.items() if value is not None}


def _derived_request_id(invocation: ToolInvocation) -> str:
    identity = "\n".join(
        (invocation.scope, invocation.requester, invocation.name, invocation.call_id)
    )
    return f"copilot-{sha256(identity.encode('utf-8')).hexdigest()[:24]}"


def _required_request_id(request_id: str | None) -> str:
    if not request_id:
        raise DomainValidationError("request_id is required for write tools")
    return request_id


def _approval_id(tool_name: str, arguments: dict[str, object]) -> str:
    identity = f"{tool_name}\n{arguments}"
    return f"approval-{sha256(identity.encode('utf-8')).hexdigest()[:20]}"


def _json_output(value: object) -> dict[str, object]:
    return cast(dict[str, object], to_jsonable_python(value))
