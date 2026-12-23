"""Persistence boundary for retail operations and analytics results."""

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Protocol

from smart_retail.analytics.anomalies import InventoryAnomalyResult
from smart_retail.analytics.forecasting import DemandForecast
from smart_retail.analytics.results import AnalyticsRun
from smart_retail.domain import (
    ActorRole,
    ApprovalRequest,
    ApprovalStatus,
    AuditActor,
    Conversation,
    Device,
    DeviceEvent,
    DeviceEventRecord,
    InventoryAdjustment,
    InventorySnapshot,
    OperationAuditEvent,
    PriceChange,
    PriceRecord,
    Sku,
    Store,
    WorkOrder,
    WorkOrderRequest,
)
from smart_retail.knowledge.models import KnowledgeChunk, KnowledgeSearchResult, KnowledgeSource


class RepositoryError(RuntimeError):
    """Base class for persistence errors safe to translate at the API boundary."""


class ResourceAlreadyExistsError(RepositoryError):
    """Raised when a store or SKU identifier already exists."""


class ResourceNotFoundError(RepositoryError):
    """Raised when a referenced store or SKU does not exist."""


class IdempotencyConflictError(RepositoryError):
    """Raised when a request ID is reused with a different payload."""


class StorageUnavailableError(RepositoryError):
    """Raised when the storage could not be reached or dropped the connection.

    The change may or may not have been applied, so only an idempotent call is safe to repeat.
    """


class RetailRepository(Protocol):
    """Operations required by the current API use cases."""

    def create_store(self, store: Store, *, actor: AuditActor | None = None) -> Store: ...

    def create_sku(self, sku: Sku, *, actor: AuditActor | None = None) -> Sku: ...

    def create_device(self, device: Device, *, actor: AuditActor | None = None) -> Device: ...

    def get_device(self, device_id: str) -> Device | None: ...

    def find_stores(self, query: str | None, *, limit: int) -> list[Store]:
        """Return stores whose ID or name contains ``query`` (case-insensitive)."""
        ...

    def find_skus(self, query: str | None, *, limit: int) -> list[Sku]:
        """Return SKUs whose ID or name contains ``query`` (case-insensitive)."""
        ...

    def list_store_devices(self, store_id: str, *, limit: int) -> list[Device]: ...

    def record_device_event(
        self, event: DeviceEvent, *, actor: AuditActor | None = None
    ) -> DeviceEventRecord: ...

    def list_device_events(self, device_id: str, limit: int) -> list[DeviceEventRecord]: ...

    def get_inventory(self, store_id: str, sku: str) -> InventorySnapshot | None: ...

    def adjust_inventory(
        self, adjustment: InventoryAdjustment, *, actor: AuditActor | None = None
    ) -> InventorySnapshot: ...

    def set_price(self, change: PriceChange) -> PriceRecord: ...

    def get_price(self, store_id: str, sku: str) -> PriceRecord | None: ...

    def create_work_order(self, request: WorkOrderRequest) -> WorkOrder: ...

    def get_work_order(self, ticket_id: str) -> WorkOrder | None: ...

    def list_operation_audit_events(
        self,
        *,
        actor_id: str | None,
        resource_type: str | None,
        resource_id: str | None,
        limit: int,
    ) -> list[OperationAuditEvent]: ...

    def create_approval(self, approval: ApprovalRequest) -> ApprovalRequest: ...

    def get_approval(self, approval_id: str) -> ApprovalRequest | None:
        """Return an approval; raises ``StorageUnavailableError`` when it cannot be read."""
        ...

    def list_approvals(
        self,
        *,
        status: ApprovalStatus | None,
        tool_names: Sequence[str] | None,
        limit: int,
    ) -> list[ApprovalRequest]:
        """Return approvals newest first, optionally filtered by status and tool."""
        ...

    def decide_approval(
        self,
        approval_id: str,
        *,
        approved: bool,
        actor_id: str,
        actor_role: ActorRole,
    ) -> ApprovalRequest: ...

    def claim_approval_execution(self, approval_id: str) -> ApprovalRequest: ...

    def complete_approval_execution(
        self,
        approval_id: str,
        *,
        result: dict[str, object] | None,
        error: str | None,
    ) -> ApprovalRequest: ...

    def create_conversation(
        self,
        conversation: Conversation,
        *,
        active_since: datetime,
        maximum_per_owner: int,
    ) -> None:
        """Store a new conversation, dropping expired ones and the owner's oldest extras."""
        ...

    def open_conversation(
        self,
        conversation_id: str,
        owner: str,
        *,
        active_since: datetime,
        now: datetime,
    ) -> Conversation | None:
        """Mark a conversation as active and return it, dropping expired ones.

        ``None`` means unknown, expired or owned by someone else, without saying which.
        """
        ...

    def update_conversation(
        self,
        conversation: Conversation,
        change: Callable[[Conversation], Conversation],
    ) -> Conversation:
        """Apply ``change`` to the newest stored state atomically and return the result.

        ``conversation`` is the caller's older copy. It is only used to restore a conversation
        that was removed while the caller was working on it. Raises ``StorageUnavailableError``
        when the change could not be saved.
        """
        ...

    def save_analytics_run(
        self,
        run: AnalyticsRun,
        anomalies: Sequence[InventoryAnomalyResult],
        forecasts: Sequence[DemandForecast],
    ) -> AnalyticsRun: ...

    def get_analytics_run(self, run_id: str) -> AnalyticsRun | None: ...

    def latest_analytics_run(self) -> AnalyticsRun | None:
        """The most recently created analytics run, or ``None`` when there is none."""
        ...

    def list_inventory_anomalies(
        self,
        run_id: str,
        *,
        store_id: str | None,
        sku: str | None,
        limit: int,
    ) -> list[InventoryAnomalyResult]: ...

    def list_demand_forecasts(
        self,
        run_id: str,
        *,
        store_id: str | None,
        sku: str | None,
        limit: int,
    ) -> list[DemandForecast]: ...

    def ingest_knowledge_source(
        self,
        source: KnowledgeSource,
        chunks: Sequence[KnowledgeChunk],
    ) -> KnowledgeSource: ...

    def search_knowledge(
        self,
        query_embedding: Sequence[float],
        *,
        source_ids: Sequence[str] | None,
        limit: int,
    ) -> list[KnowledgeSearchResult]: ...
