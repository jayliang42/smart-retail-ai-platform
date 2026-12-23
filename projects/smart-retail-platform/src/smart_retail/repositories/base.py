"""Persistence boundary for retail operations and analytics results."""

from collections.abc import Sequence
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
    Device,
    DeviceEvent,
    DeviceEventRecord,
    InventoryAdjustment,
    InventorySnapshot,
    OperationAuditEvent,
    PriceChange,
    PriceHistory,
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

    def list_recent_price_histories(
        self,
        *,
        changed_since: datetime,
        store_id: str | None,
        after_sku: str | None,
        sku_limit: int,
        points_per_price: int,
    ) -> list[PriceHistory]:
        """Histories for one page of SKUs whose price was set at or after ``changed_since``.

        ``store_id`` limits which store's changes select a SKU, but every store that sells a
        selected SKU is returned, so callers can compare stores. Pages and results are ordered
        by SKU, then store, in code-point order; pass the last SKU as ``after_sku`` to continue.
        """
        ...

    def count_store_currencies(self, store_id: str | None) -> dict[str, dict[str, int]]:
        """How many current prices each store has in each currency."""
        ...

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

    def get_approval(self, approval_id: str) -> ApprovalRequest | None: ...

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
