"""Desktop-owned bridge to the existing continuous PAPER bot runtime.

This module is deliberately a thin owner/telemetry layer. It does not create a
second trading engine, connector, model, journal, or dashboard.

Observation-token requirement
-----------------------------
``BotMode.OBSERVE_ONLY`` uses ``MarketObservationAdapter``, which refuses to
authorize genuine broker market data without an explicit, non-empty
``ObservationAuthorizationToken``. Saved vault credentials and local files do
not grant observation authorization. The token supplied here is held only in
the runtime process memory for the lifetime of the session; it is never written
to journals, snapshots, logs, or the dashboard. The UI asks the operator for it
through a masked dialog on every Start.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from iqoption_research.bot.monitor import BotStatusSnapshot

from iqoption_research.auth.vault import WindowsCredentialVault
from iqoption_research.bot.controller import BotMode
from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig
from iqoption_research.connectors.iqoption.exceptions import (
    UnsupportedInstrumentError,
)
from iqoption_research.execution.instruments import (
    UnsupportedExecutionInstrumentError,
    resolve_execution_instrument,
)
from iqoption_research.execution.models import ProductType
from iqoption_research.inference.loader import SafeModelArtifactLoader
from iqoption_research.inference.provenance import classify_bundle_provenance
from iqoption_research.inference.validation import ModelIntegrityValidator
from iqoption_research.ml.tracking.artifacts import verify_manifest
from iqoption_research.observation.adapter import ObservationAuthorizationToken

logger = logging.getLogger(__name__)

CONTINUOUS_SESSION_THREAD = "continuous-paper-runtime"
SUPPORTED_SYMBOL = "EURUSD"
SUPPORTED_CANDLE_SECONDS = 60
DISPOSITION = "NO_DEMONSTRATED_EDGE"


# ---------------------------------------------------------------------------
# In-process broker-session lease
# ---------------------------------------------------------------------------

_BROKER_LEASE_LOCK = threading.Lock()
_ACTIVE_BROKER_SESSIONS: set[str] = set()


def has_active_broker_session() -> bool:
    """Whether an in-process continuous PAPER session owns the broker lease."""
    with _BROKER_LEASE_LOCK:
        return bool(_ACTIVE_BROKER_SESSIONS)


def _acquire_broker_lease(token: str) -> None:
    with _BROKER_LEASE_LOCK:
        if _ACTIVE_BROKER_SESSIONS:
            raise RuntimeError(
                "Only one supervised broker session is allowed at a time. "
                "Stop the active continuous PAPER session before starting another "
                "collector, scientific observation, or PAPER session."
            )
        _ACTIVE_BROKER_SESSIONS.add(token)


def _release_broker_lease(token: str) -> None:
    with _BROKER_LEASE_LOCK:
        _ACTIVE_BROKER_SESSIONS.discard(token)


# ---------------------------------------------------------------------------
# Safe UI option contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContinuousAccountOption:
    """Secret-free saved-account option for explicit operator selection."""

    account_id: str
    label: str


@dataclass(frozen=True, slots=True)
class CompatibleModelOption:
    """Verified runtime-compatible model bundle metadata for UI display."""

    path: Path
    key: str
    label: str
    model_name: str
    algorithm: str
    instrument: str
    timeframe: str
    horizon: str
    feature_schema: str
    feature_count: int
    threshold: str
    provenance: str
    evaluation_verdict: str
    lifecycle_stage: str
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "model_name": self.model_name,
            "algorithm": self.algorithm,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "horizon": self.horizon,
            "feature_schema": self.feature_schema,
            "feature_count": self.feature_count,
            "threshold": self.threshold,
            "provenance": self.provenance,
            "evaluation_verdict": self.evaluation_verdict,
            "lifecycle_stage": self.lifecycle_stage,
            "manifest_sha256": self.manifest_sha256,
        }


@dataclass(frozen=True, slots=True)
class ContinuousPaperPreflight:
    """Cached, secret-free discovery results used by the UI without blocking."""

    accounts: tuple[ContinuousAccountOption, ...]
    models: tuple[CompatibleModelOption, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ContinuousPaperConfig:
    """Validated configuration for one live genuine-data PAPER session."""

    account_id: str
    model_path: Path
    symbol: str = SUPPORTED_SYMBOL
    candle_size_seconds: int = SUPPORTED_CANDLE_SECONDS
    max_runtime_seconds: float | None = None
    desktop_shadow_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Secret-free configuration for telemetry and final reports."""
        return {
            "account_id": self.account_id,
            "model_path": str(self.model_path),
            "symbol": self.symbol,
            "candle_size_seconds": self.candle_size_seconds,
            "max_runtime_seconds": self.max_runtime_seconds,
            "desktop_shadow_enabled": self.desktop_shadow_enabled,
            "dev_mock": False,
            "mode": BotMode.OBSERVE_ONLY.value,
            "real_order_execution": "DISABLED",
        }


@dataclass(frozen=True, slots=True)
class ContinuousPaperTelemetry:
    """Immutable cached telemetry publication for non-blocking Tk polling."""

    data: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


# ---------------------------------------------------------------------------
# Discovery and validation (background work only)
# ---------------------------------------------------------------------------


def _first_string(data: Mapping[str, Any], keys: tuple[str, ...], default: str = "") -> str:
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def list_live_account_options() -> tuple[ContinuousAccountOption, ...]:
    """List explicit saved-vault account IDs with redacted labels, no broker I/O."""
    options: list[ContinuousAccountOption] = []
    try:
        store = WindowsCredentialVault().account_store()
        for account in store.list_accounts():
            options.append(
                ContinuousAccountOption(
                    account_id=account.account_id,
                    label=f"{account.label} ({account.account_id[:8]})",
                )
            )
    except Exception as exc:  # noqa: BLE001 - fail closed on vault/preflight failure
        logger.debug("Continuous PAPER vault account discovery failed: %s", exc)
    return tuple(options)


def _load_evaluation_verdicts(root: Path) -> dict[str, str]:
    """Read existing evaluation verdicts keyed by verified model manifest digest."""
    verdicts: dict[str, str] = {}
    report_path = root / "data" / "phase36" / "prospective_evaluation_report.json"
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return verdicts
    if not isinstance(payload, dict):
        return verdicts
    cohort = payload.get("cohort")
    cohort_data = cohort if isinstance(cohort, dict) else {}
    digest = str(cohort_data.get("model_manifest_sha256") or "").strip().lower()
    if not digest:
        return verdicts
    metrics = payload.get("probabilistic_metrics")
    metrics_data = metrics if isinstance(metrics, dict) else {}
    contract = payload.get("contract_distinction")
    contract_data = contract if isinstance(contract, dict) else {}
    parts = [
        _first_string(contract_data, ("disposition",), DISPOSITION),
        _first_string(contract_data, ("execution_authority",)),
        _first_string(metrics_data, ("status",)),
        _first_string(cohort_data, ("policy_version",)),
    ]
    verdicts[digest] = " · ".join(part for part in parts if part)
    return verdicts


def discover_compatible_models(repo_root: Path) -> tuple[CompatibleModelOption, ...]:
    """Dynamically discover verified bundles compatible with the streaming runtime."""
    root = Path(repo_root).resolve()
    trusted_root = (root / "data").resolve()
    if not trusted_root.is_dir():
        return ()

    loader = SafeModelArtifactLoader()
    validator = ModelIntegrityValidator()
    evaluation_verdicts = _load_evaluation_verdicts(root)
    options: list[CompatibleModelOption] = []

    for manifest_path in sorted(trusted_root.rglob("artifact_manifest.json")):
        bundle_dir = manifest_path.parent.resolve()
        try:
            bundle_dir.relative_to(trusted_root)
        except ValueError:
            continue
        try:
            manifest = verify_manifest(bundle_dir)
            bundle, report = loader.load(bundle_dir)
            provenance = classify_bundle_provenance(bundle)
            compatible, compat_error = validator.check_stream_compatibility(
                bundle, has_quotes=False, has_volume=True
            )
            if not report.is_valid or not compatible or not provenance.permits_actionable_signals:
                logger.debug(
                    "Excluding model bundle %s (valid=%s, compatible=%s, provenance=%s, %s)",
                    bundle_dir,
                    report.is_valid,
                    compatible,
                    provenance.value,
                    compat_error or "-",
                )
                continue

            meta_path = bundle_dir / "bundle_metadata.json"
            raw_meta: dict[str, Any] = {}
            if meta_path.is_file():
                loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    raw_meta = loaded_meta
            nested = raw_meta.get("metadata")
            nested_meta = nested if isinstance(nested, dict) else {}
            model_meta_raw = raw_meta.get("model")
            model_meta = model_meta_raw if isinstance(model_meta_raw, dict) else {}

            feature_names = tuple(str(x) for x in bundle.feature_names)
            feature_schema = ", ".join(feature_names)

            model_name = _first_string(
                model_meta,
                ("name",),
                getattr(bundle.model, "name", bundle.model.__class__.__name__),
            )
            algorithm = _first_string(
                nested_meta,
                ("model_family",),
                _first_string(
                    model_meta,
                    ("class_name", "model_type"),
                    bundle.model.__class__.__name__,
                ),
            )
            source_dataset = _first_string(nested_meta, ("source_dataset",), "")
            source_lower = source_dataset.lower()
            if "otc" in source_lower:
                instrument = "EURUSD_OTC (declared; unsupported for this runtime)"
            elif "eurusd" in source_lower:
                instrument = "EURUSD (declared)"
            else:
                instrument = "not declared (session uses EURUSD)"

            timeframe_num = _finite_number(nested_meta.get("candle_size_seconds"))
            if timeframe_num is None:
                timeframe_num = _finite_number(raw_meta.get("candle_size_seconds"))
            if timeframe_num is None and "_60s" in source_lower:
                timeframe_num = 60.0
            timeframe = (
                f"{int(timeframe_num)}s"
                if timeframe_num is not None
                else "not declared (session uses 60s M1)"
            )

            horizon_num = _finite_number(nested_meta.get("horizon_bars"))
            if horizon_num is None:
                horizon_num = _finite_number(raw_meta.get("horizon_bars"))
            horizon = f"{int(horizon_num)} bar(s)" if horizon_num is not None else "runtime 1 bar"

            threshold_value = _first_string(
                nested_meta,
                ("frozen_confidence_threshold", "decision_threshold", "threshold"),
            )
            if not threshold_value:
                threshold_value = _first_string(
                    raw_meta, ("frozen_confidence_threshold", "decision_threshold", "threshold")
                )
            threshold_attr = _finite_number(getattr(bundle.model, "threshold", None))
            if threshold_value:
                threshold = threshold_value
            elif threshold_attr is not None:
                threshold = f"{threshold_attr:.6f} (bundle attribute)"
            else:
                threshold = "runtime CALL > 0.55 / PUT < 0.45 (no frozen threshold in bundle)"

            lifecycle_stage = _first_string(
                nested_meta,
                ("lifecycle_stage", "stage"),
                _first_string(raw_meta, ("lifecycle_stage", "stage"), "unspecified"),
            )
            extracted_verdict = _first_string(
                nested_meta,
                ("verdict", "evaluation_verdict", "disposition", "research_disposition"),
                _first_string(
                    raw_meta,
                    ("verdict", "evaluation_verdict", "disposition", "research_disposition"),
                ),
            )
            verdict_parts = [DISPOSITION]
            evaluation_verdict = evaluation_verdicts.get(manifest.digest().lower(), "")
            if extracted_verdict:
                verdict_parts.append(extracted_verdict)
            if evaluation_verdict:
                verdict_parts.append(evaluation_verdict)
            verdict = " · ".join(dict.fromkeys(verdict_parts))

            label = (
                f"{model_name} · {bundle_dir.name} · {provenance.value} · "
                f"{len(feature_names)} features"
            )
            options.append(
                CompatibleModelOption(
                    path=bundle_dir,
                    key=bundle_dir.as_posix(),
                    label=label,
                    model_name=model_name,
                    algorithm=algorithm,
                    instrument=instrument,
                    timeframe=timeframe,
                    horizon=horizon,
                    feature_schema=feature_schema or "empty",
                    feature_count=len(feature_names),
                    threshold=threshold,
                    provenance=provenance.value,
                    evaluation_verdict=verdict,
                    lifecycle_stage=lifecycle_stage,
                    manifest_sha256=manifest.digest(),
                )
            )
        except Exception as exc:  # noqa: BLE001 - one bad artifact must not block discovery
            logger.debug("Skipping incompatible model artifact %s: %s", bundle_dir, exc)

    return tuple(sorted(options, key=lambda item: item.label))


def build_preflight(repo_root: Path) -> ContinuousPaperPreflight:
    """Build cached account/model discovery data off the UI thread."""
    accounts = list_live_account_options()
    models = discover_compatible_models(repo_root)
    warnings: list[str] = []
    if not accounts:
        warnings.append("No explicit saved Vault account is available.")
    if not models:
        warnings.append("No verified runtime-compatible model bundle was discovered.")
    return ContinuousPaperPreflight(accounts=accounts, models=models, warnings=tuple(warnings))


def validate_session_config(
    config: ContinuousPaperConfig,
    *,
    preflight: ContinuousPaperPreflight,
) -> None:
    """Validate all session inputs without network, inference, or vault re-reads."""
    try:
        uuid.UUID(hex=config.account_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError("Select a saved Vault account with a valid opaque account ID.") from exc
    if not any(option.account_id == config.account_id for option in preflight.accounts):
        raise ValueError("Selected saved Vault account is unavailable; refresh account list.")

    if not any(option.path == config.model_path for option in preflight.models):
        raise ValueError(
            "Selected model is not a verified runtime-compatible bundle; refresh model list."
        )

    try:
        instrument = resolve_execution_instrument(config.symbol, product_type=ProductType.BINARY)
    except (UnsupportedExecutionInstrumentError, UnsupportedInstrumentError) as exc:
        raise ValueError(f"Unsupported execution instrument: {exc}") from exc

    if instrument.is_otc or instrument.market_kind == "OTC":
        raise ValueError(
            "EURUSD_OTC (active 76) is a distinct OTC synthetic market; OTC "
            "substitution is forbidden for this continuous PAPER runtime."
        )
    if instrument.is_blitz or instrument.market_kind == "BLITZ_OP":
        raise ValueError(
            "EURUSD_OP / BLITZ is a distinct 30-second contract and is not "
            "interchangeable with EURUSD M1."
        )
    if config.symbol != SUPPORTED_SYMBOL or instrument.market_kind != "REGULAR":
        raise ValueError(
            f"Instrument {config.symbol} ({instrument.market_kind}) is not enabled for "
            "this continuous PAPER runtime; only regular EURUSD is supported."
        )
    if config.candle_size_seconds == 30:
        raise ValueError(
            "30-second candles are unsupported for this continuous runtime; native "
            "read-only timeframe scope is M1/M5/M15 and this session is enabled only for M1."
        )
    if config.candle_size_seconds != SUPPORTED_CANDLE_SECONDS:
        raise ValueError(
            f"Timeframe {config.candle_size_seconds}s is not enabled for the selected "
            "bundle/runtime combination; only 60s M1 is supported."
        )

    if config.max_runtime_seconds is not None and (
        not math.isfinite(config.max_runtime_seconds) or config.max_runtime_seconds <= 0
    ):
        raise ValueError("Duration must be a positive number of seconds or 'unbounded'.")


def parse_duration(raw: str) -> float | None:
    """Parse the UI duration text; ``None`` means explicitly unbounded."""
    value = raw.strip().lower()
    if value in {"", "unbounded", "until stopped", "none", "∞"}:
        return None
    try:
        seconds = float(value)
    except ValueError as exc:
        raise ValueError("Duration must be a positive number of seconds or 'unbounded'.") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Duration must be a positive number of seconds or 'unbounded'.")
    return seconds


# ---------------------------------------------------------------------------
# One-worker runtime owner
# ---------------------------------------------------------------------------


class ContinuousPaperSession:
    """Own exactly one continuous PAPER runtime worker and cached telemetry."""

    def __init__(
        self,
        repo_root: Path,
        *,
        desktop_observation_service: Any | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.desktop_observation_service = desktop_observation_service
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runtime: ContinuousBotRuntime | None = None
        self._lease_token: str | None = None
        self._pending_stop: str | None = None
        self._pending_stop_reason: str | None = None
        self._telemetry = self._idle_telemetry("IDLE")

    @staticmethod
    def _make_telemetry(data: dict[str, Any]) -> ContinuousPaperTelemetry:
        return ContinuousPaperTelemetry(MappingProxyType(dict(data)))

    def _idle_telemetry(self, state: str, error: str | None = None) -> ContinuousPaperTelemetry:
        return self._make_telemetry({
            "session_state": state,
            "session_active": False,
            "data_source": "none",
            "simulation": "NONE",
            "authentication_status": "UNKNOWN",
            "read_only_market_permission": "NOT_GRANTED",
            "practice_wallet_authority": "UNKNOWN",
            "local_paper_execution": "LOCAL_PAPER_ONLY",
            "genuine_broker_execution": "DISABLED",
            "last_error": error,
            "desktop_shadow": {
                "status": "DISABLED" if state == "IDLE" else "UNAVAILABLE",
                "reason": "No active continuous PAPER session to observe",
            },
        })

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def latest_snapshot(self) -> ContinuousPaperTelemetry:
        with self._lock:
            return self._telemetry

    def start(
        self,
        config: ContinuousPaperConfig,
        observation_token: ObservationAuthorizationToken,
        *,
        preflight: ContinuousPaperPreflight,
    ) -> None:
        """Start one runtime worker. Validation and thread creation are non-blocking."""
        validate_session_config(config, preflight=preflight)
        if not observation_token.is_valid():
            raise ValueError(
                "An explicit non-empty observation authorization token is required for "
                "genuine broker market data."
            )

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError(
                    "Duplicate Start rejected: a continuous PAPER session is already active."
                )
            if has_active_broker_session():
                raise RuntimeError("Only one supervised broker session is allowed at a time.")
            self._lease_token = uuid.uuid4().hex
            _acquire_broker_lease(self._lease_token)
            self._pending_stop = None
            self._pending_stop_reason = None
            self._telemetry = self._make_telemetry({
                "session_state": "STARTING",
                "session_active": True,
                "data_source": "pending",
                "simulation": "PAPER_ONLY",
                "config": config.to_dict(),
                "desktop_shadow": {
                    "status": "ENABLED" if config.desktop_shadow_enabled else "DISABLED"
                },
            })
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(config, observation_token, self._lease_token),
                name=CONTINUOUS_SESSION_THREAD,
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception:
                _release_broker_lease(self._lease_token)
                self._thread = None
                self._lease_token = None
                self._telemetry = self._idle_telemetry("IDLE", "Runtime worker failed to start")
                raise

    def request_stop(self) -> None:
        """Request graceful shutdown without blocking the caller."""
        with self._lock:
            if self._pending_stop is None:
                self._pending_stop = "stop"
            loop, runtime = self._loop, self._runtime
        self._dispatch_stop(loop, runtime)

    def emergency_stop(self, reason: str = "Operator emergency stop from Execution Center") -> None:
        """Latch the existing risk kill switch immediately."""
        with self._lock:
            self._pending_stop = "emergency"
            self._pending_stop_reason = reason
            loop, runtime = self._loop, self._runtime
        self._dispatch_stop(loop, runtime)

    def _dispatch_stop(
        self,
        loop: asyncio.AbstractEventLoop | None,
        runtime: ContinuousBotRuntime | None,
    ) -> None:
        if loop is None or loop.is_closed() or runtime is None:
            return
        with self._lock:
            kind, reason = self._pending_stop or "stop", self._pending_stop_reason
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self._async_stop(runtime, kind, reason))
            )
        except RuntimeError as exc:  # loop closed between read and scheduling
            logger.debug("Continuous PAPER stop dispatch failed: %s", exc)

    async def _async_stop(
        self,
        runtime: ContinuousBotRuntime,
        kind: str,
        reason: str | None = None,
    ) -> None:
        try:
            if kind == "emergency":
                runtime.emergency_stop(reason=reason or "Operator emergency stop")
            else:
                runtime.request_stop()
            if runtime.client is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(runtime.client.close(), timeout=5.0)
        except Exception as exc:  # noqa: BLE001 - failure handling must not kill the loop
            logger.error("Continuous PAPER stop handling failed: %s", exc)

    def shutdown(self, *, timeout_seconds: float = 8.0) -> bool:
        """Request stop and wait a bounded time for worker exit."""
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return True
        self.request_stop()
        thread.join(timeout=max(0.0, timeout_seconds))
        return not thread.is_alive()

    def _runtime_config(
        self,
        config: ContinuousPaperConfig,
        observation_token: ObservationAuthorizationToken,
    ) -> RuntimeConfig:
        return RuntimeConfig(
            symbol=config.symbol,
            candle_size_seconds=config.candle_size_seconds,
            mode=BotMode.OBSERVE_ONLY,
            initial_balance=10000.0,
            payout_rate=0.85,
            fixed_stake=100.0,
            model_path=config.model_path,
            use_saved_credentials=True,
            saved_account_id=config.account_id,
            dev_mock=False,
            # OBSERVE_ONLY with a validated human token uses the read-only broker
            # transport; Practice wallet authority remains a separate execution gate.
            require_practice_verification=False,
            observation_token=observation_token,
            max_runtime_seconds=config.max_runtime_seconds,
            desktop_observation_shadow=config.desktop_shadow_enabled,
        )

    def _run_worker(
        self,
        config: ContinuousPaperConfig,
        observation_token: ObservationAuthorizationToken,
        lease_token: str,
    ) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_async(config, observation_token))
        except Exception as exc:
            logger.exception("Continuous PAPER worker failed")
            self._publish(
                self._runtime,
                state="ERROR",
                error=f"{type(exc).__name__}: {exc}",
                config=config,
            )
        finally:
            with contextlib.suppress(Exception):
                loop.close()
            _release_broker_lease(lease_token)
            with self._lock:
                self._loop = None
                self._runtime = None
                if self._thread is threading.current_thread():
                    self._thread = None
                self._lease_token = None

    async def _run_async(
        self,
        config: ContinuousPaperConfig,
        observation_token: ObservationAuthorizationToken,
    ) -> None:
        runtime = ContinuousBotRuntime(
            config=self._runtime_config(config, observation_token),
            sessions_dir=self.repo_root / "data" / "bot_sessions",
            desktop_observation_service=(
                self.desktop_observation_service if config.desktop_shadow_enabled else None
            ),
        )
        with self._lock:
            self._runtime = runtime
            self._loop = asyncio.get_running_loop()
            pending_stop, pending_reason = self._pending_stop, self._pending_stop_reason
        if pending_stop:
            await self._async_stop(runtime, pending_stop, pending_reason)

        self._publish(runtime, state="STARTING", config=config)
        publisher = asyncio.create_task(self._publish_loop(runtime, config))
        final_error: str | None = None
        final_snapshot: BotStatusSnapshot | None = None
        final_state = runtime.state.value
        try:
            final_snapshot = await runtime.run()
            final_state = runtime.state.value
        except Exception as exc:  # noqa: BLE001 - final snapshot still carries diagnostics
            final_error = f"{type(exc).__name__}: {exc}"
            final_state = "ERROR"
            final_snapshot = runtime.get_status_snapshot()
            self._publish(
                runtime,
                state=final_state,
                error=final_error,
                config=config,
            )
        finally:
            publisher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await publisher
        self._publish(
            runtime,
            state=final_state,
            config=config,
            error=final_error,
            final_snapshot=final_snapshot,
        )

    async def _publish_loop(
        self, runtime: ContinuousBotRuntime, config: ContinuousPaperConfig
    ) -> None:
        while True:
            self._publish(runtime, state=runtime.state.value, config=config)
            await asyncio.sleep(0.5)

    def _shadow_status(self, *, enabled: bool = False) -> dict[str, Any]:
        if not enabled:
            return {"status": "DISABLED", "reason": "Desktop Shadow was not selected"}
        service = self.desktop_observation_service
        if service is None:
            return {
                "status": "UNAVAILABLE",
                "enabled": True,
                "reason": "Desktop Shadow was selected but no dashboard-owned service is available",
            }
        try:
            observation = service.latest()
            adapter = getattr(service, "adapter", None)
            capture_running = bool(getattr(service, "is_running", False))
            warnings = [
                str(item) for item in getattr(observation, "warnings", ()) if isinstance(item, str)
            ]
            readiness = str(getattr(observation, "readiness", "UNKNOWN"))
            payload: dict[str, Any] = {
                "status": readiness,
                "enabled": True,
                "readiness": readiness,
                "capture_running": capture_running,
                "adapter": type(adapter).__name__ if adapter is not None else "UNKNOWN",
                "recognition_status": str(getattr(observation, "recognition_status", "UNKNOWN")),
                "safety_status": str(getattr(observation, "safety_status", "UNKNOWN")),
                "warnings": warnings,
                "captured_at_utc": getattr(observation, "captured_at_utc", None),
                "evidence_class": str(getattr(observation, "evidence_class", "UNKNOWN")),
                "stop_file_present": bool(getattr(observation, "stop_file_present", False)),
                "comparison": None,
                "journal_dir": str(service.journal_dir()),
            }
            if not capture_running or type(adapter).__name__ == "NullAdapter":
                payload["status"] = "UNAVAILABLE"
                payload["reason"] = (
                    "Desktop Shadow was selected but the capture worker is not active"
                )
            journal = getattr(service, "journal", None)
            if journal is not None:
                last = journal.read_last("shadow_comparisons.jsonl")
                if isinstance(last, dict):
                    raw_rec = last.get("record")
                    record: dict[str, Any] = raw_rec if isinstance(raw_rec, dict) else last
                    payload["comparison"] = {
                        "comparison_id": record.get("comparison_id"),
                        "status": record.get("status"),
                        "decision_id": record.get("decision_id"),
                        "observed_at_utc": last.get("logged_at_utc"),
                    }
            return payload
        except Exception as exc:  # noqa: BLE001 - shadow status is advisory
            return {
                "status": "UNAVAILABLE",
                "enabled": True,
                "reason": f"{type(exc).__name__}: {exc}",
            }

    def _publish(
        self,
        runtime: ContinuousBotRuntime | None,
        *,
        state: str,
        config: ContinuousPaperConfig | None = None,
        error: str | None = None,
        final_snapshot: Any | None = None,
    ) -> None:
        try:
            snapshot = final_snapshot
            if snapshot is None and runtime is not None:
                snapshot = runtime.get_status_snapshot()
            data = snapshot.to_dict() if snapshot is not None else {}
            data.update({
                "session_state": state,
                "session_active": bool(runtime is not None and runtime.is_running),
                "data_source": data.get("data_source", "none"),
                "simulation": "PAPER_ONLY",
                "real_order_execution": "DISABLED",
                "authentication_status": data.get("authentication_status", "UNKNOWN"),
                "read_only_market_permission": data.get(
                    "read_only_market_permission", "NOT_GRANTED"
                ),
                "practice_wallet_authority": data.get("practice_wallet_authority", "UNKNOWN"),
                "local_paper_execution": data.get("local_paper_execution", "LOCAL_PAPER_ONLY"),
                "genuine_broker_execution": data.get("genuine_broker_execution", "DISABLED"),
                "desktop_shadow": self._shadow_status(
                    enabled=bool(config and config.desktop_shadow_enabled)
                ),
                "last_error": error or data.get("last_error"),
                "final_report_path": (
                    str(runtime.final_report_path)
                    if runtime is not None and runtime.final_report_path is not None
                    else None
                ),
                "final_journal_path": (
                    str(runtime.final_journal_path)
                    if runtime is not None and runtime.final_journal_path is not None
                    else None
                ),
            })
            if config is not None:
                data["config"] = config.to_dict()
            telemetry = self._make_telemetry(data)
        except Exception as exc:  # noqa: BLE001 - telemetry publication must never break runtime
            telemetry = self._idle_telemetry(
                state, f"Telemetry failure: {type(exc).__name__}: {exc}"
            )
        with self._lock:
            self._telemetry = telemetry
