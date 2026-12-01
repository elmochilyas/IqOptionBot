"""Continuous bot runtime coordinating authentication, live observation, and paper trading.

Implements Sections 3, 4, 9, 11:
- Long-running, owner-controlled async runtime without multi-process restarts
- In-memory authenticated session lifetime with zero disk-persistence of passwords or SSID tokens
- Live observation stream integration with strictly read-only broker connectors
- Dynamic streaming inference, probability calibration, risk management, and forward paper trading
- Interactive start, pause, resume, emergency stop, and graceful shutdown controls
- Complete telemetry logging and session persistence
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from iqoption_research.auth.config import RuntimeSecurityConfig
from iqoption_research.auth.manager import AuthenticationManager
from iqoption_research.auth.provider import IQOptionAuthProvider, MockAuthProvider
from iqoption_research.auth.state import AuthStatus
from iqoption_research.bot.controller import BotConfig, BotController, BotMode
from iqoption_research.bot.monitor import BotStatusSnapshot
from iqoption_research.bot.persistence import (
    atomic_write_json,
    write_latest_pair,
    write_latest_snapshot,
)
from iqoption_research.bot.session import DEFAULT_PREDICTION_BUFFER_SIZE
from iqoption_research.connectors.iqoption.client import AsyncIQOption
from iqoption_research.connectors.iqoption.exceptions import ReconnectExhaustedError
from iqoption_research.execution.risk import RiskConfig
from iqoption_research.inference.loader import SafeModelArtifactLoader
from iqoption_research.inference.pipeline import ModelInferencePipeline
from iqoption_research.inference.validation import ModelIntegrityValidator
from iqoption_research.market_data.collector import HistoricalDataCollector
from iqoption_research.ml.tracking.artifacts import ModelBundle
from iqoption_research.models.connection import ConnectionState, DisconnectReason
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.observation.adapter import (
    MarketObservationAdapter,
    ObservationAuthorizationToken,
    ObservationMode,
)
from iqoption_research.observation.candle_recovery import (
    CandleRecoveryStage,
    CandleRecoveryState,
)
from iqoption_research.observation.heartbeat import FeedHealthStatus
from iqoption_research.streaming.events import (
    StreamValidationResult,
    StreamValidationVerdict,
    validate_streaming_candle,
)

logger = logging.getLogger(__name__)

DEFAULT_SESSIONS_DIR: Final[Path] = Path("data/bot_sessions")


class RuntimeState(StrEnum):
    """Lifecycle states of the continuous bot runtime."""

    IDLE = "IDLE"
    AUTHENTICATING = "AUTHENTICATING"
    AUTHENTICATED = "AUTHENTICATED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Consolidated configuration for continuous bot runtime execution."""

    symbol: str = "EURUSD"
    candle_size_seconds: int = 60
    mode: BotMode = BotMode.OFFLINE_REPLAY
    initial_balance: float = 10000.0
    payout_rate: float = 0.85
    fixed_stake: float = 100.0
    model_path: Path | str | None = None
    use_saved_credentials: bool = False
    saved_account_id: str | None = None
    dev_mock: bool = True
    risk_config: RiskConfig = field(default_factory=RiskConfig)
    require_practice_verification: bool = True
    observation_token: ObservationAuthorizationToken | None = None
    max_runtime_seconds: float | None = None
    startup_grace_seconds: float = 30.0
    impute_missing_quotes: bool = False
    desktop_observation_shadow: bool = False
    enable_candle_gap_recovery: bool = True
    candle_recovery_timeout_seconds: float = 120.0
    max_candle_recovery_attempts: int = 3
    allow_fresh_warmup_after_gap: bool = True


class ContinuousBotRuntime:
    """Long-running async runtime orchestrating broker observation, ML, and paper trading."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        auth_manager: AuthenticationManager | None = None,
        client: AsyncIQOption | None = None,
        model_bundle: ModelBundle | None = None,
        sessions_dir: Path | str | None = None,
        controller: BotController | None = None,
        prediction_buffer_size: int = DEFAULT_PREDICTION_BUFFER_SIZE,
        desktop_observation_service: Any | None = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self.state = RuntimeState.IDLE
        self.auth_manager = auth_manager or self._init_auth_manager()
        self.client = client
        self.model_bundle = model_bundle
        self.sessions_dir = Path(sessions_dir) if sessions_dir is not None else DEFAULT_SESSIONS_DIR
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.prediction_buffer_size = prediction_buffer_size

        self._controller: BotController | None = controller
        self._shutdown_event = asyncio.Event()
        self._pause_event = asyncio.Event()
        self._pause_event.set()  # Not paused by default
        self._last_error: str | None = None
        self._started_at: float | None = None
        self._run_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._watchdog: Any | None = None
        self._feed_recovery_attempts: set[tuple[str, str]] = set()
        self._startup_grace_task: asyncio.Task[None] | None = None
        self._max_runtime_task: asyncio.Task[None] | None = None
        self._first_candle_received: bool = False
        self._termination_reason: str | None = None
        self._last_message_time: str | None = None
        self._candle_recovery = CandleRecoveryState(
            max_attempts=max(1, int(self.config.max_candle_recovery_attempts)),
            timeout_seconds=max(1.0, float(self.config.candle_recovery_timeout_seconds)),
        )
        self._final_snapshot: BotStatusSnapshot | None = None
        self._final_access_status: dict[str, str] | None = None
        self._session_id: str | None = None
        self.desktop_observation_service: Any | None = None
        self.desktop_shadow_recorder: Any | None = None
        self._paper_engine_observer: Callable[[Any], Any] | None = None
        self._owns_desktop_observation_service = False
        self.final_report_path: Path | None = None
        self.final_journal_path: Path | None = None
        from iqoption_research.desktop_observation.service import desktop_shadow_opted_in

        if desktop_observation_service is not None:
            # Borrowed service: the caller owns its lifecycle. Never start or stop it here.
            service = desktop_observation_service
            shadow_enabled = True
        elif self.config.desktop_observation_shadow or desktop_shadow_opted_in():
            from iqoption_research.desktop_observation.service import (
                DesktopObservationService,
            )

            service = DesktopObservationService.from_environment(enabled=True, auto_start=False)
            self._owns_desktop_observation_service = True
            shadow_enabled = True
        else:
            service = None
            shadow_enabled = False

        if shadow_enabled and service is not None:
            from iqoption_research.desktop_observation.paper import (
                PaperDecisionRecorder,
                wrap_paper_engine,
            )

            recorder = PaperDecisionRecorder(service.latest, service.journal)
            self.desktop_observation_service = service
            self.desktop_shadow_recorder = recorder
            self._paper_engine_observer = lambda engine: wrap_paper_engine(
                engine,
                recorder,
                candle_size_seconds=self.config.candle_size_seconds,
            )
            if self._controller is not None and not hasattr(
                self._controller.engine, "shadow_recorder"
            ):
                self._controller.engine = self._paper_engine_observer(self._controller.engine)

    def _init_auth_manager(self) -> AuthenticationManager:
        provider = MockAuthProvider() if self.config.dev_mock else IQOptionAuthProvider()
        return AuthenticationManager(
            config=RuntimeSecurityConfig(
                require_practice_verification=self.config.require_practice_verification
            ),
            provider=provider,
        )

    def build_controller(
        self,
        session_id: str | None = None,
        prediction_buffer_size: int | None = None,
    ) -> BotController:
        """Construct an initialized BotController using current runtime configuration."""
        buf_size = (
            prediction_buffer_size
            if prediction_buffer_size is not None
            else self.prediction_buffer_size
        )
        bot_cfg = BotConfig(
            symbol=self.config.symbol,
            candle_size_seconds=self.config.candle_size_seconds,
            mode=self.config.mode,
            initial_balance=self.config.initial_balance,
            payout_rate=self.config.payout_rate,
            fixed_stake=self.config.fixed_stake,
            risk_config=self.config.risk_config,
            observation_token=self.config.observation_token,
            sessions_dir=self.sessions_dir,
        )
        return BotController(
            config=bot_cfg,
            session_id=session_id,
            prediction_buffer_size=buf_size,
            paper_engine_observer=self._paper_engine_observer,
        )

    @property
    def is_running(self) -> bool:
        return self.state == RuntimeState.RUNNING

    @property
    def is_paused(self) -> bool:
        return self.state == RuntimeState.PAUSED

    @property
    def controller(self) -> BotController | None:
        return self._controller

    def pause(self) -> None:
        """Pause trade execution while retaining market observation."""
        if self.state != RuntimeState.RUNNING:
            raise RuntimeError(f"Cannot pause runtime from state '{self.state.value}'")
        self._pause_event.clear()
        if self._controller is not None:
            self._controller.pause()
        self.state = RuntimeState.PAUSED
        logger.info("Continuous bot runtime PAUSED by operator.")

    def resume(self) -> None:
        """Resume trade execution from paused state."""
        if self.state != RuntimeState.PAUSED:
            raise RuntimeError(f"Cannot resume runtime from state '{self.state.value}'")
        self._pause_event.set()
        if self._controller is not None:
            self._controller.resume()
        self.state = RuntimeState.RUNNING
        logger.info("Continuous bot runtime RESUMED by operator.")

    def request_stop(self) -> None:
        """Signal the continuous runtime loop to shut down cleanly."""
        logger.info("Stop requested by operator.")
        if not self._termination_reason:
            self._termination_reason = "OPERATOR_STOP: Graceful stop requested by operator"
        self.state = RuntimeState.STOPPING
        self._shutdown_event.set()

    def emergency_stop(self, reason: str = "Operator triggered emergency kill switch") -> None:
        """Immediately trip risk kill switch and halt runtime."""
        logger.critical("EMERGENCY STOP TRIGGERED: %s", reason)
        if not self._termination_reason:
            self._termination_reason = f"EMERGENCY_STOP: {reason}"
        if self._controller is not None:
            self._controller.emergency_stop(
                reason=reason, snapshot_overrides=self._runtime_snapshot_overrides()
            )
        self.state = RuntimeState.STOPPED
        self._shutdown_event.set()

    @staticmethod
    def _is_socket_closure_error(exc: BaseException) -> bool:
        """Identify a transport closure without treating other failures as benign."""
        message = str(exc).lower()
        return "websocket connection closed" in message or "connection closed" in message

    @property
    def _has_operator_terminal_reason(self) -> bool:
        """Whether shutdown was deliberately requested by the operator/deadline."""
        reason = str(self._termination_reason or "")
        return reason.startswith((
            "OPERATOR_STOP:",
            "EMERGENCY_STOP:",
            "MAX_RUNTIME_REACHED:",
            "CANCELLED:",
        ))

    def _clear_matching_socket_error(self) -> None:
        """Clear only the expected closure error, preserving genuine feed errors."""
        if self._last_error and self._is_socket_closure_error(Exception(self._last_error)):
            self._last_error = None
        controller = self._controller
        if controller is None:
            return
        monitor = getattr(controller, "monitor", None)
        last_error = getattr(monitor, "_last_error", None)
        if (
            monitor is not None
            and last_error
            and self._is_socket_closure_error(Exception(last_error))
        ):
            monitor.clear_error()

    async def start_interactive_session(
        self,
        *,
        email: str | None = None,
        password: str | None = None,
    ) -> bool:
        """Authenticate in-memory session interactively or via saved vault."""
        self.state = RuntimeState.AUTHENTICATING
        if self.config.use_saved_credentials:
            logger.info("Loading explicitly selected credentials from Windows Credential Vault...")
            success = await self.auth_manager.login_saved(account_id=self.config.saved_account_id)
        else:
            logger.info("Authenticating interactively...")
            success = await self.auth_manager.login_interactive(email=email, password=password)

        if (
            not success
            or self.auth_manager.session is None
            or not self.auth_manager.session.is_active
            or (
                self.auth_manager.config.require_practice_verification
                and self.auth_manager.state_machine.current_state == AuthStatus.ACCOUNT_UNVERIFIED
            )
        ):
            self.state = RuntimeState.ERROR
            auth_err = (
                self.auth_manager.last_error
                or "Authentication failed: no active session established."
            )
            self._last_error = auth_err
            self._termination_reason = f"AUTH_FAILED: {auth_err}"
            self.client = None  # Clear any stale client reference from partial initialization
            if self._controller is not None:
                self._controller.fail(
                    auth_err, snapshot_overrides=self._runtime_snapshot_overrides()
                )
            return False

        if self.config.saved_account_id is not None:
            bound_account_id = getattr(self.auth_manager.session, "account_id", None)
            if bound_account_id != self.config.saved_account_id:
                auth_err = (
                    "Authenticated session is bound to a different account than the "
                    "explicitly selected vault account."
                )
                self.state = RuntimeState.ERROR
                self._last_error = auth_err
                self._termination_reason = f"AUTH_FAILED: {auth_err}"
                self.client = None
                return False

        self.state = RuntimeState.AUTHENTICATED
        self.client = None  # Ensure client is clean for fresh session initialization
        return True

    def _prepare_model_bundle(self) -> ModelBundle:
        """Load and validate model bundle from configured path or fallback."""
        if self.model_bundle is not None:
            return self.model_bundle

        if self.config.model_path is not None:
            path = Path(self.config.model_path)
            if not path.exists():
                raise FileNotFoundError(f"Configured model artifact not found: {path}")
            loader = SafeModelArtifactLoader()
            bundle, _report = loader.load(path)
            return bundle

        # Build quick baseline bundle if none provided
        from iqoption_research.cli.commands.bot_cmd import _train_quick_model_bundle

        logger.info("No external model path supplied; initializing baseline bundle.")
        return _train_quick_model_bundle()

    async def run(
        self,
        *,
        candles_iterable: list[Candle] | None = None,
    ) -> BotStatusSnapshot:
        """Execute the continuous runtime loop.

        Supports:
        - OFFLINE_REPLAY with deterministic historical or synthetic candles.
        - OBSERVE_ONLY with live authenticated WebSocket completed-candle feed.
        """
        self.state = RuntimeState.STARTING
        self._started_at = time.time()
        self._shutdown_event.clear()
        self._pause_event.set()

        # 1. Prepare and validate model bundle
        bundle = self._prepare_model_bundle()
        validator = ModelIntegrityValidator()
        report = validator.validate_bundle(bundle)
        if not report.is_valid:
            self.state = RuntimeState.ERROR
            self._last_error = f"Model validation failed: {'; '.join(report.errors)}"
            raise ValueError(self._last_error)

        # Check stream compatibility
        has_quotes = self.config.impute_missing_quotes
        has_vol = getattr(self.config, "include_volume", True)
        compat, compat_err = validator.check_stream_compatibility(
            bundle, has_quotes=has_quotes, has_volume=has_vol
        )
        if not compat:
            logger.warning("Stream compatibility notice: %s", compat_err)

        inference = ModelInferencePipeline(bundle)

        # 2. Setup observation adapter
        obs_mode = (
            ObservationMode.OBSERVE_ONLY
            if self.config.mode == BotMode.OBSERVE_ONLY
            else ObservationMode.OFFLINE_REPLAY
        )
        adapter = MarketObservationAdapter(
            mode=obs_mode,
            symbol=self.config.symbol,
            candle_size_seconds=self.config.candle_size_seconds,
            authorization_token=self.config.observation_token,
        )

        # 3. Setup bot controller
        bot_cfg = BotConfig(
            symbol=self.config.symbol,
            mode=self.config.mode,
            candle_size_seconds=self.config.candle_size_seconds,
            initial_balance=self.config.initial_balance,
            payout_rate=self.config.payout_rate,
            fixed_stake=self.config.fixed_stake,
            risk_config=self.config.risk_config,
            observation_token=self.config.observation_token,
            sessions_dir=self.sessions_dir,
        )
        if self._controller is None:
            self._controller = BotController(
                config=bot_cfg,
                model_bundle=bundle,
                inference_pipeline=inference,
                observation_adapter=adapter,
                prediction_buffer_size=self.prediction_buffer_size,
                paper_engine_observer=self._paper_engine_observer,
            )
        self._session_id = self._controller.session.session_id

        if self.desktop_observation_service is not None and self._owns_desktop_observation_service:
            self.desktop_observation_service.start()

        # 4. Start controller
        self._controller.start()
        self.state = RuntimeState.RUNNING

        try:
            # 5. Ingestion loop wrapped in absolute monotonic wall-clock deadline
            if self.config.max_runtime_seconds is not None and self.config.max_runtime_seconds > 0:
                async with asyncio.timeout(self.config.max_runtime_seconds):
                    if self.config.mode == BotMode.OFFLINE_REPLAY:
                        await self._run_replay_loop(candles_iterable or [])
                    else:
                        await self._run_live_observation_loop()
            else:
                if self.config.mode == BotMode.OFFLINE_REPLAY:
                    await self._run_replay_loop(candles_iterable or [])
                else:
                    await self._run_live_observation_loop()
        except TimeoutError:
            logger.info(
                "Runtime reached monotonic deadline (%.1fs). Halting cleanly.",
                self.config.max_runtime_seconds,
            )
            self._termination_reason = (
                f"MAX_RUNTIME_REACHED: {self.config.max_runtime_seconds:.1f}s deadline elapsed"
            )
            self.state = RuntimeState.STOPPING
            self._shutdown_event.set()
        except asyncio.CancelledError:
            logger.info("Runtime execution cancelled.")
            self._termination_reason = "CANCELLED: Runtime execution cancelled"
            self.state = RuntimeState.STOPPING
            self._shutdown_event.set()
        except Exception as exc:
            expected_stop_closure = (
                self._shutdown_event.is_set()
                and self._has_operator_terminal_reason
                and self._is_socket_closure_error(exc)
            )
            if expected_stop_closure:
                # The socket closes as a consequence of the operator/deadline
                # stop. It is not a new runtime failure and must not overwrite
                # the terminal classification with ERROR.
                logger.info("WebSocket closed after intentional stop; treating as clean shutdown.")
                self.state = RuntimeState.STOPPING
                self._clear_matching_socket_error()
            else:
                logger.error("Error in continuous runtime loop: %s", exc)
                self.state = RuntimeState.ERROR
                err_msg = self._last_error or str(exc)
                self._last_error = err_msg
                is_auth_err = "Authentication failed" in str(exc) or "AUTH_FAILED" in str(
                    self._termination_reason
                )
                if not self._termination_reason or self._termination_reason.startswith("ERROR:"):
                    self._termination_reason = (
                        f"AUTH_FAILED: {err_msg}" if is_auth_err else f"ERROR: {err_msg}"
                    )
                if self._controller is not None:
                    self._controller.fail(
                        err_msg, snapshot_overrides=self._runtime_snapshot_overrides()
                    )
            self._shutdown_event.set()
            if not expected_stop_closure:
                raise
        finally:
            await self._cleanup()

        snap = self.get_status_snapshot()
        if snap is not None:
            return snap
        if self._final_snapshot is not None:
            return self._final_snapshot
        if self._controller is not None:
            c_snap = self._controller.get_status_snapshot()
            if c_snap is not None:
                return c_snap
        return BotStatusSnapshot(
            state=self.state.value,
            mode=self.config.mode.value,
            uptime_seconds=max(0.0, time.time() - self._started_at if self._started_at else 0.0),
            symbol=self.config.symbol,
            connection_status="disconnected",
            model_name="None",
            model_provenance="unknown",
            data_provenance="unknown",
            signal_authority="none",
            session_id=self._session_id or "unknown",
            termination_reason=self._termination_reason,
            last_error=self._last_error,
        )

    async def _run_replay_loop(self, candles: list[Candle]) -> None:
        """Ingest historical/synthetic candle series in replay mode."""
        for candle in candles:
            if self._shutdown_event.is_set():
                break

            await self._pause_event.wait()

            if (
                self.config.max_runtime_seconds is not None
                and self._started_at is not None
                and (time.time() - self._started_at) >= self.config.max_runtime_seconds
            ):
                logger.info("Max runtime seconds reached. Halting replay.")
                self._termination_reason = (
                    f"MAX_RUNTIME_REACHED: {self.config.max_runtime_seconds:.1f}s deadline elapsed"
                )
                break

            if self._controller is not None:
                self._controller.process_candle(candle, now_ts=float(candle.to_ts))

            # Small yield to permit event handling
            await asyncio.sleep(0.001)

        if not self._shutdown_event.is_set() and not self._termination_reason:
            self._termination_reason = "REPLAY_COMPLETED: Processed all historical candles"

    def _runtime_snapshot_overrides(self) -> dict[str, Any]:
        """Runtime-owned fields that must survive controller terminal writes."""
        snapshot = self.get_status_snapshot()
        if snapshot is None:
            return {}
        data = snapshot.to_dict()
        keys = (
            "termination_reason",
            "time_remaining_seconds",
            "connection_status",
            "reconnection_attempts",
            "reconnect_attempts_total",
            "reconnect_requests_total",
            "reconnect_noops_total",
            "reconnect_exhaustions_total",
            "last_reconnect_result",
            "last_reconnect_reason",
            "account_evidence_source",
            "safety_verdict",
            "safety_block_reason",
            "original_rejection_reason",
            "safety_verification_age_seconds",
            "risk_halt_reason",
            "risk_halt_ts",
            "last_message_time",
            "authentication_status",
            "read_only_market_permission",
            "practice_wallet_authority",
            "local_paper_execution",
            "genuine_broker_execution",
            "candle_recovery_stage",
            "candle_recovery_attempts",
            "candle_recovery_max_attempts",
            "candle_recovery_time_remaining_seconds",
            "candle_recovery_backfill_result",
            "candle_recovery_last_gap",
            "candle_recovery_duplicates_removed",
            "candle_recovery_out_of_order_reordered",
            "candle_rejection_diagnostics",
            "paper_decision_permission",
            "paper_decision_block_reason",
        )
        # Never publish runtime None values over a controller-supplied terminal
        # reason/error. The controller owns last_error on every terminal path.
        return {key: data[key] for key in keys if data.get(key) is not None}

    def _publish_runtime_snapshot(self) -> None:
        """Publish a fresh runtime-aware snapshot without waiting for new candles."""
        if self._controller is None:
            return
        snapshot = self.get_status_snapshot()
        if snapshot is None:
            return
        started = self._controller.session.started_at_ts
        write_latest_snapshot(
            self.sessions_dir,
            snapshot.to_dict(),
            session_id=self._session_id,
            started_at_ts=started,
        )

    @staticmethod
    def _recovery_candle_is_valid(
        candle: Candle,
        *,
        symbol: str,
        size_seconds: int,
        expected_provenance: str,
    ) -> bool:
        """Fail-closed validation shared by historical backfill and the gap anchor."""
        if candle.symbol.strip().upper() != symbol:
            return False
        if int(candle.size.value) != int(size_seconds):
            return False
        if not candle.is_complete:
            return False
        if candle.provenance != expected_provenance:
            return False
        if candle.identity_provenance not in {
            "explicit_broker_metadata",
            "verified_correlated_request",
        }:
            return False
        if candle.to_ts - candle.from_ts != int(size_seconds):
            return False
        return validate_streaming_candle(
            candle,
            now_ts=float(candle.to_ts),
            max_staleness_seconds=float("inf"),
            is_replay=True,
        ).is_valid

    async def _fetch_verified_gap_candles(
        self,
        anchor: Candle,
        candidate: Candle,
    ) -> tuple[list[Candle] | None, str]:
        """Fetch and validate only the missing interval through the read-only path."""
        size_seconds = int(self.config.candle_size_seconds)
        span = candidate.from_ts - anchor.to_ts
        if span <= 0 or span % size_seconds:
            return None, "invalid_missing_interval"
        missing_bars = span // size_seconds
        if missing_bars > 999:
            return None, "gap_too_large_for_verified_backfill"
        if self.client is None or getattr(self.client, "offline", False):
            return None, "verified_backfill_unavailable_offline_client"

        count = min(1000, missing_bars + 1)
        try:
            result = await self.client.get_candles(
                self.config.symbol,
                size=CandleSize(size_seconds),
                count=count,
                endtime=int(candidate.from_ts),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - bounded, advisory recovery path
            return None, f"backfill_error:{type(exc).__name__}"

        if getattr(result, "errors", ()):
            return None, "backfill_contained_invalid_candles"
        if getattr(result, "source", None) != "iqoption":
            return None, "backfill_provenance_not_broker"

        seen: dict[tuple[int, int], Candle] = {}
        duplicates = 0
        out_of_order = False
        raw_candles = list(getattr(result, "candles", ()))
        ordered_raw = sorted(raw_candles, key=lambda item: int(item.from_ts))
        if [item.from_ts for item in raw_candles] != [item.from_ts for item in ordered_raw]:
            out_of_order = True
        self._candle_recovery.out_of_order_reordered = out_of_order

        for fetched in ordered_raw:
            if not (anchor.to_ts <= fetched.from_ts < candidate.from_ts):
                continue
            if not self._recovery_candle_is_valid(
                fetched,
                symbol=self.config.symbol,
                size_seconds=size_seconds,
                expected_provenance="historical",
            ):
                return None, "invalid_verified_backfill_candle"
            key = (int(fetched.from_ts), int(fetched.to_ts))
            if key in seen:
                duplicates += 1
                continue
            seen[key] = fetched
        self._candle_recovery.duplicates_removed = duplicates

        expected_from = list(range(anchor.to_ts, candidate.from_ts, size_seconds))
        recovered = [
            seen[start, start + size_seconds]
            for start in expected_from
            if (start, start + size_seconds) in seen
        ]
        if len(recovered) != len(expected_from):
            return None, f"backfill_incomplete:{len(recovered)}/{len(expected_from)}"

        detail = (
            f"verified_historical_backfill:{len(recovered)} bars"
            f" duplicates_removed={duplicates}"
            f" out_of_order_reordered={int(out_of_order)}"
        )
        return recovered, detail

    def _apply_verified_resync(
        self,
        candles: list[Candle],
        *,
        stage: CandleRecoveryStage,
        backfill_result: str,
        observed_at_ts: float,
    ) -> bool:
        """Warm the feature buffer only; never emit retrospective decisions."""
        if self._controller is None or not candles:
            return False
        predictions_before = self._controller.session.prediction_count
        orders_before = self._controller.engine.portfolio.total_trades
        added = self._controller.warm_up(candles)
        if added != len(candles):
            return False
        # A recovery resync must not create predictions, orders, or journal rows.
        if (
            self._controller.session.prediction_count != predictions_before
            or self._controller.engine.portfolio.total_trades != orders_before
        ):
            return False
        self._controller.observation_adapter.restore_continuity(
            candles[-1], now_ts=observed_at_ts, record_fresh_arrival=False
        )
        self._candle_recovery.set_stage(stage, backfill_result=backfill_result)
        return True

    async def _exhaust_candle_recovery(self, reason: str) -> None:
        """Terminate safely with an accurate completed-candle recovery reason."""
        current_reason = str(self._termination_reason or "")
        self._candle_recovery.mark_exhausted(reason)
        if self._has_operator_terminal_reason:
            self._publish_runtime_snapshot()
            return
        self.state = RuntimeState.ERROR
        self._last_error = reason
        if not current_reason or current_reason.startswith("ERROR:"):
            self._termination_reason = f"CANDLE_RECOVERY_EXHAUSTED: {reason}"
        self._shutdown_event.set()
        self._publish_runtime_snapshot()

    async def _recover_completed_candle_gap(
        self,
        candidate: Candle,
        validation: StreamValidationResult,
        *,
        observed_at_ts: float,
    ) -> None:
        """Recover a genuine completed-candle gap independently of transport success."""
        if self._controller is None or not self.config.enable_candle_gap_recovery:
            return
        if not candidate.is_complete:
            return
        if validation.verdict is not StreamValidationVerdict.GAP_DISCONTINUITY:
            return

        adapter = self._controller.observation_adapter
        anchor = adapter.latest_candle
        if anchor is None:
            return

        new_gap = self._candle_recovery.begin_gap(
            anchor_to_ts=int(anchor.to_ts),
            candidate_from_ts=int(candidate.from_ts),
            candidate_to_ts=int(candidate.to_ts),
            timeframe_seconds=int(self.config.candle_size_seconds),
        )
        diagnostic = self._candle_recovery.record_rejection(
            candidate, validation, expected_from_ts=int(anchor.to_ts)
        )
        # Observation stays live, but no PAPER decision may be emitted until a
        # fresh completed candle proves recovery and the feature buffer is ready.
        self._controller.block_paper_decisions(
            "Completed-candle gap recovery pending: verified continuity not restored"
        )
        self._publish_runtime_snapshot()

        try:
            if self._candle_recovery.stage is CandleRecoveryStage.EXHAUSTED:
                return
            if not new_gap:
                # The same gap is already being recovered. Recording the
                # rejection is useful, but forming frames or repeats must never
                # replenish the independent recovery budget.
                return
            if self._candle_recovery.is_exhausted():
                await self._exhaust_candle_recovery(
                    f"recovery budget exhausted before backfill: {validation.message}"
                )
                return
            if not self._candle_recovery.begin_attempt():
                await self._exhaust_candle_recovery(
                    f"recovery attempt budget exhausted: {validation.message}"
                )
                return

            recovered, detail = await self._fetch_verified_gap_candles(anchor, candidate)
            if recovered is not None:
                # The rejected candidate is a genuine completed stream candle. It
                # is used only to restore continuity/warmup, never for a late
                # decision or a retrospective order.
                if self._recovery_candle_is_valid(
                    candidate,
                    symbol=self.config.symbol,
                    size_seconds=int(self.config.candle_size_seconds),
                    expected_provenance="streaming",
                ):
                    resync = [*recovered, candidate]
                else:
                    resync = recovered
                if self._apply_verified_resync(
                    resync,
                    stage=CandleRecoveryStage.CONTINUITY_RESTORED,
                    backfill_result=detail,
                    observed_at_ts=observed_at_ts,
                ):
                    logger.info("Completed-candle continuity restored: %s", detail)
                    self._publish_runtime_snapshot()
                    return
                detail = f"{detail}; buffer_resync_rejected"

            if self.config.allow_fresh_warmup_after_gap:
                buffer = self._controller.engine.feature_buffer
                if hasattr(buffer, "reset"):
                    buffer.reset()
                if self._recovery_candle_is_valid(
                    candidate,
                    symbol=self.config.symbol,
                    size_seconds=int(self.config.candle_size_seconds),
                    expected_provenance="streaming",
                ) and self._apply_verified_resync(
                    [candidate],
                    stage=CandleRecoveryStage.FRESH_WARMUP_STARTED,
                    backfill_result=f"{detail}; fresh_contiguous_warmup",
                    observed_at_ts=observed_at_ts,
                ):
                    logger.warning(
                        "Verified backfill unavailable (%s); starting fresh contiguous warmup.",
                        detail,
                    )
                    self._publish_runtime_snapshot()
                    return

            await self._exhaust_candle_recovery(
                f"verified backfill and authorized fresh warmup unavailable: {detail}"
            )
        finally:
            diagnostic.update_outcome(
                recovery_stage=self._candle_recovery.stage.value,
                backfill_result=self._candle_recovery.backfill_result,
            )

    def _clear_feed_latch_if_authorized(self) -> bool:
        """Clear only the feed latch, never the operator risk kill switch."""
        if self._has_operator_terminal_reason:
            return False
        if self._watchdog is None or not self._watchdog.is_latched:
            return False
        token_hash = (
            self.config.observation_token.token_hash
            if self.config.observation_token is not None
            else ""
        )
        if not self._watchdog.reset(authorization_token=token_hash):
            return False
        if self._controller is not None:
            self._controller.unblock_ingestion()
        self._feed_recovery_attempts.clear()
        return True

    async def _after_accepted_completed_candle(self) -> None:
        """Advance recovery lifecycle only after a fresh completed candle is accepted."""
        self._clear_feed_latch_if_authorized()
        recovery = self._candle_recovery
        if recovery.stage not in {
            CandleRecoveryStage.CONTINUITY_RESTORED,
            CandleRecoveryStage.FRESH_WARMUP_STARTED,
        }:
            return
        if self._watchdog is not None and self._watchdog.is_latched:
            return
        if self._controller is None:
            return
        buffer = getattr(self._controller.engine, "feature_buffer", None)
        status = getattr(getattr(buffer, "status", None), "value", "unknown")
        if status == "ready" and not self._has_operator_terminal_reason:
            self._controller.unblock_paper_decisions()
            recovery.set_stage(
                CandleRecoveryStage.RESUMED,
                backfill_result=f"{recovery.backfill_result}; resumed_on_fresh_candle",
            )
            self._publish_runtime_snapshot()

    async def _watchdog_loop(self) -> None:
        """Independent timer-driven feed health and heartbeat watchdog."""
        from iqoption_research.observation.watchdog import FeedHealthWatchdog

        if self._controller is None:
            return
        watchdog = FeedHealthWatchdog(self._controller.observation_adapter)
        self._watchdog = watchdog
        self._feed_recovery_attempts.clear()
        last_logged_status: FeedHealthStatus | None = None
        last_log_time: float = 0.0

        while not self._shutdown_event.is_set():
            try:
                watchdog.poll(now_ts=time.time())
                # A silent stream still gets a fresh heartbeat snapshot. Candle
                # counters and candle timestamps remain frozen unless a real
                # completed candle is accepted.
                self._publish_runtime_snapshot()
                now = time.monotonic()
                ls = watchdog.latched_status
                if (
                    watchdog.is_latched
                    and ls is not None
                    and ls in {FeedHealthStatus.STALE, FeedHealthStatus.DISCONNECTED}
                ):
                    block_reason = f"Feed health {ls.value}: {watchdog.latched_reason}"
                    if self._controller.ingestion_blocked_reason != block_reason:
                        self._controller.block_ingestion(block_reason)
                    if ls != last_logged_status or (now - last_log_time) >= 60.0:
                        logger.warning("Feed health issue latched: %s", watchdog.latched_reason)
                        last_logged_status = ls
                        last_log_time = now

                    # Reuse the transport's existing bounded reconnect policy once
                    # per distinct stale-feed latch. Do not fabricate candles and
                    # do not clear the ingestion block until a real candle arrives.
                    recovery_key = (ls.value, watchdog.latched_reason)
                    if recovery_key not in self._feed_recovery_attempts:
                        self._feed_recovery_attempts.add(recovery_key)
                        # A no-op must not consume the single recovery opportunity
                        # for this latch; an actual request is bounded once.
                        request_reconnect = getattr(self.client, "request_reconnect", None)
                        if callable(request_reconnect):
                            try:
                                requested = await request_reconnect(DisconnectReason.TIMEOUT)
                            except ReconnectExhaustedError as exc:
                                self.state = RuntimeState.ERROR
                                self._last_error = str(exc)
                                self._termination_reason = f"RECONNECT_EXHAUSTED: {exc}"
                                self._shutdown_event.set()
                                break
                            except Exception as exc:  # noqa: BLE001 - advisory recovery
                                logger.warning("Stale-feed reconnect request failed: %s", exc)
                            else:
                                if requested:
                                    logger.info(
                                        "Stale-feed recovery requested via bounded reconnect policy."
                                    )
                                else:
                                    # Keep the latch blocked; retry only if the
                                    # transport later becomes eligible. Telemetry
                                    # records the no-op truthfully.
                                    self._feed_recovery_attempts.discard(recovery_key)
                                    logger.warning(
                                        "Stale-feed recovery was a no-op "
                                        "(result=%s, reason=%s); feed remains blocked.",
                                        getattr(self.client, "last_reconnect_result", "noop"),
                                        getattr(
                                            self.client,
                                            "last_reconnect_reason",
                                            DisconnectReason.TIMEOUT.value,
                                        ),
                                    )
                                self._publish_runtime_snapshot()

                # Check if client connection has permanently failed or exhausted reconnects
                if self.client is not None and (
                    self.client.state == ConnectionState.FAILED
                    or getattr(self.client, "is_closed", False)
                ):
                    fail_reason = getattr(self.client, "fail_reason", None)
                    if (
                        fail_reason == DisconnectReason.RECONNECT_EXHAUSTED
                        or self.client.state == ConnectionState.FAILED
                    ):
                        logger.error(
                            "Watchdog detected broker connection failure / reconnect "
                            "exhausted; halting."
                        )
                        self.state = RuntimeState.ERROR
                        self._last_error = "Broker connection failed / reconnect exhausted"
                        self._termination_reason = "RECONNECT_EXHAUSTED: Reconnect budget exhausted"
                        self._shutdown_event.set()
                        break

            except ReconnectExhaustedError as exc:
                self.state = RuntimeState.ERROR
                self._last_error = str(exc)
                self._termination_reason = f"RECONNECT_EXHAUSTED: {exc}"
                self._shutdown_event.set()
                break
            except Exception as exc:  # noqa: BLE001
                logger.error("Watchdog poll error: %s", exc)
                if self._controller is not None:
                    self._controller.block_ingestion(f"Watchdog error: {exc}")
                self.state = RuntimeState.ERROR
                self._last_error = f"Watchdog poll error: {exc}"
                self._termination_reason = f"WATCHDOG_ERROR: {exc}"
                self._shutdown_event.set()
                break

            # Poll every 5 seconds, respecting shutdown
            try:
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=5.0)
            except TimeoutError:
                continue

    async def _prewarm_feature_buffer(self) -> None:
        """Causally pre-warm feature buffer with authentic historical candles.

        Ensures model inference pipeline is ready to process the first live candle
        without waiting 21+ bars or injecting synthetic data.
        """
        if self._controller is None:
            return

        lookback = 30
        candles: list[Candle] = []

        # 1. First attempt: fetch recent completed candles directly from broker
        if self.client is not None and not self.config.dev_mock:
            try:
                result = await self.client.get_candles(
                    self.config.symbol,
                    size=CandleSize(self.config.candle_size_seconds),
                    count=lookback,
                )
                if result.candles:
                    candles = list(result.candles)
                    logger.info("Retrieved %d authentic warm-up candles from broker", len(candles))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Broker candle warm-up fetch failed: %s; trying local storage", exc)

        # 2. Second attempt: load from authentic local catalog if available
        if not candles:
            try:
                collector = HistoricalDataCollector()
                stored = collector.load_dataset(self.config.symbol, self.config.candle_size_seconds)
                if stored:
                    candles = list(stored[-lookback:])
                    logger.info(
                        "Loaded %d authentic warm-up candles from local dataset", len(candles)
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Local dataset warm-up failed: %s", exc)

        if candles:
            warm_count = self._controller.warm_up(candles)
            buf_status = self._controller.engine.feature_buffer.status.value
            logger.info(
                "Feature buffer pre-warmed with %d candles (status=%s)",
                warm_count,
                buf_status,
            )
        else:
            logger.info("No historical warm-up candles available; buffer will warm up live")

    async def _run_live_observation_loop(self) -> None:
        """Ingest live completed market candles from authorized read-only broker feed."""
        if self._controller is None:
            return

        adapter = self._controller.observation_adapter
        adapter.assert_mode_permission()

        # Start interactive session if not already authenticated
        if self.auth_manager.session is None or not self.auth_manager.session.is_active:
            # Explicitly diagnose expired session via public validity check
            is_valid, session_diag = self.auth_manager.check_session_validity()
            if not is_valid and session_diag and "expired" in session_diag.lower():
                auth_err = (
                    "Authenticated session expired (TTL exceeded). Re-authentication required."
                )
                self.state = RuntimeState.ERROR
                self._last_error = auth_err
                self._termination_reason = f"AUTH_FAILED: {auth_err}"
                if self._controller is not None:
                    self._controller.fail(
                        auth_err, snapshot_overrides=self._runtime_snapshot_overrides()
                    )
                self._shutdown_event.set()
                raise RuntimeError(f"Authentication failed: {auth_err}")

            auth_ok = await self.start_interactive_session()
            if (
                not auth_ok
                or self.auth_manager.session is None
                or not self.auth_manager.session.is_active
            ):
                auth_err = (
                    self._last_error
                    or self.auth_manager.last_error
                    or "Authentication failed: no active session established."
                )
                self.state = RuntimeState.ERROR
                self._last_error = auth_err
                self._termination_reason = f"AUTH_FAILED: {auth_err}"
                if self._controller is not None:
                    self._controller.fail(
                        auth_err, snapshot_overrides=self._runtime_snapshot_overrides()
                    )
                self._shutdown_event.set()
                raise RuntimeError(f"Authentication failed: {auth_err}")

        session = self.auth_manager.session
        if session is None or not session.is_active:
            auth_err = self._last_error or "No active session available for live observation."
            self.state = RuntimeState.ERROR
            self._last_error = auth_err
            self._termination_reason = f"AUTH_FAILED: {auth_err}"
            if self._controller is not None:
                self._controller.fail(
                    auth_err, snapshot_overrides=self._runtime_snapshot_overrides()
                )
            self._shutdown_event.set()
            raise RuntimeError(f"Authentication failed: {auth_err}")

        if self.client is None:
            # Initialize read-only client using active authenticated session
            self.client = AsyncIQOption(
                ssid=session.ssid,
                offline=self.config.dev_mock,
            )

        self.client.assert_read_only()
        await self.client.connect()

        # Pre-warm feature buffer causally with authentic completed candles
        await self._prewarm_feature_buffer()

        # Schedule the independent watchdog task for feed health monitoring
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

        # Bounded startup grace period supervised by an independent deadline task.
        # The deadline fires regardless of candle arrival; once the first valid candle
        # is accepted the task is cancelled so healthy subsequent candles are not rejected.
        self._startup_grace_task = asyncio.create_task(self._startup_grace_period_timeout())

        # Independent max_runtime_seconds deadline task that fires regardless of candle arrival.
        # This ensures a silent WebSocket stream still triggers a timeout and halts execution.
        self._max_runtime_task = asyncio.create_task(self._max_runtime_seconds_timeout())

        try:
            async for raw_candle in self.client.stream_candles(
                self.config.symbol,
                size=CandleSize(self.config.candle_size_seconds),
            ):
                if self._shutdown_event.is_set():
                    break

                await self._pause_event.wait()

                accepted_before = adapter.accepted_count
                # Decision wall-clock is explicit and independent from the
                # candle boundary that defines the simulated contract.
                self._controller.process_candle(
                    raw_candle, now_ts=time.time(), persist_snapshot=False
                )

                # A continuity gap is a completed-candle recovery event, not a
                # transport event. It must run even while a stale-feed latch or
                # PAPER decision gate is active; otherwise the latch can never
                # be resolved by verified data.
                validation = adapter.last_validation
                if (
                    validation is not None
                    and validation.verdict is StreamValidationVerdict.GAP_DISCONTINUITY
                    and validation.candle_from_ts == raw_candle.from_ts
                    and validation.candle_to_ts == raw_candle.to_ts
                ):
                    await self._recover_completed_candle_gap(
                        raw_candle, validation, observed_at_ts=time.time()
                    )
                    continue

                accepted_now = adapter.accepted_count
                if accepted_now <= accepted_before:
                    # Forming-only or rejected frames never refresh candle health.
                    continue

                # Only a genuinely accepted completed candle cancels the grace
                # period and can clear a latched stale-feed block.
                if not self._first_candle_received:
                    self._first_candle_received = True
                    if self._startup_grace_task is not None:
                        self._startup_grace_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await self._startup_grace_task

                # PAPER permission follows the completed-candle recovery lifecycle,
                # never a successful reconnect by itself.
                await self._after_accepted_completed_candle()
                self._publish_runtime_snapshot()
        finally:
            # Cancel the grace-period supervision task first
            if self._startup_grace_task is not None:
                self._startup_grace_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._startup_grace_task
            # Cancel the max_runtime task, then the watchdog task, then close the client
            if self._max_runtime_task is not None:
                self._max_runtime_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._max_runtime_task
            if self._watchdog_task is not None:
                self._watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._watchdog_task
            if self.client is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self.client.close(), timeout=5.0)

    async def _max_runtime_seconds_timeout(self) -> None:
        """Fire state transition if the overall runtime exceeds max_runtime_seconds.

        Runs independently of the candle ingestion loop so the deadline can expire
        even when the stream is silent.
        """
        try:
            if self.config.max_runtime_seconds is None or self.config.max_runtime_seconds <= 0:
                return
            await asyncio.sleep(self.config.max_runtime_seconds)
            if not self._shutdown_event.is_set():
                logger.info(
                    "Max observation runtime deadline (%.1fs) elapsed. Halting.",
                    self.config.max_runtime_seconds,
                )
                self._termination_reason = (
                    f"MAX_RUNTIME_REACHED: {self.config.max_runtime_seconds:.1f}s deadline elapsed"
                )
                if not self._first_candle_received:
                    self.state = RuntimeState.ERROR
                    self._last_error = "Max observation runtime exceeded; no valid candle received"
                    if self._controller is not None:
                        self._controller.emergency_stop(
                            reason="Max observation runtime exceeded",
                            snapshot_overrides=self._runtime_snapshot_overrides(),
                        )
                else:
                    self.state = RuntimeState.STOPPING
                self._shutdown_event.set()
        except asyncio.CancelledError:
            pass

    async def _startup_grace_period_timeout(self) -> None:
        """Fire ERROR state if no valid candle arrives before the startup grace deadline.

        This task runs independently of the candle ingestion loop, so the timeout
        can expire even when the stream is silent (no candles received).
        """
        try:
            await asyncio.sleep(self.config.startup_grace_seconds)
            if not self._first_candle_received and not self._shutdown_event.is_set():
                logger.error("Startup grace period exceeded; no valid candle received. Halting.")
                self.state = RuntimeState.ERROR
                self._last_error = "Startup grace period exceeded; no valid candle received"
                self._termination_reason = (
                    "STARTUP_GRACE_EXCEEDED: No valid candle received within deadline"
                )
                if self._controller is not None:
                    self._controller.emergency_stop(
                        reason="Startup grace period exceeded",
                        snapshot_overrides=self._runtime_snapshot_overrides(),
                    )
                self._shutdown_event.set()
        except asyncio.CancelledError:
            pass

    async def _cleanup(self) -> None:
        """Orderly shutdown of controller, sessions, and persistence."""
        logger.info("Commencing clean runtime shutdown...")

        # Guard: preserve ERROR state through all cleanup paths.
        error_present = self.state == RuntimeState.ERROR
        if self._final_access_status is None:
            self._final_access_status = self._current_access_status()

        if not self._termination_reason:
            if error_present:
                self._termination_reason = f"ERROR: {self._last_error or 'Runtime error occurred'}"
            elif self.config.mode == BotMode.OFFLINE_REPLAY:
                self._termination_reason = "CLEAN_SHUTDOWN: Replay completed all candles"
            else:
                self._termination_reason = "CLEAN_SHUTDOWN: Normal session completion"

        if self._controller is not None:
            if error_present:
                self._controller.fail(
                    self._last_error or "Runtime error occurred",
                    termination_reason=self._termination_reason,
                    snapshot_overrides=self._runtime_snapshot_overrides(),
                )
            else:
                self._controller.stop(
                    reason=self._termination_reason,
                    snapshot_overrides=self._runtime_snapshot_overrides(),
                )
            self._final_snapshot = (
                self.get_status_snapshot()
                or self._controller.get_status_snapshot(
                    last_error=self._last_error,
                    termination_reason=self._termination_reason,
                )
            )
            snapshot = self._final_snapshot

            # Save post-session report and prediction journal
            session_id = self._session_id or f"session_{int(time.time())}"
            summary_path = self.sessions_dir / f"{session_id}_summary.json"
            journal_path = self.sessions_dir / f"{session_id}_journal.jsonl"

            # Atomically sync full journal with resolved outcomes to disk
            self._controller.session.journal.save_jsonl(journal_path)

            # Compute comprehensive performance diagnostics summary
            settled_count = len(self._controller.session.settled_orders)
            sim_pnl = self._controller.engine.portfolio.total_pnl
            journal_summary = self._controller.session.journal.build_summary(
                settled_trades_count=settled_count,
                simulated_pnl=sim_pnl,
            )

            all_session_orders = (
                self._controller.session.settled_orders + self._controller.session.open_orders
            )
            summary_data = {
                "session_id": session_id,
                "closed_at_utc": datetime.now(UTC).isoformat(),
                "mode": self.config.mode.value,
                "symbol": self.config.symbol,
                "termination_reason": self._termination_reason,
                "snapshot": snapshot.to_dict(),
                "model_identity": {
                    "bundle_path": (
                        self._controller.model_bundle.bundle_path
                        if self._controller.model_bundle is not None
                        else None
                    ),
                    "manifest_sha256": (
                        self._controller.model_bundle.manifest_sha256 or None
                        if self._controller.model_bundle is not None
                        else None
                    ),
                },
                "outstanding_open_exposure": max(
                    self._controller.engine.state_machine.total_open_exposure,
                    self._controller.engine.portfolio.reserved_open_stake,
                ),
                "reserved_open_stake": self._controller.engine.portfolio.reserved_open_stake,
                "trades": [
                    {
                        "order_id": o.order_id,
                        "side": o.side.value,
                        "stake": o.stake,
                        "entry_price": o.entry_price,
                        "entry_ts": o.entry_ts,
                        "expiry_ts": o.expiry_ts,
                        "state": o.state.value,
                        "simulated_pnl": o.simulated_pnl,
                        "decision_ts": o.metadata.get("decision_ts"),
                        "simulated_entry_ts": o.metadata.get("simulated_entry_ts"),
                        "target_candle_to_ts": o.metadata.get("target_candle_to_ts"),
                        "contract_timing_kind": o.metadata.get("contract_timing_kind"),
                        "entry_price_source": o.metadata.get("entry_price_source"),
                        "settlement_status": o.metadata.get("settlement_status"),
                        "settlement_candle_to_ts": o.metadata.get("settlement_candle_to_ts"),
                        "settlement_observation_ts": o.metadata.get("settlement_observation_ts"),
                        "settlement_price": o.metadata.get("settlement_price"),
                        "settlement_price_source": o.metadata.get("settlement_price_source"),
                        "settlement_outcome": o.metadata.get("settlement_outcome"),
                        "timing_deviation_seconds": o.metadata.get("timing_deviation_seconds"),
                        "unresolved_settlement_detail": o.metadata.get(
                            "unresolved_settlement_detail"
                        ),
                        "payout_assumption": o.metadata.get("payout_assumption"),
                        "broker_quote_claimed": o.metadata.get("broker_quote_claimed", False),
                    }
                    for o in all_session_orders
                ],
                "prediction_journal": {
                    "journal_file": str(journal_path.name),
                    "journal_path": str(journal_path),
                    "summary": journal_summary.to_dict(),
                },
                "performance_diagnostics": journal_summary.to_dict(),
                "total_predictions": journal_summary.total_predictions,
                "direction_counts": journal_summary.direction_counts,
                "hold_reasons": journal_summary.hold_reasons,
                "probability_distribution": journal_summary.probability_distribution,
                "confidence_statistics": journal_summary.confidence_statistics,
                "uncertainty_statistics": journal_summary.uncertainty_statistics,
                "accuracy_metrics": journal_summary.accuracy_metrics,
                "paper_trade_metrics": journal_summary.paper_trade_metrics,
                "zero_trades_reasons": journal_summary.zero_trades_reasons,
            }
            atomic_write_json(summary_path, summary_data)
            self.final_report_path = summary_path
            self.final_journal_path = journal_path

            # Keep the "latest" pointers on the terminal session. Failure paths do not
            # call controller.stop(), so without this explicit write they keep pointing
            # at an older clean replay session and mislead the operator.
            latest_session = self._controller.session.to_dict()
            latest_session.update({
                "state": snapshot.state,
                "mode": snapshot.mode,
                "termination_reason": self._termination_reason,
                "last_error": self._last_error,
                "final_report_path": str(summary_path),
                "final_journal_path": str(journal_path),
            })
            latest_snapshot = snapshot.to_dict()
            latest_snapshot.update({
                "final_report_path": str(summary_path),
                "final_journal_path": str(journal_path),
            })
            write_latest_pair(
                self.sessions_dir,
                session_payload=latest_session,
                snapshot_payload=latest_snapshot,
                session_id=session_id,
                started_at_ts=self._controller.session.started_at_ts,
            )
            logger.info("Session telemetry persisted to %s", summary_path)
            logger.info("Prediction journal persisted to %s", journal_path)

        # Cancel the watchdog task first
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog_task

        # Bounded close of client
        if self.client is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.client.close(), timeout=5.0)

        # Clear in-memory session on full stop (bounded)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.auth_manager.logout(), timeout=5.0)

        if self.desktop_shadow_recorder is not None:
            with contextlib.suppress(Exception):
                self.desktop_shadow_recorder.close()
        if self.desktop_observation_service is not None and self._owns_desktop_observation_service:
            with contextlib.suppress(Exception):
                self.desktop_observation_service.stop()

        if error_present:
            self.state = RuntimeState.ERROR
        else:
            self.state = RuntimeState.STOPPED

        logger.info("Runtime shutdown complete. Active session cleared.")

    @staticmethod
    def _normalize_practice_wallet_authority(session: Any | None) -> str:
        raw_status = str(
            getattr(session, "practice_verification_status", None) or "UNKNOWN"
        ).upper()
        if "CONFLICT" in raw_status:
            return "CONFLICTING"
        if bool(getattr(session, "is_practice_verified", False)):
            return "VERIFIED_ACTIVE_PRACTICE"
        if raw_status and raw_status != "UNKNOWN":
            return raw_status
        server_type = str(getattr(session, "server_account_type", "UNKNOWN") or "UNKNOWN").upper()
        return server_type if server_type in {"REAL", "PRACTICE", "UNKNOWN"} else "UNKNOWN"

    def _current_access_status(self) -> dict[str, str]:
        """Report independent access gates without exposing credentials or tokens."""
        auth_status = self.auth_manager.state_machine.current_state.value
        session = self.auth_manager.session
        if auth_status == AuthStatus.CONNECTED_READ_ONLY.value:
            read_only_permission = "GRANTED"
        elif auth_status in {
            AuthStatus.AUTHENTICATED.value,
            AuthStatus.RECONNECTING.value,
        }:
            read_only_permission = "PENDING"
        else:
            read_only_permission = "NOT_GRANTED"
        return {
            "authentication_status": auth_status,
            "read_only_market_permission": read_only_permission,
            "practice_wallet_authority": self._normalize_practice_wallet_authority(session),
            "local_paper_execution": "LOCAL_PAPER_ONLY",
            "genuine_broker_execution": "DISABLED",
        }

    def get_status_snapshot(self) -> BotStatusSnapshot | None:
        if self._controller is not None:
            now = time.time()
            rem = (
                max(0.0, self.config.max_runtime_seconds - (now - self._started_at))
                if self.config.max_runtime_seconds and self._started_at
                else None
            )
            last_msg_iso = None
            conn_status = "idle"
            reconnect_attempts = getattr(self.client, "reconnect_attempts", 0) if self.client else 0
            reconnect_attempts_total = (
                getattr(self.client, "reconnect_attempts_total", 0) if self.client else 0
            )
            reconnect_requests_total = (
                getattr(self.client, "reconnect_requests_total", 0) if self.client else 0
            )
            reconnect_noops_total = (
                getattr(self.client, "reconnect_noops_total", 0) if self.client else 0
            )
            reconnect_exhaustions_total = (
                getattr(self.client, "reconnect_exhaustions_total", 0) if self.client else 0
            )
            last_reconnect_result = (
                getattr(self.client, "last_reconnect_result", "none") if self.client else "none"
            )
            last_reconnect_reason = (
                getattr(self.client, "last_reconnect_reason", None) if self.client else None
            )
            if self.client is not None:
                conn_status = self.client.state.value
                last_msg_at = self.client.last_message_at
                if last_msg_at is not None:
                    elapsed = time.monotonic() - last_msg_at
                    last_msg_iso = datetime.fromtimestamp(now - elapsed, tz=UTC).isoformat()
                    self._last_message_time = last_msg_iso
            if last_msg_iso is None and self._last_message_time is not None:
                last_msg_iso = self._last_message_time
            access_status: dict[str, Any] = dict(
                self._final_access_status or self._current_access_status()
            )
            return self._controller.get_status_snapshot(
                termination_reason=self._termination_reason,
                time_remaining_seconds=rem,
                connection_status=conn_status,
                reconnection_attempts=reconnect_attempts,
                reconnect_attempts_total=reconnect_attempts_total,
                reconnect_requests_total=reconnect_requests_total,
                reconnect_noops_total=reconnect_noops_total,
                reconnect_exhaustions_total=reconnect_exhaustions_total,
                last_reconnect_result=last_reconnect_result,
                last_reconnect_reason=last_reconnect_reason,
                last_message_time=last_msg_iso,
                last_error=self._last_error,
                **access_status,
                **self._candle_recovery.as_dict(),
            )
        return self._final_snapshot
