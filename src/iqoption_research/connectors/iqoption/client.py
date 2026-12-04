"""High-level read-only IQ Option client facade.

Phase 1 contract:
- account profile and balance discovery
- explicit, honest PRACTICE verification (never guessed, never switched)
- historical and streaming EUR/USD candles
- connection monitoring and graceful shutdown
- NO trade placement, closing, or balance switching methods
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from iqoption_research.config.settings import Settings
from iqoption_research.connectors.iqoption.exceptions import (
    AccountDataMissingError,
    ConnectionError,
    InvalidCandleError,
    LoginError,
    OfflineModeError,
    ReconnectExhaustedError,
    TradingNotAllowedError,
)
from iqoption_research.connectors.iqoption.http_auth import (
    DEFAULT_LOGIN_URL,
    async_login,
    async_logout,
)
from iqoption_research.connectors.iqoption.protocol import (
    MSG_CANDLES,
    MSG_SUBSCRIBE,
    MSG_UNSUBSCRIBE,
    build_candle_subscription_frame,
    build_get_candles_frame,
    parse_candle_generated,
    parse_candles_response,
)
from iqoption_research.connectors.iqoption.ws_client import (
    DEFAULT_WSS_URL,
    ConnectFactory,
    IQOptionWebSocketClient,
    ReconnectTelemetry,
)
from iqoption_research.market_data.candles import normalize_candle, normalize_candles
from iqoption_research.market_data.fetch import CandleFetchResult, summarize_candle_response
from iqoption_research.market_data.symbols import (
    normalize_symbol,
    resolve_active_id,
)
from iqoption_research.market_data.validation import assess_data_quality
from iqoption_research.models.account import (
    AccountStatus,
    Balance,
    PracticeStatus,
    PracticeVerification,
)
from iqoption_research.models.clock import (
    BrokerClockDiagnostics,
    BrokerClockSyncStatus,
)
from iqoption_research.models.connection import (
    ConnectionConfig,
    ConnectionState,
    DisconnectReason,
)
from iqoption_research.models.market import Candle, CandleSize
from iqoption_research.monitoring.diagnostics import ProtocolDiagnostics
from iqoption_research.monitoring.status import ConnectionMonitor
from iqoption_research.security import validate_https_endpoint, validate_wss_endpoint
from iqoption_research.security.credentials import Credentials

logger = logging.getLogger(__name__)

# Names that must never appear on the read-only facade. Used by the
# fail-closed read-only guard below.
FORBIDDEN_TRADING_ATTRIBUTES: frozenset[str] = frozenset({
    "buy",
    "sell",
    "order",
    "place_order",
    "place_trade",
    "open_position",
    "close_position",
    "close_trade",
    "trade",
    "execute_order",
    "execute_trade",
    "buy_digital_spot",
    "close_digital_option",
    "buy_forex_market",
    "close_margin_position",
    "change_balance",
    "switch_balance",
})


class AsyncIQOption:
    """Read-only asynchronous IQ Option connector.

    Example (explicit, manual, real connection — never automatic)::

        creds = get_credentials()
        async with AsyncIQOption(creds, offline=False) as client:
            status = await client.get_account_status()
            result = await client.get_candles("EURUSD", 60, 100)
    """

    def __init__(
        self,
        credentials: Credentials | None = None,
        *,
        ssid: str | None = None,
        config: ConnectionConfig | None = None,
        settings: Settings | None = None,
        offline: bool | None = None,
        login_url: str = DEFAULT_LOGIN_URL,
        wss_url: str = DEFAULT_WSS_URL,
        diagnostics: bool | None = None,
        connect_factory: ConnectFactory | None = None,
        timing_recorder: Any | None = None,
    ) -> None:
        self.assert_read_only()

        self._settings = settings or Settings()
        self._config = config or ConnectionConfig()
        self._offline = self._settings.offline if offline is None else offline
        self._login_url = login_url
        self._wss_url = wss_url
        self._connect_factory = connect_factory
        self._timing_recorder = timing_recorder

        is_diag = (
            diagnostics
            if diagnostics is not None
            else (self._settings.diagnostics or self._config.diagnostics)
        )
        self._diagnostics = ProtocolDiagnostics(enabled=is_diag)

        validate_https_endpoint(self._login_url)
        validate_wss_endpoint(self._wss_url)

        # Credentials are held only until the first successful login.
        self._credentials = credentials
        self._ssid: str | None = ssid
        self._ws: IQOptionWebSocketClient | None = None

        self._request_counter = itertools.count(1)
        self.monitor = ConnectionMonitor()
        self._started_at = time.monotonic()
        self._closed = False
        self._last_message_at: float | None = None
        # Cumulative across transport replacements for this client instance.
        self._reconnect_telemetry = ReconnectTelemetry()
        self._malformed_stream_counts: dict[int, int] = {}
        self._last_malformed_stream_reason: dict[int, str] = {}

    # ----- read-only guard -----

    @classmethod
    def assert_read_only(cls) -> None:
        """Fail closed if any trading-capable attribute was added.

        Raises:
            TradingNotAllowedError: If a forbidden attribute exists.
        """
        for name in dir(cls):
            if name.lower() in FORBIDDEN_TRADING_ATTRIBUTES:
                raise TradingNotAllowedError(
                    f"Read-only client exposes forbidden trading attribute {name!r}"
                )

    # ----- properties -----

    @property
    def diagnostics(self) -> ProtocolDiagnostics:
        """Safe metadata-only protocol diagnostics recorder."""
        return self._diagnostics

    @property
    def timing_recorder(self) -> Any | None:
        """Instrumented timing recorder, if configured."""
        return self._timing_recorder

    @property
    def state(self) -> ConnectionState:
        if self._ws is not None:
            return self._ws.state
        return self.monitor.state

    @property
    def offline(self) -> bool:
        return self._offline

    @property
    def reconnect_attempts(self) -> int:
        return self._ws.reconnect_attempts if self._ws is not None else 0

    @property
    def reconnect_requests_total(self) -> int:
        return self._reconnect_telemetry.requests_total

    @property
    def reconnect_noops_total(self) -> int:
        return self._reconnect_telemetry.noops_total

    @property
    def reconnect_attempts_total(self) -> int:
        return self._reconnect_telemetry.attempts_total

    @property
    def reconnect_exhaustions_total(self) -> int:
        return self._reconnect_telemetry.exhaustions_total

    @property
    def last_reconnect_result(self) -> str:
        return self._reconnect_telemetry.last_result

    @property
    def last_reconnect_reason(self) -> str | None:
        return self._reconnect_telemetry.last_reason

    @property
    def reconnect_telemetry(self) -> dict[str, Any]:
        """Sanitized cumulative reconnect and completed-frame accounting."""
        return self._reconnect_telemetry.as_dict()

    @property
    def last_message_at(self) -> float | None:
        if self._ws is not None and self._ws.last_message_at is not None:
            return self._ws.last_message_at
        return self._last_message_at

    @property
    def is_closed(self) -> bool:
        return self._closed or (self._ws is not None and self._ws.is_closed)

    @property
    def is_ready(self) -> bool:
        return self._ws is not None and self._ws.is_ready

    @property
    def is_failed(self) -> bool:
        if self._ws is not None:
            return self._ws.is_failed
        return self.monitor.state == ConnectionState.FAILED

    @property
    def is_authenticated(self) -> bool:
        return self._ws is not None and self._ws.is_authenticated

    @property
    def is_practice_verified(self) -> bool:
        """True only if active balance is verified as PRACTICE (type 4)."""
        return self._ws is not None and self._ws.is_practice_verified

    @property
    def is_server_time_fresh(self) -> bool:
        """True if the broker server clock reference was verified via timeSync within 120s."""
        if self._ws is None:
            return False
        return bool(getattr(self._ws, "is_server_time_fresh", True))

    @property
    def clock_diagnostics(self) -> BrokerClockDiagnostics:
        """Sanitized broker clock diagnostics."""
        if self._ws is None:
            return BrokerClockDiagnostics(
                status=BrokerClockSyncStatus.NEVER_SYNCHRONIZED,
                is_fresh=False,
                age_seconds=None,
                server_time_ns=None,
                last_synced_mono_ns=None,
                skew_ms=None,
                total_uncertainty_ms=None,
                step_detected=False,
            )
        return self._ws.clock_diagnostics

    async def wait_for_server_time_sync(self, timeout: float = 10.0) -> bool:
        """Passively wait for broker server timeSync frame without sending any frame."""
        if self._ws is None:
            return False
        return await self._ws.wait_for_server_time_sync(timeout)

    @property
    def request_timeout(self) -> float:
        """Configured request timeout in seconds."""
        return self._config.request_timeout

    @property
    def ws(self) -> IQOptionWebSocketClient | None:
        """Low-level transport (read-only). Intended for diagnostics."""
        return self._ws

    # ----- lifecycle -----

    async def connect(self, *, raise_if_incomplete: bool = True) -> None:
        """Authenticate over HTTPS, then connect and authenticate the socket.

        Lifecycle transitions:
            DISCONNECTED -> CONNECTING (HTTPS login)
            CONNECTING -> AUTHENTICATING (WebSocket handshake & authenticate)
            AUTHENTICATING -> AUTHENTICATED (WebSocket auth success)
            AUTHENTICATED -> READY (Only after profile & balances received)

        Raises:
            OfflineModeError: If offline-only mode is enabled.
            LoginError: If HTTPS or WebSocket authentication fails.
            AccountDataMissingError: If authenticated but profile/balances are missing.
            ConnectionError: On transport failure.
        """
        if self._offline:
            raise OfflineModeError(
                "Offline-only mode is enabled (IQOPTION_OFFLINE=true). "
                "No network I/O was attempted."
            )
        if self._closed:
            raise ConnectionError("Client has been closed")
        if self._ws is not None and self._ws.is_ready:
            return
        if self._ssid is None:
            if self._credentials is None:
                raise LoginError("No credentials or session SSID available; create a new client")

            self.monitor.transition(ConnectionState.CONNECTING, reason="login")

            try:
                ssid = await async_login(
                    self._credentials,
                    login_url=self._login_url,
                    config=self._config,
                )
            except Exception as exc:
                self.monitor.transition(ConnectionState.FAILED, reason="login_failed")
                self.monitor.record_error(str(exc))
                raise

            self._ssid = ssid
        else:
            ssid = self._ssid
            if self.monitor.state == ConnectionState.DISCONNECTED:
                self.monitor.transition(ConnectionState.CONNECTING, reason="session_reuse")

        ws = IQOptionWebSocketClient(
            ssid,
            wss_url=self._wss_url,
            config=self._config,
            connect_factory=self._connect_factory,
            monitor=self.monitor,
            diagnostics=self._diagnostics,
            timing_recorder=self._timing_recorder,
            reconnect_telemetry=self._reconnect_telemetry,
        )
        self._ws = ws

        try:
            await ws.connect()
        except Exception as exc:
            with contextlib.suppress(Exception):
                await ws.close()
            self._ws = None
            if self.monitor.state != ConnectionState.FAILED:
                with contextlib.suppress(ValueError):
                    self.monitor.transition(ConnectionState.FAILED, reason="ws_failed")
            self.monitor.record_error(str(exc))
            # Session cleanup: HTTP login succeeded but WebSocket connection/auth failed.
            if self._ssid is not None and not self._offline:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        async_logout(self._ssid, config=self._config),
                        timeout=self._config.connect_timeout,
                    )
            self._ssid = None
            raise

        self._credentials = None

        if ws.is_ready:
            logger.info("WebSocket connected and fully ready (account verified)")
        else:
            logger.warning(
                "WebSocket authenticated, but required account data is incomplete; "
                "client state remains AUTHENTICATED (not READY)."
            )
            if raise_if_incomplete:
                raise AccountDataMissingError(
                    "WebSocket authenticated, but required account data was missing or timed out "
                    f"(profile={'present' if ws.profile else 'missing'}, "
                    f"balances={len(ws.balances)}). Connection state is AUTHENTICATED (not READY)."
                )

    async def request_reconnect(self, reason: DisconnectReason = DisconnectReason.TIMEOUT) -> bool:
        """Reuse the transport's bounded reconnect policy for stale-feed recovery.

        A ``False`` return is an accurately recorded no-op, never a claim that
        recovery succeeded. No wallet, order, or account evidence is touched.
        """
        tel = self._reconnect_telemetry
        ws = self._ws
        if (
            ws is None
            or ws.is_closed
            or ws.state
            in {
                ConnectionState.RECONNECTING,
                ConnectionState.FAILED,
            }
        ):
            # The transport increments ``requests_total`` for every real cycle it
            # starts. The facade must count only the no-ops it handles itself so
            # one operator request is never recorded twice.
            tel.requests_total += 1
            tel.noops_total += 1
            tel.last_result = "noop"
            tel.last_reason = reason.value
            return False
        return await ws.request_reconnect(reason)

    async def close(self, reason: DisconnectReason = DisconnectReason.USER_REQUESTED) -> None:
        """Gracefully close the socket and best-effort revoke the session."""
        if self._closed:
            return
        self._closed = True

        if self.monitor.state in (ConnectionState.AUTHENTICATED, ConnectionState.READY):
            with contextlib.suppress(ValueError):
                self.monitor.transition(ConnectionState.CLOSING, reason=reason)

        if self._ws is not None:
            if self._ws.last_message_at is not None:
                self._last_message_at = self._ws.last_message_at
            await self._ws.close(reason)
            self._ws = None

        if self._ssid is not None and not self._offline:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    async_logout(self._ssid, config=self._config),
                    timeout=self._config.connect_timeout,
                )
        self._ssid = None
        self._credentials = None

        if self.monitor.state != ConnectionState.DISCONNECTED:
            with contextlib.suppress(ValueError):
                self.monitor.transition(ConnectionState.DISCONNECTED, reason=reason)

    async def __aenter__(self) -> AsyncIQOption:
        await self.connect(raise_if_incomplete=not self._config.timing_market_data_only)
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    # ----- account -----

    def _require_ready(self) -> IQOptionWebSocketClient:
        if self._ws is None:
            raise ConnectionError("Not connected: call connect() first")
        if not self._ws.is_ready:
            raise AccountDataMissingError(
                "Connection is authenticated, but required account data is incomplete: "
                "profile and balances must both be received before market data calls."
            )
        return self._ws

    async def get_account_status(self) -> AccountStatus:
        """Fetch profile and balances and build an explicit account status.

        Keep observed wallet matches separate from the provenance used to
        classify selection. The legacy active_balance field has no authority.
        """
        ws = self._require_ready()
        profile = await ws.wait_for_profile(timeout=self._config.request_timeout)
        balances = await ws.wait_for_balances(timeout=self._config.request_timeout)

        active_id = ws.active_balance_id
        active_balance: Balance | None = None
        practice_balance: Balance | None = None
        real_balance: Balance | None = None
        for balance in balances:
            if active_id is not None and balance.id == active_id:
                active_balance = balance
            if balance.is_practice and practice_balance is None:
                practice_balance = balance
            if balance.is_real and real_balance is None:
                real_balance = balance

        return AccountStatus(
            profile=profile,
            balances=tuple(balances),
            active_balance=active_balance,
            practice_balance=practice_balance,
            real_balance=real_balance,
            indicators=ws.wallet_indicators,
            changed_wallet_type=ws.changed_wallet_type,
        )

    async def get_practice_verification(self) -> PracticeVerification:
        """Return an honest PRACTICE verification result."""
        status = await self.get_account_status()
        return status.practice_verification()

    # ----- market data -----

    def _measurement_socket(self) -> IQOptionWebSocketClient:
        ws = self._ws
        if (
            not self._config.timing_market_data_only
            or ws is None
            or not (ws.is_authenticated and ws.state.is_connected())
        ):
            raise ConnectionError("Authenticated market-data measurement connection required.")
        return ws

    def measurement_wallet_status(self) -> PracticeStatus:
        """Snapshot account evidence separately from read-only candle authorization."""
        return self._measurement_socket().wallet_classification

    async def get_candles(
        self,
        symbol: str,
        size: int | CandleSize,
        count: int,
        *,
        endtime: int | None = None,
    ) -> CandleFetchResult:
        """Fetch historical candles and validate them.

        Args:
            symbol: Supported instrument (Phase 1: EURUSD).
            size: Candle size in seconds.
            count: Number of candles (bounded by settings, max 1000).
            endtime: Unix seconds (UTC); defaults to the server clock.

        Raises:
            UnsupportedInstrumentError: Unknown symbol.
            ConnectionError: Not connected.
            ValueError: Invalid count/size/endtime.
        """
        ws = (
            self._measurement_socket()
            if self._config.timing_market_data_only
            else self._require_ready()
        )
        canonical = normalize_symbol(symbol)
        resolved_size = CandleSize(int(size))

        max_allowed = min(1000, self._settings.max_candles)
        if not 1 <= int(count) <= max_allowed:
            raise ValueError(f"count must be within 1..{max_allowed}")
        if endtime is None:
            server_ns = ws.server_time_ns
            endtime = server_ns // 1_000_000_000 if server_ns is not None else int(time.time())
        if endtime <= 0:
            raise ValueError("endtime must be a positive unix timestamp")

        active_id = resolve_active_id(canonical)
        request_id = f"candles-{next(self._request_counter)}"
        inner = build_get_candles_frame(active_id, resolved_size.value, endtime, int(count))

        response = await ws.send_and_wait(
            "sendMessage",
            inner,
            request_id=request_id,
            timeout=self._config.request_timeout,
        )
        t_request_completed_ns = time.perf_counter_ns()
        timing_meta = response.get("_correlated_timing", {}) if isinstance(response, dict) else {}
        correlated_recv_mono_ns = timing_meta.get("recv_mono_ns")
        correlated_parsed_mono_ns = timing_meta.get("parsed_mono_ns")

        evidence = summarize_candle_response(response, request_id, active_id)
        try:
            # Validate request correlation and envelope-level instrument context.
            if isinstance(response, dict):
                resp_req_id = response.get("request_id")
                if resp_req_id is not None and str(resp_req_id) != request_id:
                    raise InvalidCandleError(
                        f"Correlated request mismatch: expected {request_id}, got {resp_req_id}"
                    )
                msg_payload = response.get("msg")
                if isinstance(msg_payload, dict):
                    env_active_id = msg_payload.get("active_id")
                    if env_active_id is not None and int(env_active_id) != active_id:
                        raise InvalidCandleError(
                            f"Broker response envelope active_id {env_active_id} "
                            f"conflicts with requested active_id {active_id}"
                        )
            raw_candles = self._extract_candles(response)
        except InvalidCandleError as exc:
            exc.response_evidence = evidence
            raise
        server_time_ns = ws.server_time_ns or int(time.time() * 1_000_000_000)
        candles, errors = normalize_candles(
            raw_candles,
            symbol=canonical,
            active_id=active_id,
            size=resolved_size,
            provenance="historical",
            server_time_ns=server_time_ns,
        )
        quality = assess_data_quality(
            candles,
            expected_size=resolved_size,
            now_utc=datetime.now(UTC),
            expected_instrument=canonical,
            is_historical=True,
        )
        if self._timing_recorder is not None:
            t_validated = time.perf_counter_ns()
            self._timing_recorder.record_candle_validated(
                t_validated,
                len(candles),
                is_complete=bool(candles and candles[-1].is_complete),
                request_id=request_id,
            )
        return CandleFetchResult(
            symbol=canonical,
            size=resolved_size,
            candles=tuple(candles),
            errors=tuple(errors),
            quality=quality,
            fetched_at=datetime.now(UTC),
            raw_count=len(raw_candles),
            source="iqoption",
            completion_clock_ns=server_time_ns,
            response_evidence=evidence,
            recv_mono_ns=correlated_recv_mono_ns,
            parsed_mono_ns=correlated_parsed_mono_ns,
            request_completion_mono_ns=t_request_completed_ns,
            request_id=request_id,
            server_time_fresh=getattr(ws, "is_server_time_fresh", True),
            clock_diagnostics=getattr(ws, "clock_diagnostics", None),
        )

    @staticmethod
    def _extract_candles(response: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract raw candles from either 'candles' or nested response."""
        if not isinstance(response, dict):
            raise InvalidCandleError(
                f"Candles response must be a dict, got {type(response).__name__}"
            )

        name = response.get("name")
        if name == "error":
            raise InvalidCandleError("Broker returned error response for candles request")

        if name != MSG_CANDLES:
            raise InvalidCandleError("Unexpected response frame for candles request")

        parsed = parse_candles_response(response)
        if parsed is not None:
            return parsed

        raise InvalidCandleError("Unexpected response shape for candles request")

    async def stream_candles(
        self,
        symbol: str,
        size: int | CandleSize,
        *,
        idle_timeout: float | None = None,
    ) -> AsyncIterator[Candle]:
        """Yield validated streaming candles.

        Subscribes on entry and unsubscribes on exit/cancellation.
        """
        ws = self._require_ready()
        canonical = normalize_symbol(symbol)
        resolved_size = CandleSize(int(size))
        active_id = resolve_active_id(canonical)

        queue = ws.subscribe_candles(active_id, resolved_size.value)
        sub_frame = build_candle_subscription_frame(active_id, resolved_size.value)
        await ws.send(MSG_SUBSCRIBE, sub_frame)
        try:
            while True:
                if ws.is_failed or (
                    ws.is_closed and ws.fail_reason == DisconnectReason.RECONNECT_EXHAUSTED
                ):
                    raise ReconnectExhaustedError("WebSocket reconnect budget exhausted")
                if ws.is_closed:
                    raise ConnectionError("WebSocket connection closed")

                wait_step = min(idle_timeout, 1.0) if idle_timeout is not None else 1.0
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=wait_step)
                except TimeoutError as err:
                    if ws.is_failed or (
                        ws.is_closed and ws.fail_reason == DisconnectReason.RECONNECT_EXHAUSTED
                    ):
                        raise ReconnectExhaustedError(
                            "WebSocket reconnect budget exhausted"
                        ) from err
                    if ws.is_closed:
                        raise ConnectionError("WebSocket connection closed") from err
                    if idle_timeout is not None and idle_timeout <= wait_step:
                        raise TimeoutError(
                            f"Stream candles idle timeout ({idle_timeout}s) exceeded"
                        ) from err
                    continue

                if isinstance(payload, Exception):
                    raise payload

                try:
                    message = {"name": "candle-generated", "msg": payload}
                    raw = parse_candle_generated(message)
                    if raw is None:
                        continue
                    candle = normalize_candle(
                        raw,
                        symbol=canonical,
                        active_id=active_id,
                        size=resolved_size,
                        provenance="streaming",
                        server_time_ns=ws.server_time_ns,
                    )
                except Exception as exc:  # noqa: BLE001 - skip bad frames only
                    sz_val = resolved_size.value
                    self._malformed_stream_counts[sz_val] = (
                        self._malformed_stream_counts.get(sz_val, 0) + 1
                    )
                    self._last_malformed_stream_reason[sz_val] = f"{type(exc).__name__}: {exc}"
                    logger.warning("Skipping malformed streaming candle: %s", type(exc).__name__)
                    self.monitor.record_error(str(exc))
                    continue
                yield candle
        finally:
            with contextlib.suppress(Exception):
                await ws.send(
                    MSG_UNSUBSCRIBE,
                    build_candle_subscription_frame(active_id, resolved_size.value),
                )
            ws.unsubscribe_candles(active_id, resolved_size.value)

    def stream_candle_telemetry(self) -> dict[str, Any]:
        """Return sanitized stream malformed-frame and queue-drop telemetry."""
        q_stats = (
            self._ws.candle_queue_stats()
            if self._ws is not None and hasattr(self._ws, "candle_queue_stats")
            else {
                "dropped_by_stream": {},
                "total_dropped_frames": 0,
                "invalid_routing_frames": 0,
            }
        )
        return {
            "malformed_counts_by_tf": dict(self._malformed_stream_counts),
            "last_malformed_reason_by_tf": dict(self._last_malformed_stream_reason),
            "queue_stats": q_stats,
        }

    # ----- diagnostics (sanitized) -----

    def describe_connection(self) -> dict[str, object]:
        """Return sanitized connection diagnostics. Never includes secrets."""
        ws = self._ws
        health = self.monitor.health()
        payload: dict[str, object] = {
            "state": self.state.value,
            "offline_mode": self._offline,
            "endpoint": DEFAULT_WSS_URL,
            "authenticated": bool(ws and ws.is_authenticated),
            "ready": bool(ws and ws.is_ready),
            "practice_verified": bool(ws and ws.is_practice_verified),
            "trade_permission": "NEVER (Strictly Read-Only Research Architecture)",
            "reconnect_attempts": ws.reconnect_attempts if ws else 0,
            **self._reconnect_telemetry.as_dict(),
            "messages_received": ws.messages_rx if ws else health.messages_received,
            "messages_sent": ws.messages_tx if ws else health.messages_sent,
            "errors": health.errors,
            "uptime_seconds": health.uptime_seconds,
        }
        return payload

    def describe_account(self, status: AccountStatus) -> dict[str, object]:
        """Return sanitized account information with zero personal identifiers.

        Excludes user IDs, emails, country, full/partial balance IDs, and balance
        amounts from normal output to ensure privacy and security.
        """
        verification = status.practice_verification()
        return {
            "balances": [
                {
                    "type": b.type.name,
                    "currency": b.currency,
                    "is_active": b.is_active,
                }
                for b in status.balances
            ],
            "practice_verification": {
                "status": verification.status.value,
                "is_verified": verification.is_verified,
                "message": verification.message,
            },
            "warning": (
                "An authenticated session may retain REAL-account privileges "
                "even though this client only calls read-only methods."
            ),
        }

    async def discover_instruments(
        self,
        *,
        target_symbols: tuple[str, ...] = ("EURUSD", "GBPUSD", "USDJPY", "EURGBP"),
    ) -> dict[str, Any]:
        """Query broker initialization metadata in strict read-only mode.

        Never places orders, never switches balances, and never automatically
        registers unverified instruments.
        """
        from iqoption_research.market_data.instrument_discovery import (
            DiscoveryStatus,
            analyze_initialization_data_response,
        )

        self.assert_read_only()
        ws = self._ws
        if ws is None or not ws.is_authenticated:
            raise ConnectionError("Client must be connected and authenticated before discovery.")

        req_id = f"init-{next(self._request_counter)}"
        inner = {"name": "get-initialization-data", "version": "4.0", "body": {}}
        try:
            response = await ws.send_and_wait(
                "sendMessage",
                inner,
                request_id=req_id,
                timeout=self._config.request_timeout,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "discovered_at_utc": datetime.now(UTC).isoformat(),
                "status": DiscoveryStatus.REQUEST_FAILED.value,
                "target_symbols": list(target_symbols),
                "count": 0,
                "instruments": [],
                "diagnostics": {
                    "response_name": None,
                    "has_request_id": False,
                    "top_level_keys": [],
                    "msg_keys": [],
                    "category_actives_counts": {},
                    "total_actives_scanned": 0,
                    "sample_raw_names": [],
                    "rejection_reasons": {},
                    "broker_error": f"{type(exc).__name__}: {exc}",
                },
                "note": "Discovery request failed before a valid response was parsed.",
            }

        items, status, diagnostics = analyze_initialization_data_response(
            response, target_symbols=target_symbols
        )
        return {
            "discovered_at_utc": datetime.now(UTC).isoformat(),
            "status": status.value,
            "target_symbols": list(target_symbols),
            "count": len(items),
            "instruments": [item.to_dict() for item in items],
            "diagnostics": diagnostics,
            "note": (
                "Metadata only. Discovered instruments are NOT automatically registered "
                "and candle availability is NOT yet independently verified."
            ),
        }

    async def probe_candle_availability(
        self,
        *,
        symbol: str,
        active_id: int,
        endtime: int,
        size: int = 60,
        count: int = 20,
    ) -> dict[str, Any]:
        """Bounded read-only M1 availability probe for EURUSD (1) and discovered IDs (1861/1862/1865/1867)."""
        from iqoption_research.connectors.iqoption.protocol import (
            DIAGNOSTIC_PROBE_ACTIVE_IDS,
            DIAGNOSTIC_PROBE_MAX_COUNT,
        )
        from iqoption_research.market_data.instrument_discovery import summarize_probe_candles

        self.assert_read_only()
        ws = self._ws
        if ws is None or not ws.is_authenticated:
            raise ConnectionError("Client must be connected and authenticated before probing.")

        bounded_count = max(1, min(int(count), DIAGNOSTIC_PROBE_MAX_COUNT))
        if active_id not in DIAGNOSTIC_PROBE_ACTIVE_IDS or size != 60:
            return {
                "symbol": symbol,
                "active_id": int(active_id),
                "size": int(size),
                "status": "BLOCKED_ALLOWLIST",
                "candle_availability_verified": False,
                "reason": (
                    f"active_id={active_id} size={size} is outside bounded diagnostic probe scope "
                    f"(active_ids={DIAGNOSTIC_PROBE_ACTIVE_IDS}, size=60)."
                ),
            }

        req_id = f"probe-{next(self._request_counter)}"
        inner = build_get_candles_frame(int(active_id), 60, int(endtime), bounded_count)
        try:
            response = await ws.send_and_wait(
                "sendMessage",
                inner,
                request_id=req_id,
                timeout=self._config.request_timeout,
                diagnostic_probe=True,
            )
            msg_payload = response.get("msg") if isinstance(response, dict) else None
            env_active_id = (
                int(msg_payload["active_id"])
                if isinstance(msg_payload, dict) and msg_payload.get("active_id") is not None
                else None
            )
            raw_candles = self._extract_candles(response)
        except Exception as exc:  # noqa: BLE001
            return {
                "symbol": symbol,
                "active_id": int(active_id),
                "size": 60,
                "status": "PROBE_ERROR",
                "candle_availability_verified": False,
                "error": f"{type(exc).__name__}: {exc}",
                "raw_candles": [],
            }

        summary = summarize_probe_candles(
            raw_candles,
            requested_active_id=int(active_id),
            envelope_active_id=env_active_id,
        )
        return {
            "symbol": symbol,
            "active_id": int(active_id),
            "size": 60,
            "status": "VERIFIED_AVAILABLE" if raw_candles else "NO_CANDLES_RETURNED",
            "candle_availability_verified": bool(raw_candles),
            **summary,
            "raw_candles": list(raw_candles),
        }

    async def run_bounded_discovery_probes(
        self,
        *,
        r1_start_ts: int,
        r1_end_ts: int,
        count: int = 20,
    ) -> dict[str, Any]:
        """Run bounded M1 probes for EURUSD (1 vs 1861) and GBPUSD/USDJPY/EURGBP (1867/1865/1862)."""
        from iqoption_research.market_data.instrument_discovery import (
            DISCOVERED_REGULAR_PROBE_TARGETS,
            compare_probe_candle_series,
        )

        self.assert_read_only()
        bounded_count = max(1, min(int(count), 20))
        start_probe_end = int(r1_start_ts) + bounded_count * 60
        end_probe_end = int(r1_end_ts)

        ref_end = await self.probe_candle_availability(
            symbol="EURUSD_SPOT_REF", active_id=1, endtime=end_probe_end, count=bounded_count
        )
        op_end = await self.probe_candle_availability(
            symbol="EURUSD_OP", active_id=1861, endtime=end_probe_end, count=bounded_count
        )
        eur_comparison = compare_probe_candle_series(
            ref_end.get("raw_candles", []), op_end.get("raw_candles", [])
        )

        asset_probes: dict[str, dict[str, Any]] = {}
        for label, aid in DISCOVERED_REGULAR_PROBE_TARGETS.items():
            p_start = await self.probe_candle_availability(
                symbol=label, active_id=aid, endtime=start_probe_end, count=bounded_count
            )
            p_end = await self.probe_candle_availability(
                symbol=label, active_id=aid, endtime=end_probe_end, count=bounded_count
            )
            p_start_clean = {k: v for k, v in p_start.items() if k != "raw_candles"}
            p_end_clean = {k: v for k, v in p_end.items() if k != "raw_candles"}
            asset_probes[label] = {
                "active_id": aid,
                "r1_start_probe": p_start_clean,
                "r1_end_probe": p_end_clean,
            }

        ref_clean = {k: v for k, v in ref_end.items() if k != "raw_candles"}
        op_clean = {k: v for k, v in op_end.items() if k != "raw_candles"}
        return {
            "probed_at_utc": datetime.now(UTC).isoformat(),
            "r1_start_ts": int(r1_start_ts),
            "r1_end_ts": int(r1_end_ts),
            "count_per_request": bounded_count,
            "eurusd_reference_vs_op_1861": {
                "reference_id_1": ref_clean,
                "discovered_id_1861": op_clean,
                "comparison": eur_comparison,
            },
            "discovered_regular_assets": asset_probes,
            "note": (
                "Diagnostic probes only (<=20 M1 bars/request). Does not register instruments, "
                "enable bulk collection, or treat precision as verified pip_size."
            ),
        }
