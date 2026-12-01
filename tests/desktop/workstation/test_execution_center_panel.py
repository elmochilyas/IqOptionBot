"""Desktop UI tests for Execution Center inside Research Workstation V2 (Phase 50)."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk
from types import SimpleNamespace

import pytest

from iqoption_research.desktop import execution_center_panel as execution_center_module
from iqoption_research.desktop.app import Dashboard
from iqoption_research.desktop.continuous_paper import (
    CompatibleModelOption,
    ContinuousAccountOption,
    ContinuousPaperPreflight,
)
from iqoption_research.desktop.execution_center_panel import ExecutionCenterPanel
from iqoption_research.execution.models import OrderSide, ProductType
from iqoption_research.execution.offline_demo import OfflineExecutionDemoController

pytestmark = pytest.mark.desktop


@pytest.fixture(scope="module")
def tk_toplevel_factory() -> object:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter unavailable: {exc}")
    root.withdraw()

    def _make_window() -> tk.Toplevel:
        win = tk.Toplevel(root)
        win.withdraw()
        return win

    yield _make_window
    root.destroy()


def test_dashboard_registers_execution_center_tab(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    try:
        ec = dash.execution_center
        assert ec is not None
        assert "PERMANENTLY DISABLED" in ec.lbl_mode_paper["real_mode"].cget("text")
        assert len(ec.tree_matrix.get_children()) >= 10
        assert not ec.busy()
    finally:
        dash.close()


def test_execution_center_interactive_paper_workflow_and_export(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    # Rebind controller workspace strictly to tmp_path while pointing read-only at repo models
    dash.execution_center.controller.engine.close()
    dash.execution_center.controller = OfflineExecutionDemoController(
        repo_root,
        workspace_dir=tmp_path / "exec_center_ws",
    )
    ec: ExecutionCenterPanel = dash.execution_center
    try:
        ec.refresh_view()
        initial_balance_txt = ec.lbl_balance.cget("text")
        assert "$10,000.00" in initial_balance_txt

        # Inject Binary OTC, Digital, and Forex signals through UI handlers
        for prod, sym, side in (
            (ProductType.BINARY.value, "EURUSD_OTC", OrderSide.PUT.value),
            (ProductType.DIGITAL.value, "EURUSD", OrderSide.CALL.value),
            (ProductType.FOREX.value, "EURUSD", OrderSide.CALL.value),
        ):
            ec.var_product.set(prod)
            ec.var_symbol.set(sym)
            ec.var_side.set(side)
            ec.var_stake.set("20.0")
            ec.on_inject_signal()

        assert len(ec.tree_orders.get_children()) == 3
        first_row = ec.tree_orders.item(ec.tree_orders.get_children()[0], "values")
        assert first_row[9] == "NONE (PAPER)"

        # Advance candle -> settle Binary & check balance changes cleanly
        ec.on_advance_candle()
        ec.on_run_ai_replay()
        ec.on_run_full_suite()
        assert len(ec.tree_orders.get_children()) >= 8
        assert "PAPER" in ec.lbl_auth_status.cget("text") or "NONE" in ec.lbl_auth_status.cget(
            "text"
        )

        # Emergency stop blocks new manual injection until explicit reset
        ec.on_emergency_stop()
        assert "EMERGENCY STOP" in ec.lbl_action_status.cget("text")
        before_stop_count = len(ec.controller.engine.state_machine.all_orders)
        ec.on_inject_signal()
        assert len(ec.controller.engine.state_machine.all_orders) >= before_stop_count
        assert ec.controller.engine.rejected_orders

        ec.on_reset_stop()
        ec.on_restart_recovery()
        assert "Restart Recovered" in ec.lbl_action_status.cget("text")

        # Export offline evidence JSON cleanly
        export_path = tmp_path / "ui_evidence.json"
        exported = ec.controller.export_evidence_bundle(export_path)
        assert export_path.exists()
        raw = json.loads(export_path.read_text(encoding="utf-8"))
        assert raw["supervised_practice_readiness"]["real_execution_disabled"] is True
        assert exported["execution_engine_evidence"]["evidence_sha256"]
    finally:
        dash.close()


class _UiContinuousSession:
    def __init__(self) -> None:
        self.active = False
        self.start_count = 0
        self.stop_count = 0
        self.emergency_count = 0
        self.config: object | None = None

    @property
    def is_active(self) -> bool:
        return self.active

    def start(self, config: object, _token: object, *, preflight: object) -> None:
        self.start_count += 1
        self.config = config
        self.active = True

    def request_stop(self) -> None:
        self.stop_count += 1
        self.active = False

    def emergency_stop(self) -> None:
        self.emergency_count += 1
        self.active = False

    def latest_snapshot(self) -> object:
        return SimpleNamespace(
            to_dict=lambda: {
                "session_state": "RUNNING" if self.active else "IDLE",
                "session_active": self.active,
                "data_source": "live_observation" if self.active else "none",
                "simulation": "PAPER_ONLY",
                "real_order_execution": "DISABLED",
                "virtual_balance": 10000.0,
                "call_signals_count": 0,
                "put_signals_count": 0,
                "skip_signals_count": 0,
                "risk_rejections_count": 0,
                "feature_buffer_status": "warming_up",
                "feature_buffer_size": 3,
                "desktop_shadow": {"status": "DISABLED"},
            }
        )


class _DeferredStopContinuousSession(_UiContinuousSession):
    """Fake worker that remains busy until the final report is published."""

    def request_stop(self) -> None:
        self.stop_count += 1

    def finish(self) -> None:
        self.active = False


def _ready_continuous_preflight(tmp_path: Path) -> ContinuousPaperPreflight:
    model_path = tmp_path / "verified_model"
    return ContinuousPaperPreflight(
        accounts=(
            ContinuousAccountOption(account_id="1" * 32, label="trader@example.com (11111111)"),
        ),
        models=(
            CompatibleModelOption(
                path=model_path,
                key=model_path.as_posix(),
                label="random_forest · verified bundle",
                model_name="random_forest",
                algorithm="random_forest",
                instrument="EURUSD (declared)",
                timeframe="60s",
                horizon="1 bar(s)",
                feature_schema="return_1, log_volume",
                feature_count=2,
                threshold="runtime CALL > 0.55 / PUT < 0.45",
                provenance="authentic_trained",
                evaluation_verdict="NO_DEMONSTRATED_EDGE",
                lifecycle_stage="DEVELOPMENT_ONLY",
                manifest_sha256="a" * 64,
            ),
        ),
    )


def test_start_continuous_dialog_uses_real_tk_parent_and_cancel_is_safe(
    tmp_path: Path, tk_toplevel_factory: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real dialog must open on a Tk widget; Cancel must not authenticate or start."""

    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    fake = _UiContinuousSession()
    observed: dict[str, object] = {}
    token_calls: list[object] = []
    real_dialog_init = simpledialog.Dialog.__init__

    def _recording_dialog_init(
        self: simpledialog.Dialog, parent: object, title: str | None = None
    ) -> object:
        observed["parent"] = parent
        observed["title"] = title
        observed["prompt"] = getattr(self, "prompt", "")
        observed["show"] = getattr(self, "_QueryString__show", None)
        if not isinstance(parent, tk.Misc):
            raise AssertionError(
                f"authorization dialog parent must be a Tk widget, got {type(parent).__name__}"
            )

        def _cancel_and_inspect() -> None:
            def _find_entry(widget: tk.Misc) -> tk.Entry | None:
                for child in widget.winfo_children():
                    if isinstance(child, tk.Entry):
                        return child
                    found = _find_entry(child)
                    if found is not None:
                        return found
                return None

            entry = _find_entry(self)
            observed["entry_show"] = entry.cget("show") if entry is not None else None
            self.cancel()

        parent.after(25, _cancel_and_inspect)
        return real_dialog_init(self, parent, title)

    def _reject_token_creation(**kwargs: object) -> object:
        token_calls.append(kwargs)
        raise AssertionError("cancelled Start must not create an authorization token")

    monkeypatch.setattr(simpledialog.Dialog, "__init__", _recording_dialog_init)
    monkeypatch.setattr(
        execution_center_module, "ObservationAuthorizationToken", _reject_token_creation
    )
    try:
        ec.continuous_session = fake
        ec._preflight_future = None
        ec._apply_preflight(_ready_continuous_preflight(tmp_path))
        assert str(ec.btn_continuous_start.cget("state")) == "normal"

        ec.btn_continuous_start.invoke()

        assert observed["parent"] is win
        assert observed["title"] == "Observation authorization"
        assert "one-time human authorization token" in str(observed["prompt"])
        assert observed["show"] == "*"
        assert observed["entry_show"] == "*"
        assert token_calls == []
        assert fake.start_count == 0
        assert "Start cancelled" in ec.lbl_continuous_status.cget("text")
        ec.tick()
        assert ec.lbl_continuous_state.cget("text") == "IDLE"
        assert not ec.busy()
    finally:
        if win.winfo_exists():
            dash.close()


def test_start_continuous_callback_exception_is_visible_and_actionable(
    tmp_path: Path, tk_toplevel_factory: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected Tk callback errors must show an actionable dialog and start nothing."""

    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    fake = _UiContinuousSession()
    errors: list[tuple[str, str, object]] = []
    token_calls: list[object] = []

    def _raise_dialog_error(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("dialog backend unavailable")

    def _reject_token_creation(**kwargs: object) -> object:
        token_calls.append(kwargs)
        raise AssertionError("failed Start must not create an authorization token")

    monkeypatch.setattr(simpledialog, "askstring", _raise_dialog_error)
    monkeypatch.setattr(
        messagebox,
        "showerror",
        lambda title, message, **kwargs: errors.append((title, message, kwargs.get("parent"))),
    )
    monkeypatch.setattr(
        execution_center_module, "ObservationAuthorizationToken", _reject_token_creation
    )
    try:
        ec.continuous_session = fake
        ec._preflight_future = None
        ec._apply_preflight(_ready_continuous_preflight(tmp_path))

        ec.on_start_continuous()

        assert fake.start_count == 0
        assert token_calls == []
        assert len(errors) == 1
        title, message, parent = errors[0]
        assert "Start Continuous PAPER" in title
        assert "dialog backend unavailable" in message
        assert "Correct the reported problem and retry" in message
        assert parent is win
        status = str(ec.lbl_continuous_status.cget("text"))
        assert "Start Continuous PAPER failed" in status
        assert "dialog backend unavailable" in status
        assert not ec.busy()
    finally:
        if win.winfo_exists():
            dash.close()


def test_continuous_paper_section_is_additive_and_rejects_duplicate_start(
    tmp_path: Path, tk_toplevel_factory: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    fake = _UiContinuousSession()
    model = CompatibleModelOption(
        path=tmp_path / "verified_model",
        key=(tmp_path / "verified_model").as_posix(),
        label="random_forest · verified bundle",
        model_name="random_forest",
        algorithm="random_forest",
        instrument="EURUSD (declared)",
        timeframe="60s",
        horizon="1 bar(s)",
        feature_schema="return_1, log_volume",
        feature_count=2,
        threshold="runtime CALL > 0.55 / PUT < 0.45",
        provenance="authentic_trained",
        evaluation_verdict="NO_DEMONSTRATED_EDGE",
        lifecycle_stage="DEVELOPMENT_ONLY",
        manifest_sha256="a" * 64,
    )
    try:
        ec.continuous_session = fake
        ec._preflight_future = None
        ec._apply_preflight(
            ContinuousPaperPreflight(
                accounts=(
                    ContinuousAccountOption(
                        account_id="1" * 32, label="trader@example.com (11111111)"
                    ),
                ),
                models=(model,),
            )
        )

        # Existing offline section remains unchanged and balances are visually separate.
        assert "PERMANENTLY DISABLED" in ec.lbl_mode_paper["real_mode"].cget("text")
        assert "$10,000.00" in ec.lbl_balance.cget("text")
        assert "separate from Offline PAPER balance" in ec.lbl_continuous_balance.cget("text")
        assert "NO_DEMONSTRATED_EDGE" in ec.txt_continuous_model.get("1.0", "end")
        assert not ec.busy()

        errors: list[str] = []
        monkeypatch.setattr(simpledialog, "askstring", lambda *_a, **_k: "one-time-token")
        monkeypatch.setattr(
            messagebox, "showerror", lambda _title, message, **_k: errors.append(message)
        )

        ec.on_start_continuous()
        assert fake.start_count == 1
        assert ec.busy()
        ec.tick()
        assert "live_observation" in ec.lbl_continuous_data.cget("text")

        ec.on_start_continuous()
        assert fake.start_count == 1
        assert any("Duplicate Start rejected" in item for item in errors)

        ec.on_emergency_stop_continuous()
        assert fake.emergency_count == 1
        ec.tick()
        assert not ec.busy()
    finally:
        if win.winfo_exists():
            dash.close()


def test_continuous_authority_statuses_and_full_termination_reason_are_visible(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    reason = (
        "AUTH_FAILED: Account practice verification failed: CONFLICTING ACCOUNT INDICATORS "
        "(profile): Profile and balances payloads disagree on active wallet authority. "
        "Automatic switching is forbidden and Practice broker execution remains BLOCKED "
        "fail-closed. This full reason must remain visible without clipping."
    )
    data = {
        "session_state": "ERROR",
        "session_active": False,
        "data_source": "live_observation",
        "simulation": "PAPER_ONLY",
        "real_order_execution": "DISABLED",
        "authentication_status": "ACCOUNT_UNVERIFIED",
        "read_only_market_permission": "NOT_GRANTED",
        "practice_wallet_authority": "CONFLICTING",
        "local_paper_execution": "LOCAL_PAPER_ONLY",
        "genuine_broker_execution": "DISABLED",
        "termination_reason": reason,
        "last_error": reason,
        "final_report_path": str(tmp_path / "failed_summary.json"),
    }
    ec.continuous_session = SimpleNamespace(
        is_active=False,
        latest_snapshot=lambda: SimpleNamespace(to_dict=lambda: data),
    )
    try:
        ec.tick()
        assert ec.lbl_continuous_auth.cget("text") == "ACCOUNT_UNVERIFIED"
        assert ec.lbl_continuous_read_only.cget("text") == "NOT_GRANTED"
        assert ec.lbl_continuous_practice.cget("text") == "CONFLICTING"
        assert ec.lbl_continuous_paper.cget("text") == "LOCAL_PAPER_ONLY"
        assert ec.lbl_continuous_genuine.cget("text") == "DISABLED"
        assert ec.lbl_continuous_termination.cget("text") == f"Termination reason: {reason}"
        assert reason in ec.lbl_continuous_status.cget("text")
    finally:
        if win.winfo_exists():
            dash.close()


def test_continuous_liveness_rows_refresh_and_shadow_uses_existing_worker(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    """Silent-stream telemetry and the single shadow worker must stay visible."""

    class _ShadowService:
        def __init__(self) -> None:
            self.activate_count = 0
            self.adapter = SimpleNamespace()
            self.is_running = True
            self.journal = SimpleNamespace(read_last=lambda _name: None)
            self._latest = SimpleNamespace(
                readiness="READY",
                captured_at_utc="2026-11-30T01:48:11+00:00",
                evidence_class="GENUINE_OBSERVATION",
                stop_file_present=False,
                warnings=("read-only sidecar active",),
                recognition_status="OK",
                safety_status="ACCEPTED",
            )

        def activate(self) -> None:
            self.activate_count += 1

        def stop(self) -> None:
            self.is_running = False

        def latest(self) -> object:
            return self._latest

        def journal_dir(self) -> Path:
            return tmp_path / "shadow"

    data = {
        "session_state": "RUNNING",
        "session_active": True,
        "data_source": "live_observation",
        "simulation": "PAPER_ONLY",
        "real_order_execution": "DISABLED",
        "virtual_balance": 10000.0,
        "call_signals_count": 0,
        "put_signals_count": 0,
        "skip_signals_count": 3,
        "risk_rejections_count": 0,
        "feature_buffer_status": "ready",
        "feature_buffer_size": 30,
        "authentication_status": "CONNECTED_READ_ONLY",
        "read_only_market_permission": "GRANTED",
        "practice_wallet_authority": "CONFLICTING",
        "local_paper_execution": "LOCAL_PAPER_ONLY",
        "genuine_broker_execution": "DISABLED",
        "config": {"max_runtime_seconds": 1800.0},
        "feed_health": "healthy",
        "feed_gaps_count": 0,
        "invalid_candles_count": 0,
        "accepted_candles_count": 3,
        "forming_candles_count": 316,
        "connection_status": "ready",
        "subscription_state": "active",
        "last_message_time": "2026-11-30T01:48:11+00:00",
        "last_completed_candle_time": "2026-11-30T01:21:00+00:00",
        "reconnection_attempts": 0,
        "time_remaining_seconds": 30.0,
        "uptime_seconds": 1770.0,
        "desktop_shadow": {"status": "DISABLED"},
    }
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    service = _ShadowService()
    dash.desktop_observation = service  # type: ignore[assignment]
    ec.continuous_session = SimpleNamespace(
        is_active=False,
        latest_snapshot=lambda: SimpleNamespace(to_dict=lambda: data),
    )
    try:
        ec.tick()
        assert "1800s" in ec.lbl_continuous_duration.cget("text")
        assert "remaining 30.0s" in ec.lbl_continuous_duration.cget("text")
        assert "healthy" in ec.lbl_continuous_feed.cget("text")
        assert ec.lbl_continuous_last_message.cget("text") == "2026-11-30T01:48:11+00:00"
        assert ec.lbl_continuous_last_candle.cget("text") == "2026-11-30T01:21:00+00:00"
        diagnostics = ec.txt_continuous_diagnostics.get("1.0", "end")
        assert "2026-11-30T01:48:11+00:00" in diagnostics

        # Only runtime liveness fields change: no candle is fabricated.
        data["feed_health"] = "stale"
        data["last_message_time"] = "2026-11-30T01:49:00+00:00"
        data["reconnection_attempts"] = 1
        ec.tick()
        assert "stale" in ec.lbl_continuous_feed.cget("text")
        assert ec.lbl_continuous_reconnects.cget("text") == "1"
        assert ec.lbl_continuous_last_message.cget("text") == "2026-11-30T01:49:00+00:00"

        ec.var_continuous_shadow.set(True)
        ec._on_desktop_shadow_selected()
        assert service.activate_count == 1
    finally:
        if win.winfo_exists():
            dash.close()


def test_dashboard_close_waits_for_bounded_continuous_paper_shutdown(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    fake = _DeferredStopContinuousSession()
    fake.active = True
    dash.execution_center.continuous_session = fake
    try:
        dash.close()
        assert dash.closing is True
        assert fake.stop_count == 1
        assert win.winfo_exists()

        fake.finish()
        dash.tick()
        assert not win.winfo_exists()
    finally:
        if win.winfo_exists():
            dash.close()


def test_execution_center_fixed_controls_survive_operator_window_sizes(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    """Safety banner and Start/Stop/Emergency Stop stay outside the scrolled detail area."""

    def _inside(widget: tk.Misc, ancestor: tk.Misc) -> bool:
        current: tk.Misc | None = widget
        while current is not None:
            if current is ancestor:
                return True
            current = current.master
        return False

    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    try:
        assert ec._scroll_canvas is not None
        assert ec._scrollbar is not None
        for width, height in ((1280, 720), (1366, 768), (1536, 864)):
            win.geometry(f"{width}x{height}")
            win.update_idletasks()
            for widget in (
                ec.lbl_genuine_disabled_banner,
                ec.btn_continuous_start,
                ec.btn_continuous_stop,
                ec.btn_continuous_emergency,
            ):
                assert _inside(widget, ec.frame)
                assert not _inside(widget, ec._scroll_content)
            assert _inside(ec.lbl_continuous_feed, ec._scroll_content)
            assert "GENUINE BROKER EXECUTION: DISABLED" in ec.lbl_genuine_disabled_banner.cget(
                "text"
            )
            # Start may be fail-closed disabled when preflight has no approved
            # account/model, but the control itself must remain mounted and reachable.
            assert str(ec.btn_continuous_start.cget("state")) in {"normal", "disabled"}
            assert str(ec.btn_continuous_stop.cget("state")) == "disabled"
            assert str(ec.btn_continuous_emergency.cget("state")) == "disabled"
        reset_scope = " ".join(
            child.cget("text")
            for child in ec.btn_continuous_start.master.master.winfo_children()
            if isinstance(child, (tk.Label, ttk.Label))
        )
        assert "Reset Stop (Offline)" in reset_scope
        assert "cannot clear a continuous runtime emergency stop" in reset_scope
    finally:
        if win.winfo_exists():
            dash.close()


def test_execution_center_scrolled_telemetry_preserves_complete_audit_evidence(
    tmp_path: Path, tk_toplevel_factory: object
) -> None:
    """Every operator-facing audit field must survive a failed continuous session."""
    reason = (
        "RECONNECT_EXHAUSTED: Reconnect budget exhausted after authorized stale-feed "
        "recovery; the operator emergency stop remains latched and genuine broker "
        "execution remains DISABLED. Full termination reason must not be truncated."
    )
    data = {
        "session_state": "ERROR",
        "session_active": False,
        "data_source": "live_observation",
        "simulation": "PAPER_ONLY",
        "real_order_execution": "DISABLED",
        "virtual_balance": 9998.5,
        "session_pnl": -1.5,
        "call_signals_count": 7,
        "put_signals_count": 0,
        "skip_signals_count": 217,
        "risk_rejections_count": 7,
        "feature_buffer_status": "ready",
        "feature_buffer_size": 128,
        "authentication_status": "CONNECTED_READ_ONLY",
        "read_only_market_permission": "GRANTED",
        "practice_wallet_authority": "CONFLICTING",
        "local_paper_execution": "LOCAL_PAPER_ONLY",
        "genuine_broker_execution": "DISABLED",
        "feed_health": "stale",
        "feed_gaps_count": 2,
        "invalid_candles_count": 0,
        "completed_candles_count": 42,
        "forming_candles_count": 13318,
        "connection_status": "disconnected",
        "subscription_state": "inactive",
        "last_message_time": "2026-11-30T06:59:32+00:00",
        "last_completed_candle_time": "2026-11-30T06:57:00+00:00",
        "reconnection_attempts": 2,
        "reconnect_requests_total": 3,
        "reconnect_noops_total": 1,
        "reconnect_exhaustions_total": 1,
        "last_reconnect_result": "exhausted",
        "last_reconnect_reason": "reconnect_exhausted",
        "config": {"max_runtime_seconds": 14400.0},
        "circuit_breaker_state": "halted_kill_switch",
        "risk_halt_reason": "Account safety block: blocked_stale_verification",
        "risk_halt_ts": 1_796_000_000.0,
        "paper_trades_count": 7,
        "settled_trades_count": 7,
        "safety_verdict": "blocked_stale_verification",
        "verification_source": "authoritative_broker",
        "safety_verification_age_seconds": 152.8,
        "original_rejection_reason": "Verification age (152.8s) exceeds limit (30.0s).",
        "termination_reason": reason,
        "last_error": "reconnect budget exhausted",
        "final_report_path": str(tmp_path / "final_summary.json"),
        "final_journal_path": str(tmp_path / "final_journal.jsonl"),
        "desktop_shadow": {
            "status": "PARTIAL",
            "comparison": "PARTIAL",
            "recognition_status": "OK",
            "safety_status": "WARNING",
            "focus_status": "BACKGROUND",
            "foreground_ok": False,
            "rejection_reasons": ["foreground required", "readiness PARTIAL"],
            "warnings": ["PARTIAL - evidence is insufficient for shadow comparison"],
        },
    }
    win = tk_toplevel_factory()
    dash = Dashboard(win, tmp_path)
    ec: ExecutionCenterPanel = dash.execution_center
    ec.continuous_session = SimpleNamespace(
        is_active=False,
        latest_snapshot=lambda: SimpleNamespace(to_dict=lambda: data),
    )
    try:
        ec.tick()
        feed = ec.lbl_continuous_feed.cget("text")
        assert "stale" in feed and "completed 42" in feed and "forming 13318" in feed
        assert "disconnected" in feed and "inactive" in feed
        detail = ec.lbl_continuous_reconnect_detail.cget("text")
        assert "requests 3" in detail and "no-ops 1" in detail
        assert "exhaustions 1" in detail and "exhausted" in detail
        assert "halted_kill_switch" in ec.lbl_continuous_risk.cget("text")
        assert "blocked_stale_verification" in ec.lbl_continuous_risk.cget("text")
        safety = ec.lbl_continuous_safety.cget("text")
        assert "152.8s" in safety and "30.0s" in safety
        assert ec.lbl_continuous_orders.cget("text") == "7 / 7"
        assert "-1.50" in ec.lbl_continuous_pnl.cget("text")
        shadow = ec.lbl_continuous_shadow.cget("text")
        assert "PARTIAL" in shadow and "BACKGROUND" in shadow
        assert "foreground required" in shadow and "readiness PARTIAL" in shadow
        assert ec.lbl_continuous_termination.cget("text") == f"Termination reason: {reason}"
        assert ec.lbl_continuous_report.cget("text") == str(tmp_path / "final_summary.json")
        assert ec.lbl_continuous_journal.cget("text") == str(tmp_path / "final_journal.jsonl")
        diagnostics = ec.txt_continuous_diagnostics.get("1.0", "end")
        assert reason in diagnostics
        assert "Completed / forming: 42 / 13318" in diagnostics
        assert "requests 3" in diagnostics
        assert "Final journal: " in diagnostics
    finally:
        if win.winfo_exists():
            dash.close()
