"""Focused tests for the additive continuous PAPER Execution Center bridge."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.bot.controller import BotMode
from iqoption_research.desktop import continuous_paper as cp
from iqoption_research.observation.adapter import ObservationAuthorizationToken

ACCOUNT_ID = "11111111111111111111111111111111"
OTHER_ACCOUNT_ID = "22222222222222222222222222222222"
TOKEN = ObservationAuthorizationToken(
    token_hash="explicit-human-authorization-token", authorized_by="TestOperator"
)

RUNTIME_INSTANCES: list[Any] = []


def _model_option(path: Path) -> cp.CompatibleModelOption:
    return cp.CompatibleModelOption(
        path=path,
        key=path.as_posix(),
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


def _preflight(model_path: Path | None = None) -> cp.ContinuousPaperPreflight:
    path = model_path or Path("data/phase13/candidate_models/candidate_h1_rf")
    return cp.ContinuousPaperPreflight(
        accounts=(
            cp.ContinuousAccountOption(
                account_id=ACCOUNT_ID, label="trader@example.com (11111111)"
            ),
        ),
        models=(_model_option(path),),
    )


def _config(
    model_path: Path | None = None,
    *,
    account_id: str = ACCOUNT_ID,
    symbol: str = "EURUSD",
    candle_size_seconds: int = 60,
    max_runtime_seconds: float | None = None,
    desktop_shadow_enabled: bool = False,
) -> cp.ContinuousPaperConfig:
    return cp.ContinuousPaperConfig(
        account_id=account_id,
        model_path=model_path or Path("data/phase13/candidate_models/candidate_h1_rf"),
        symbol=symbol,
        candle_size_seconds=candle_size_seconds,
        max_runtime_seconds=max_runtime_seconds,
        desktop_shadow_enabled=desktop_shadow_enabled,
    )


def _wait_until(predicate: Any, *, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class _Snapshot:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)


class _FakeRuntime:
    def __init__(
        self,
        config: cp.ContinuousPaperConfig | Any,
        *,
        sessions_dir: Path | str,
        desktop_observation_service: Any | None = None,
    ) -> None:
        self.config = config
        self.sessions_dir = Path(sessions_dir)
        self.desktop_observation_service = desktop_observation_service
        self.state = SimpleNamespace(value="STARTING")
        self.is_running = False
        self.client = None
        self.final_report_path = None
        self.final_journal_path = None
        self.last_error: str | None = None
        self.emergency_reason: str | None = None
        self._stop_event = asyncio.Event()
        RUNTIME_INSTANCES.append(self)

    def get_status_snapshot(self) -> _Snapshot:
        return _Snapshot({
            "state": self.state.value,
            "data_source": "live_observation" if self.is_running else "pending",
            "virtual_balance": 10000.0,
            "last_error": self.last_error,
            "termination_reason": ("EMERGENCY_STOP" if self.emergency_reason is not None else None),
        })

    async def run(self) -> _Snapshot:
        self.state.value = "RUNNING"
        self.is_running = True
        await self._stop_event.wait()
        self.is_running = False
        self.state.value = "STOPPED"
        return self.get_status_snapshot()

    def request_stop(self) -> None:
        self._stop_event.set()

    def emergency_stop(self, reason: str = "operator") -> None:
        self.emergency_reason = reason
        self.last_error = reason
        self._stop_event.set()


class _FailingRuntime(_FakeRuntime):
    async def run(self) -> _Snapshot:
        self.state.value = "ERROR"
        self.last_error = "intentional worker failure"
        raise RuntimeError("intentional worker failure")


@pytest.fixture(autouse=True)
def _fake_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    RUNTIME_INSTANCES.clear()
    monkeypatch.setattr(cp, "ContinuousBotRuntime", _FakeRuntime)


def test_duplicate_start_is_rejected_and_one_worker_is_owned(tmp_path: Path) -> None:
    session = cp.ContinuousPaperSession(tmp_path)
    preflight = _preflight()
    try:
        session.start(_config(), TOKEN, preflight=preflight)
        assert _wait_until(lambda: bool(RUNTIME_INSTANCES))
        assert session.is_active
        with pytest.raises(RuntimeError, match="Duplicate Start rejected"):
            session.start(_config(), TOKEN, preflight=preflight)
        assert len(RUNTIME_INSTANCES) == 1
    finally:
        assert session.shutdown(timeout_seconds=5.0)
        assert not session.is_active
    assert not cp.has_active_broker_session()


def test_repeated_start_stop_cycles_release_the_broker_lease(tmp_path: Path) -> None:
    session = cp.ContinuousPaperSession(tmp_path)
    preflight = _preflight()
    for cycle in range(3):
        session.start(_config(), TOKEN, preflight=preflight)
        assert _wait_until(lambda expected=cycle + 1: len(RUNTIME_INSTANCES) == expected)
        session.request_stop()
        assert _wait_until(lambda: not session.is_active)
        assert not cp.has_active_broker_session()
        assert session.latest_snapshot().to_dict()["session_state"] == "STOPPED"


def test_saved_account_and_observe_only_config_are_bound_to_worker(tmp_path: Path) -> None:
    session = cp.ContinuousPaperSession(tmp_path)
    session.start(_config(), TOKEN, preflight=_preflight())
    try:
        assert _wait_until(lambda: bool(RUNTIME_INSTANCES))
        runtime = RUNTIME_INSTANCES[0]
        assert runtime.config.saved_account_id == ACCOUNT_ID
        assert runtime.config.dev_mock is False
        assert runtime.config.mode == BotMode.OBSERVE_ONLY
        assert runtime.config.observation_token is TOKEN
        assert runtime.config.use_saved_credentials is True
        config_payload = _config().to_dict()
        assert config_payload["real_order_execution"] == "DISABLED"
        assert config_payload["mode"] == BotMode.OBSERVE_ONLY.value
        assert asdict(runtime.config)["use_saved_credentials"] is True
    finally:
        session.request_stop()
        assert _wait_until(lambda: not session.is_active)


def test_worker_failure_is_published_without_raising_into_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cp, "ContinuousBotRuntime", _FailingRuntime)
    session = cp.ContinuousPaperSession(tmp_path)
    session.start(_config(), TOKEN, preflight=_preflight())
    assert _wait_until(lambda: not session.is_active)
    snapshot = session.latest_snapshot().to_dict()
    assert snapshot["session_state"] == "ERROR"
    assert "intentional worker failure" in str(snapshot["last_error"])
    assert not cp.has_active_broker_session()


def test_unbounded_session_shutdown_is_bounded(tmp_path: Path) -> None:
    session = cp.ContinuousPaperSession(tmp_path)
    started = time.monotonic()
    session.start(_config(max_runtime_seconds=None), TOKEN, preflight=_preflight())
    assert _wait_until(lambda: bool(RUNTIME_INSTANCES))
    assert session.shutdown(timeout_seconds=5.0)
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert session.latest_snapshot().to_dict()["session_state"] == "STOPPED"


def test_emergency_stop_latches_existing_risk_kill_switch(tmp_path: Path) -> None:
    session = cp.ContinuousPaperSession(tmp_path)
    reason = "operator detected anomalous PAPER risk"
    session.start(_config(), TOKEN, preflight=_preflight())
    assert _wait_until(lambda: bool(RUNTIME_INSTANCES))
    session.emergency_stop(reason)
    assert _wait_until(lambda: not session.is_active)
    assert RUNTIME_INSTANCES[0].emergency_reason == reason
    snapshot = session.latest_snapshot().to_dict()
    assert snapshot["termination_reason"] == "EMERGENCY_STOP"


def test_desktop_shadow_service_is_borrowed_not_owned(tmp_path: Path) -> None:
    journal_dir = tmp_path / "data" / "desktop_observation"
    service = SimpleNamespace(
        latest=lambda: SimpleNamespace(
            readiness="UNAVAILABLE",
            captured_at_utc=None,
            evidence_class="UNKNOWN",
            stop_file_present=False,
        ),
        journal=SimpleNamespace(directory=journal_dir, read_last=lambda _name: None),
        journal_dir=lambda: journal_dir,
    )
    session = cp.ContinuousPaperSession(tmp_path, desktop_observation_service=service)
    session.start(_config(desktop_shadow_enabled=True), TOKEN, preflight=_preflight())
    try:
        assert _wait_until(lambda: bool(RUNTIME_INSTANCES))
        runtime = RUNTIME_INSTANCES[0]
        assert runtime.desktop_observation_service is service
        assert runtime.sessions_dir == tmp_path / "data" / "bot_sessions"
        assert runtime.sessions_dir != journal_dir
        assert not getattr(runtime, "_owns_desktop_observation_service", False)
    finally:
        session.request_stop()
        assert _wait_until(lambda: not session.is_active)
    assert service.latest() is not None  # borrowed service remains usable after stop


def test_validate_config_rejects_otc_blitz_and_wrong_timeframe(tmp_path: Path) -> None:
    preflight = _preflight(tmp_path / "model")
    valid = _config(tmp_path / "model")
    cp.validate_session_config(valid, preflight=preflight)

    with pytest.raises(ValueError, match="OTC synthetic market"):
        cp.validate_session_config(
            _config(tmp_path / "model", symbol="EURUSD_OTC"), preflight=preflight
        )
    with pytest.raises(ValueError, match="BLITZ"):
        cp.validate_session_config(
            _config(tmp_path / "model", symbol="EURUSD_OP"), preflight=preflight
        )
    with pytest.raises(ValueError, match="30-second candles"):
        cp.validate_session_config(
            _config(tmp_path / "model", candle_size_seconds=30), preflight=preflight
        )
    with pytest.raises(ValueError, match="only 60s M1"):
        cp.validate_session_config(
            _config(tmp_path / "model", candle_size_seconds=300), preflight=preflight
        )
    with pytest.raises(ValueError, match="saved Vault account"):
        cp.validate_session_config(
            _config(tmp_path / "model", account_id=OTHER_ACCOUNT_ID), preflight=preflight
        )
    with pytest.raises(ValueError, match="verified runtime-compatible"):
        cp.validate_session_config(_config(tmp_path / "other_model"), preflight=preflight)


def test_parse_duration_supports_explicit_unbounded() -> None:
    assert cp.parse_duration("unbounded") is None
    assert cp.parse_duration("") is None
    assert cp.parse_duration("42") == 42.0
    with pytest.raises(ValueError, match="positive number"):
        cp.parse_duration("0")
    with pytest.raises(ValueError, match="positive number"):
        cp.parse_duration("inf")


class _FakeManifest:
    def __init__(self, digest_value: str) -> None:
        self._digest = digest_value

    def digest(self) -> str:
        return self._digest


class _FakeBundle:
    def __init__(self, *, name: str, provenance: str, features: list[str]) -> None:
        self.feature_names = features
        self.metadata = {"model_provenance": provenance}
        self.model = SimpleNamespace(name=name)


def test_discovery_filters_incompatible_and_preserves_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digests = {
        "good": "1" * 64,
        "synthetic": "2" * 64,
        "quotes": "3" * 64,
    }
    bundles = {
        "good": _FakeBundle(
            name="authentic_rf",
            provenance="authentic_trained",
            features=["return_1", "log_volume"],
        ),
        "synthetic": _FakeBundle(
            name="synthetic_rf",
            provenance="synthetic_trained",
            features=["return_1", "log_volume"],
        ),
        "quotes": _FakeBundle(
            name="quote_rf",
            provenance="authentic_trained",
            features=["return_1", "spread_pips"],
        ),
    }
    for name in bundles:
        bundle_dir = tmp_path / "data" / name
        bundle_dir.mkdir(parents=True)
        (bundle_dir / "artifact_manifest.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        cp,
        "verify_manifest",
        lambda path: _FakeManifest(digests[path.name]),
    )
    monkeypatch.setattr(
        cp.SafeModelArtifactLoader,
        "load",
        lambda _self, path: (bundles[Path(path).name], SimpleNamespace(is_valid=True)),
    )
    monkeypatch.setattr(
        cp,
        "_load_evaluation_verdicts",
        lambda _root: {
            digests["good"]: (
                "NO_DEMONSTRATED_EDGE · NONE · AWAITING_LABEL_COLLECTION · ProspectivePolicy/0.60"
            )
        },
    )

    options = cp.discover_compatible_models(tmp_path)
    assert [option.key.rsplit("/", 1)[-1] for option in options] == ["good"]
    option = options[0]
    assert option.model_name == "authentic_rf"
    assert option.provenance == "authentic_trained"
    assert option.feature_count == 2
    assert option.feature_schema == "return_1, log_volume"
    assert "NO_DEMONSTRATED_EDGE" in option.evaluation_verdict
    assert "AWAITING_LABEL_COLLECTION" in option.evaluation_verdict
