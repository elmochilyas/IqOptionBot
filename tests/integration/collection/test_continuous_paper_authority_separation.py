"""Focused offline regressions for Continuous PAPER authority separation.

These tests intentionally use mocked authentication and protocol validation only.
They do not open broker sockets, submit orders, or fabricate market evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from iqoption_research.auth.config import RuntimeSecurityConfig
from iqoption_research.auth.manager import AuthenticationManager
from iqoption_research.auth.provider import MockAuthProvider
from iqoption_research.auth.state import AuthStatus
from iqoption_research.bot.controller import DEFAULT_BOT_SNAPSHOT_PATH, BotMode
from iqoption_research.bot.runtime import ContinuousBotRuntime, RuntimeConfig
from iqoption_research.bot.session import DEFAULT_SESSION_FILE
from iqoption_research.connectors.iqoption.exceptions import TradingNotAllowedError
from iqoption_research.connectors.iqoption.protocol import validate_outgoing_frame
from iqoption_research.desktop.continuous_paper import (
    ContinuousPaperConfig,
    ContinuousPaperSession,
)
from iqoption_research.execution.account_diagnostics import BrokerAccountDiagnostic
from iqoption_research.models.account import AccountType, Balance, Profile
from iqoption_research.observation.adapter import (
    MarketObservationAdapter,
    ObservationAuthorizationToken,
    ObservationMode,
    ObservationSecurityError,
)

TOKEN = ObservationAuthorizationToken(
    token_hash="explicit-human-authorization-token",
    authorized_by="TestOperator",
)


def _conflicting_profile() -> Profile:
    return Profile.from_raw({
        "user_id": 12345,
        "email": "operator@example.invalid",
        "balance_id": 100,
        "current_balance": {"id": 200},
    })


def _conflicting_balances() -> list[Balance]:
    return [
        Balance(id="100", type=AccountType.PRACTICE, amount=10000.0, currency="USD"),
        Balance(id="200", type=AccountType.PRACTICE, amount=5000.0, currency="USD"),
    ]


class _UnverifiedAuthManager:
    """In-memory auth double with conflicting wallet evidence and no secret material."""

    def __init__(self, *, require_practice_verification: bool, read_only: bool = False) -> None:
        self.config = RuntimeSecurityConfig(
            require_practice_verification=require_practice_verification
        )
        self.state_machine = SimpleNamespace(
            current_state=(
                AuthStatus.CONNECTED_READ_ONLY if read_only else AuthStatus.ACCOUNT_UNVERIFIED
            )
        )
        self.session = SimpleNamespace(
            is_active=True,
            account_id=None,
            is_practice_verified=False,
            server_account_type="UNKNOWN",
            practice_verification_status="CONFLICTING_ACCOUNT_INDICATORS",
        )
        self.last_error = (
            "Account practice verification failed: CONFLICTING ACCOUNT INDICATORS (profile)"
        )

    async def login_saved(self, *, account_id: str | None = None) -> bool:
        return True


def test_conflicting_account_indicators_keep_practice_execution_blocked() -> None:
    report = BrokerAccountDiagnostic().evaluate(
        profile=_conflicting_profile(),
        balances=_conflicting_balances(),
        active_balance_id="100",
        last_verification_ts=1_700_000_000.0,
        current_ts=1_700_000_000.0,
    )

    assert report.readiness.value == "CONFLICTING_ACCOUNT_INDICATORS"
    assert report.is_practice_verified is False
    assert report.is_safe_for_practice_execution is False
    assert "CONFLICTING ACCOUNT INDICATORS" in report.explanation


@pytest.mark.asyncio
async def test_observe_only_runtime_does_not_treat_conflict_as_auth_failure() -> None:
    auth = _UnverifiedAuthManager(require_practice_verification=False)
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            mode=BotMode.OBSERVE_ONLY,
            use_saved_credentials=True,
            require_practice_verification=False,
            observation_token=TOKEN,
            dev_mock=True,
        ),
        auth_manager=auth,
    )

    assert await runtime.start_interactive_session() is True
    assert runtime._last_error is None
    assert runtime._termination_reason is None
    assert runtime.state.value == "AUTHENTICATED"

    auth.state_machine.current_state = AuthStatus.CONNECTED_READ_ONLY
    status = runtime._current_access_status()
    assert status["authentication_status"] == AuthStatus.CONNECTED_READ_ONLY.value
    assert status["read_only_market_permission"] == "GRANTED"
    assert status["practice_wallet_authority"] == "CONFLICTING"
    assert status["local_paper_execution"] == "LOCAL_PAPER_ONLY"
    assert status["genuine_broker_execution"] == "DISABLED"


@pytest.mark.asyncio
async def test_default_runtime_still_blocks_unverified_account() -> None:
    auth = _UnverifiedAuthManager(require_practice_verification=True)
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(use_saved_credentials=True, dev_mock=True),
        auth_manager=auth,
    )

    assert await runtime.start_interactive_session() is False
    assert str(runtime._termination_reason).startswith("AUTH_FAILED:")
    assert "CONFLICTING ACCOUNT INDICATORS" in str(runtime._last_error)


def test_unauthorized_observation_remains_blocked() -> None:
    adapter = MarketObservationAdapter(
        mode=ObservationMode.OBSERVE_ONLY,
        symbol="EURUSD",
        candle_size_seconds=60,
        authorization_token=None,
    )

    with pytest.raises(ObservationSecurityError, match="explicit human authorization"):
        adapter.assert_mode_permission()


@pytest.mark.parametrize(
    "frame",
    [
        {"name": "sendMessage", "msg": {"name": "order", "version": "1.0", "body": {}}},
        {
            "name": "sendMessage",
            "msg": {"name": "change_balance", "version": "1.0", "body": {}},
        },
        {"name": "deposit", "msg": {"amount": 100}},
        {"name": "withdraw", "msg": {"amount": 100}},
    ],
)
def test_read_only_outgoing_allowlist_rejects_orders_and_mutations(frame: dict[str, Any]) -> None:
    with pytest.raises(TradingNotAllowedError):
        validate_outgoing_frame(frame)


def test_continuous_paper_config_keeps_authority_gates_independent(tmp_path: Path) -> None:
    session = ContinuousPaperSession(tmp_path)
    config = ContinuousPaperConfig(
        account_id="1" * 32,
        model_path=tmp_path / "model",
        symbol="EURUSD",
        candle_size_seconds=60,
        max_runtime_seconds=30.0,
        desktop_shadow_enabled=False,
    )

    runtime_config = session._runtime_config(config, TOKEN)

    assert runtime_config.mode.value == "observe_only"
    assert runtime_config.require_practice_verification is False
    assert runtime_config.observation_token is TOKEN
    assert runtime_config.use_saved_credentials is True
    assert config.to_dict()["real_order_execution"] == "DISABLED"


@pytest.mark.asyncio
async def test_failed_startup_publishes_fresh_pointers_and_full_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_email = "operator@example.invalid"
    mock_secret = "offline-test-only"
    auth_manager = AuthenticationManager(
        provider=MockAuthProvider(
            valid_email=mock_email,
            valid_password=mock_secret,
            mock_profile=_conflicting_profile(),
            mock_balances=_conflicting_balances(),
        )
    )
    monkeypatch.setattr(
        auth_manager,
        "_prompt_credentials_from_terminal",
        lambda: (mock_email, mock_secret),
    )
    runtime = ContinuousBotRuntime(
        config=RuntimeConfig(
            symbol="EURUSD",
            mode=BotMode.OBSERVE_ONLY,
            observation_token=TOKEN,
            dev_mock=True,
        ),
        auth_manager=auth_manager,
        sessions_dir=tmp_path,
    )

    with pytest.raises(RuntimeError, match="practice verification failed"):
        await runtime.run()

    latest_session = json.loads((tmp_path / DEFAULT_SESSION_FILE.name).read_text(encoding="utf-8"))
    latest_snapshot = json.loads(
        (tmp_path / DEFAULT_BOT_SNAPSHOT_PATH.name).read_text(encoding="utf-8")
    )

    assert latest_session["session_id"] == runtime._session_id
    assert "CONFLICTING ACCOUNT INDICATORS" in latest_session["termination_reason"]
    assert latest_session["final_report_path"].endswith("_summary.json")
    assert latest_snapshot["state"] == "error"
    assert latest_snapshot["mode"] == "observe_only"
    assert latest_snapshot["practice_wallet_authority"] == "CONFLICTING"
    assert latest_snapshot["read_only_market_permission"] == "NOT_GRANTED"
    assert latest_snapshot["genuine_broker_execution"] == "DISABLED"
    assert "CONFLICTING ACCOUNT INDICATORS" in latest_snapshot["termination_reason"]
