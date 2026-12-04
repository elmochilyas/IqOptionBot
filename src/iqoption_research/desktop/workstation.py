"""Accounts, bounded collector and offline library panels for the existing dashboard."""

from __future__ import annotations

import json
import tkinter as tk
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import UTC, datetime
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, Any

from iqoption_research.auth.vault import WindowsCredentialVault
from iqoption_research.market_data.collection_policy import (
    CONTINUOUS_POLICY,
    LEGACY_POLICY,
)
from iqoption_research.market_data.extended import (
    MarketCloseBeforeDeadlineError,
    ScheduledMarketClosure,
)
from iqoption_research.market_data.extended_store import library

if TYPE_CHECKING:
    from iqoption_research.desktop.app import Dashboard


@dataclass
class AccountSelection:
    accounts: dict[str, str] = field(default_factory=dict)
    selected: str | None = None
    remember: bool = False

    def select(self, account_id: str | None, *, busy: bool) -> None:
        if busy:
            raise ValueError("Account changes are prohibited while a session is active")
        if account_id is not None and account_id not in self.accounts:
            raise ValueError("Selected account is unavailable")
        self.selected = account_id

    def finished(self) -> None:
        if not self.remember:
            self.selected = None


class WorkstationPanels:
    def __init__(
        self,
        dashboard: Dashboard,
        notebook: ttk.Notebook,
        *,
        account_notebook: ttk.Notebook | None = None,
        collector_notebook: ttk.Notebook | None = None,
    ) -> None:
        self.dashboard = dashboard
        self.selection = AccountSelection()
        self.future: Future[dict[str, Any]] | None = None
        self.loaded = False
        self.rows: list[dict[str, Any]] = []
        self.message = "Loading secure account metadata; no broker connection…"
        acct_host = account_notebook or notebook
        coll_host = collector_notebook or notebook
        self.account_frame = ttk.Frame(acct_host, padding=16)
        acct_host.add(self.account_frame, text="Accounts")
        self.vault_available = True
        self.account_status = ttk.Label(self.account_frame, text=self.message, wraplength=1000)
        self.account_status.pack(anchor="w", pady=6)
        self.vault_status_label = ttk.Label(
            self.account_frame,
            text="Credential Vault: Checking availability…",
            wraplength=1000,
        )
        self.vault_status_label.pack(anchor="w", pady=(0, 6))
        self.account_list = ttk.Combobox(self.account_frame, state="readonly", width=68)
        self.account_list.pack(anchor="w", pady=8)
        self.account_list.bind("<<ComboboxSelected>>", self.select)
        buttons = ttk.Frame(self.account_frame)
        buttons.pack(anchor="w", pady=8)
        self.controls: list[ttk.Button] = []
        for label, callback in (
            ("Add account…", lambda: self.entry(False)),
            ("Update credentials…", lambda: self.entry(True)),
            ("Forget selected…", self.forget),
            ("Refresh accounts / library", self.refresh),
        ):
            button = ttk.Button(buttons, text=label, command=callback)
            button.pack(side="left", padx=(0, 8))
            self.controls.append(button)
        self.remember = tk.BooleanVar(value=False)
        self.remember_button = ttk.Checkbutton(
            self.account_frame,
            text="Remember selected account on this Windows installation",
            variable=self.remember,
            command=self.set_remember,
        )
        self.remember_button.pack(anchor="w", pady=12)
        ttk.Label(
            self.account_frame,
            wraplength=1000,
            text=(
                "Account selection never switches the broker wallet.\n"
                "Add / Update opens your own interactive terminal. Only that terminal handles the "
                "password and asks for storage consent. Remember Me retains an identity, never a "
                "broker connection. Without it, select an account for each session."
            ),
        ).pack(anchor="w", pady=12)
        self.account_connection = ttk.Label(
            self.account_frame, text="DISCONNECTED · Wallet UNKNOWN"
        )
        self.account_connection.pack(anchor="w", pady=8)

        collector = ttk.Frame(coll_host, padding=16)
        self.collector_frame = collector
        coll_host.add(collector, text="Continuous Live Collection")
        ttk.Label(
            collector,
            text="Continuous Live Collection · Asset: EURUSD · Timeframe: 60s (M1) · Read-Only",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            collector,
            wraplength=1000,
            text=(
                "Read-only sustained collection. Supports 30m-24h or Until manually stopped under "
                "the Continuous Policy, or legacy Phase 38 (<=120m). Requires explicit Start; "
                "no automatic restart after manual Stop. Live observations are NOT automatically "
                "research-eligible."
            ),
        ).pack(anchor="w", pady=8)
        bar = ttk.Frame(collector)
        bar.pack(anchor="w", pady=8)
        ttk.Label(bar, text="Policy").pack(side="left", padx=(0, 6))
        self.policy_var = tk.StringVar(value="Continuous Read-Only")
        self.policy_combo = ttk.Combobox(
            bar,
            textvariable=self.policy_var,
            values=["Continuous Read-Only", "Legacy Phase 38 (<=120m)"],
            state="readonly",
            width=24,
        )
        self.policy_combo.pack(side="left", padx=(0, 12))
        self.policy_combo.bind("<<ComboboxSelected>>", self._on_policy_change)
        ttk.Label(bar, text="Duration").pack(side="left", padx=(0, 6))
        self.duration = ttk.Combobox(
            bar, values=list(CONTINUOUS_POLICY.choices()), state="readonly", width=20
        )
        self.duration.set("240 min")
        self.duration.pack(side="left", padx=(0, 12))
        ttk.Label(bar, text="Eligible Target (opt)").pack(side="left", padx=(0, 6))
        self.target_candles = ttk.Entry(bar, width=10)
        self.target_candles.insert(0, "25000")
        self.target_candles.pack(side="left", padx=(0, 12))
        self.start_button = ttk.Button(bar, text="Start Collection", command=self.start_collection)
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(bar, text="Stop Collection", command=dashboard.stop)
        self.stop_button.pack(side="left")
        self.collector_status = ttk.Label(collector, wraplength=1050, justify="left")
        self.collector_status.pack(anchor="w", pady=16)
        self.refresh()

    def busy(self) -> bool:
        return (
            self.dashboard.process.child is not None
            or self.dashboard.launch_requested
            or self.future is not None
            or self.dashboard.closing
        )

    def _on_policy_change(self, _event: object = None) -> None:
        policy_control = getattr(self, "policy_var", None)
        policy_name = policy_control.get() if policy_control is not None else "Continuous Read-Only"
        policy = CONTINUOUS_POLICY if policy_name == "Continuous Read-Only" else LEGACY_POLICY
        choices = list(policy.choices())
        self.duration.configure(values=choices)
        if self.duration.get() not in choices:
            self.duration.set(choices[0])

    def _read(self, action: str = "read", selected: str | None = None) -> dict[str, Any]:
        try:
            store = WindowsCredentialVault().account_store()
            if action == "forget":
                if selected is None:
                    raise ValueError("Select an account first")
                store.forget(selected)
            elif action == "remember":
                store.remember(selected)
            accounts = {a.account_id: a.label for a in store.list_accounts()}
            remembered = store.remembered_account()
            vault_available = True
            message = "Native Windows vault verified · passwords stay in the vault"
        except Exception as exc:  # noqa: BLE001 - no backend payloads in UI or logs
            accounts, remembered = {}, None
            vault_available = False
            message = f"Vault unavailable or operation failed: {type(exc).__name__}"
        return {
            "accounts": accounts,
            "remembered": remembered,
            "vault_available": vault_available,
            "message": message,
            "library": library(self.dashboard.root),
        }

    def refresh(self) -> None:
        if self.future is None:
            self.future = self.dashboard.executor.submit(self._read)

    def select(self, _event: object = None) -> None:
        if self.busy():
            if self.selection.selected in self.selection.accounts:
                self.account_list.current(
                    list(self.selection.accounts).index(self.selection.selected)
                )
            else:
                self.account_list.set("")
            messagebox.showerror(
                "Account selection",
                "Account changes are blocked while a collector or foreground session is active.",
                parent=self.dashboard.window,
            )
            return
        try:
            ids = list(self.selection.accounts)
            index = self.account_list.current()
            self.selection.select(ids[index] if index >= 0 else None, busy=self.busy())
            if self.selection.remember:
                self.future = self.dashboard.executor.submit(
                    self._read, "remember", self.selection.selected
                )
            if self.dashboard.snapshot is not None:
                self.dashboard.render()
            sync = getattr(self.dashboard, "sync_account_header", None)
            if callable(sync):
                sync()
        except ValueError as exc:
            messagebox.showerror("Account selection", str(exc), parent=self.dashboard.window)

    def set_remember(self) -> None:
        if self.busy():
            self.remember.set(self.selection.remember)
            return
        if self.remember.get() and self.selection.selected is None:
            self.remember.set(False)
            return
        self.selection.remember = self.remember.get()
        self.future = self.dashboard.executor.submit(
            self._read, "remember", self.selection.selected if self.selection.remember else None
        )

    def forget(self) -> None:
        if self.busy() or self.selection.selected is None:
            return
        if messagebox.askyesno(
            "Forget account",
            "Delete the selected credentials from Windows Vault?",
            parent=self.dashboard.window,
        ):
            self.future = self.dashboard.executor.submit(
                self._read, "forget", self.selection.selected
            )

    def entry(self, update: bool) -> None:
        if self.busy() or (update and self.selection.selected is None):
            return
        try:
            self.dashboard.process.account_entry(self.selection.selected if update else None)
            self.dashboard.state.configure(text="Enter credentials only in the operator terminal.")
        except Exception as exc:  # noqa: BLE001
            self.message = f"Account terminal failed: {type(exc).__name__}"

    def start_collection(self) -> None:
        if self.busy() or self.selection.selected is None:
            return
        selected_account = self.selection.selected
        raw_duration = str(self.duration.get()).strip()
        policy_control = getattr(self, "policy_var", None)
        policy_name = policy_control.get() if policy_control is not None else "Continuous Read-Only"
        policy = CONTINUOUS_POLICY if policy_name == "Continuous Read-Only" else LEGACY_POLICY
        if raw_duration.isdigit():
            selected_minutes = int(raw_duration)
            until_stopped = False
        else:
            selected_minutes_opt, until_stopped = policy.parse_choice(raw_duration)
            selected_minutes = selected_minutes_opt if selected_minutes_opt is not None else 0
        target_control = getattr(self, "target_candles", None)
        raw_target = target_control.get().strip() if target_control is not None else ""
        target_eligible: int | None = None
        if raw_target:
            try:
                target_eligible = int(raw_target)
                if target_eligible <= 0:
                    raise ValueError
            except ValueError:
                self.message = (
                    "Collection launch refused: Eligible target must be a positive integer."
                )
                self.dashboard.state.configure(text=self.message)
                return
        try:
            self.dashboard.process.start_collection(
                selected_account,
                selected_minutes,
                policy_name=policy.name,
                until_stopped=until_stopped,
                target_eligible_candles=target_eligible,
            )
            self.dashboard.state.configure(
                text="Extended collection authorized; supervise the console."
            )
        except MarketCloseBeforeDeadlineError as exc:
            durations_str = ", ".join(f"{d}m" for d in exc.fitting_durations)
            hint = (
                f"Shorter supported duration(s) that fit: {durations_str}."
                if exc.fitting_durations
                else "No shorter supported duration fits before closure."
            )
            confirm_msg = (
                f"{exc.reason}\n\n"
                f"{hint}\n\n"
                "Do you want to explicitly authorize a shortened session anyway?\n"
                "It will collect until scheduled market close and finalize cleanly."
            )
            if messagebox.askyesno(
                "Authorize Shortened Collection?",
                confirm_msg,
                parent=self.dashboard.window,
            ):
                try:
                    self.dashboard.process.start_collection(
                        selected_account,
                        selected_minutes,
                        allow_shortened=True,
                        policy_name=policy.name,
                        until_stopped=until_stopped,
                        target_eligible_candles=target_eligible,
                    )
                    self.dashboard.state.configure(
                        text=(
                            f"Shortened collection explicitly authorized: {selected_minutes}m "
                            f"(~{exc.available_minutes}m before close); supervise console."
                        )
                    )
                except Exception as inner_exc:  # noqa: BLE001
                    self.message = f"Collection launch refused: {inner_exc}"
                    self.dashboard.state.configure(text=self.message)
            else:
                self.message = f"Collection cancelled by operator. {hint}"
                self.dashboard.state.configure(text=self.message)
        except ScheduledMarketClosure as exc:
            self.message = f"Market closed: {exc}"
            self.dashboard.state.configure(text=self.message)
        except ValueError as exc:
            self.message = f"Collection launch refused: {exc}"
            self.dashboard.state.configure(text=self.message)
        except Exception as exc:  # noqa: BLE001 - no credential payloads shown
            self.message = f"Collection launch failed: {type(exc).__name__}"
            self.dashboard.state.configure(text=self.message)

    def finished(self) -> None:
        self.selection.finished()
        if self.selection.selected is None:
            self.account_list.set("")
        self.refresh()

    def tick(self) -> None:
        if self.future is not None and self.future.done():
            try:
                result = self.future.result()
                self.vault_available = bool(result.get("vault_available", True))
                if hasattr(self, "vault_status_label"):
                    self.vault_status_label.configure(
                        text=(
                            "Credential Vault: Available (Windows Credential Vault · no plaintext storage)"
                            if self.vault_available
                            else f"Credential Vault: Unavailable — persistent password storage disabled ({result.get('message', '')})"
                        )
                    )
                self.selection.accounts = result["accounts"]
                self.message, self.rows = result["message"], result["library"]
                if not self.loaded:
                    self.selection.selected = result["remembered"]
                self.selection.remember = result["remembered"] is not None
                self.remember.set(self.selection.remember)
                if self.selection.selected not in self.selection.accounts:
                    self.selection.selected = None
                self.account_list["values"] = [
                    f"{label}  [{aid[:8]}]" for aid, label in self.selection.accounts.items()
                ]
                if self.selection.selected is not None:
                    self.account_list.current(
                        list(self.selection.accounts).index(self.selection.selected)
                    )
                else:
                    self.account_list.set("")
                sync = getattr(self.dashboard, "sync_account_header", None)
                if callable(sync):
                    sync()
                self.loaded = True
                data_lib = getattr(self.dashboard, "data_library", None)
                if data_lib is not None and hasattr(data_lib, "refresh"):
                    data_lib.refresh()
                coll_jobs = getattr(self.dashboard, "collection_jobs", None)
                if coll_jobs is not None and hasattr(coll_jobs, "refresh"):
                    coll_jobs.refresh()
                ov_refresh = getattr(self.dashboard, "refresh_overview", None)
                if callable(ov_refresh):
                    ov_refresh()
                if self.dashboard.snapshot is not None:
                    self.dashboard.render()
            except Exception as exc:  # noqa: BLE001
                self.message = f"Offline library failed: {type(exc).__name__}"
            self.future = None
        busy = self.busy()
        vault_available = getattr(self, "vault_available", True)
        for control in [*self.controls, self.remember_button]:
            if not vault_available and self.controls and control is not self.controls[-1]:
                control.state(["disabled"])
            else:
                control.state(["disabled" if busy else "!disabled"])
        self.account_list.configure(state="disabled" if busy else "readonly")
        self.duration.configure(state="disabled" if busy else "readonly")
        self.start_button.state([
            "!disabled" if not busy and self.selection.selected else "disabled"
        ])
        self.stop_button.state([
            "!disabled"
            if self.dashboard.process.child is not None
            and self.dashboard.process.kind == "collector"
            else "disabled"
        ])
        live = self.dashboard.process.live_state()
        is_active = self.dashboard.process.child is not None

        # Determine what to display: active live state vs. historical last-session state.
        # Never blend elapsed/remaining from a completed session with a "live" label.
        if not is_active and not self.dashboard.process.last_state and self.rows:
            # No process running and no cached last_state: show most-recent library row
            # clearly labelled as historical, not as live metrics.
            historical = {**self.rows[0], "connection": "DISCONNECTED"}
            display_state = historical
            session_mode = "historical (last saved)"
        elif not is_active and self.dashboard.process.last_state:
            display_state = self.dashboard.process.last_state
            session_mode = "post-session (final)"
        else:
            display_state = live
            session_mode = "active" if is_active else "idle"

        connection = display_state.get("connection", "DISCONNECTED")
        wallet = display_state.get("wallet_classification", "UNKNOWN")
        selected = self.selection.accounts.get(self.selection.selected or "", "None selected")
        mode = self.dashboard.process.kind if self.dashboard.process.child else "none"
        default_dest = self.dashboard.root / "data/extended_collection"
        destination = display_state.get("destination", default_dest)
        self.account_status.configure(text=self.message + f"\nSelected: {selected}")
        self.account_connection.configure(text=f"{connection} · Wallet: {wallet}")
        total = sum(row["valid_candles"] for row in self.rows if row.get("integrity") != "FAILED")
        self.dashboard.system_status.configure(
            text=(
                f"Account: {selected} · {connection} · "
                f"Observation library: {total} candles (historical jobs and snapshots: Data Library)"
            )
        )

        # Format the last verified candle as human-readable UTC ISO string.
        last_candle_epoch = display_state.get("last_verified_candle")
        if last_candle_epoch is not None:
            try:
                last_candle_str = datetime.fromtimestamp(last_candle_epoch, UTC).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
            except (OSError, OverflowError, ValueError):
                last_candle_str = str(last_candle_epoch)
        else:
            last_candle_str = "none"

        # Distinguish active elapsed/remaining from historical elapsed (which is final/frozen).
        termination = display_state.get("termination_reason", "IN_PROGRESS")
        if is_active:
            elapsed_label = f"Elapsed: {display_state.get('elapsed_seconds', 0):.0f}s"
            remaining_label = f"Remaining: {display_state.get('remaining_seconds', 0):.0f}s"
            ended_label = ""
        else:
            actual_elapsed = display_state.get(
                "actual_elapsed_seconds",
                display_state.get("elapsed_seconds", 0),
            )
            requested = display_state.get(
                "requested_minutes", display_state.get("authorized_minutes", "?")
            )
            ended_at = display_state.get("ended_at_utc", "")
            elapsed_label = f"Actual elapsed: {actual_elapsed:.0f}s (requested: {requested} min)"
            remaining_label = ""
            ended_label = f"Ended: {ended_at}\n" if ended_at else ""

        coverage_note = display_state.get("coverage_note", "")
        self.collector_status.configure(
            text=(
                f"Selected account: {selected}\n"
                f"Connection: {connection} · Wallet: {wallet}\n"
                f"Active mode: {mode} · Session display: {session_mode}\n"
                f"Termination: {termination}\n"
                + ended_label
                + f"{elapsed_label}"
                + (f"  /  {remaining_label}" if remaining_label else "")
                + f"\nValid candles: {display_state.get('valid_candles', 0)}   "
                f"Research eligible: {display_state.get('research_eligible_candles', 0)}   "
                f"Rejected: {display_state.get('rejected_candles', 0)}"
                f"   Duplicates: {display_state.get('duplicate_boundaries', 0)}\n"
                f"Missing boundaries: {display_state.get('missing_boundaries', [])}\n"
                f"Coverage: {display_state.get('coverage', 0):.1%}   "
                f"Connection uptime: {display_state.get('connection_uptime_seconds', 0):.0f}s\n"
                f"Last verified candle: {last_candle_str}\n"
                + (f"Coverage note: {coverage_note}\n" if coverage_note else "")
                + f"Storage: {destination}\n"
                "Source: IQ Option broker quotes · receipt verification in Data Library\n"
                f"Last completed operation: {self.dashboard.last_session or 'none'}"
                + self._format_failure_details(display_state.get("failure_details"))
            )
        )

    @staticmethod
    def _format_failure_details(details: Any) -> str:
        if not isinstance(details, dict):
            return ""
        op = details.get("operation", "unknown")
        exc_type = details.get("exception_type", "unknown")
        res = details.get("resource", "unknown")
        preserved = details.get("preserved_valid_candles", 0)
        action = details.get("recovery_action", "")
        text = (
            f"\nFailure details: operation={op} · error={exc_type} · "
            f"resource={res} · preserved={preserved} candle(s)"
        )
        if action:
            text += f"\nRecovery: {action}"
        return text

    def overview(self) -> str:
        count = sum(row["valid_candles"] for row in self.rows if row.get("integrity") != "FAILED")
        label = self.selection.accounts.get(self.selection.selected or "", "none")
        return (
            f"SELECTED ACCOUNT       {label}\n"
            f"COLLECTION CANDLES     {count} (separate from prospective predictions)\n"
            f"COLLECTOR STATE        {self.dashboard.process.live_state().get('connection')}\n\n"
        )

    @staticmethod
    def library_summary(row: dict[str, Any]) -> str:
        boundaries = row.get("boundaries", [])
        if boundaries:
            try:
                first_utc = datetime.fromtimestamp(boundaries[0], UTC).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
                last_utc = datetime.fromtimestamp(boundaries[-1], UTC).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
                date_range = f"{first_utc}  to  {last_utc}"
            except (OSError, OverflowError, ValueError):
                date_range = f"epochs {boundaries[0]} to {boundaries[-1]}"
        else:
            date_range = "No committed candles"
        termination = row.get("termination_reason", "UNKNOWN")
        coverage_note = row.get("coverage_note", "")
        actual_secs = row.get("actual_elapsed_seconds", row.get("elapsed_seconds", "unknown"))
        req_mins = row.get("requested_minutes", row.get("authorized_minutes", "?"))
        return (
            f"{row['session_id']}  |  {row['integrity']}\n"
            f"  UTC range: {date_range}\n"
            f"  Valid candles: {row['valid_candles']} · Source: {row.get('source', 'UNVERIFIED')}\n"
            f"  Missing: {row.get('missing_boundaries', [])}\n"
            f"  Rejected: {row.get('rejected_candles', 'unknown')} · "
            f"Duplicates: {row.get('duplicate_boundaries', 'unknown')}\n"
            f"  Receipt/file groups verified: {len(row.get('receipts', {}))}\n"
            f"  Uncommitted files: {json.dumps(row.get('uncommitted_files', []))}\n"
            f"  Termination: {termination}\n"
            + (f"  Coverage note: {coverage_note}\n" if coverage_note else "")
            + f"  Wallet: {row.get('wallet_classification', 'UNKNOWN')}\n"
            f"  Ended: {row.get('ended_at_utc', 'unknown')}\n"
            f"  Actual elapsed: {actual_secs}s  (requested: {req_mins} min)\n"
            f"  Storage: {row['destination']}"
        )
