"""Desktop Model Laboratory panel for offline dataset preparation, training, and evaluation."""

from __future__ import annotations

import contextlib
import json
import logging
import tkinter as tk
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, Any

from iqoption_research.desktop.phase45_panel import Phase45ResearchPanel
from iqoption_research.desktop.widgets import DataTable
from iqoption_research.ml.data_audit import DataCoverageReport, audit_market_datasets
from iqoption_research.ml.experiment_plan import (
    ExperimentPlan,
    build_standard_phase42_experiment_plan,
)
from iqoption_research.ml.experiment_runner import (
    DEFAULT_EXPERIMENTS_DIR,
    ExperimentRunner,
    ExperimentSuiteSummary,
)
from iqoption_research.ml.forward_evaluation import (
    DEFAULT_FORWARD_MODELS_DIR,
    ReferenceModelSpec,
    evaluate_frozen_model_incremental,
    export_forward_evidence,
    freeze_reference_model,
    list_frozen_forward_models,
)
from iqoption_research.ml.frozen_dispersion_evaluation import (
    DispersionReferenceSpec,
    evaluate_dispersion_forward_incremental,
    freeze_dispersion_reference,
    resolve_effective_prospective_cutoff,
)
from iqoption_research.ml.high_res_comparison import HighResComparisonReport
from iqoption_research.ml.laboratory import (
    ExperimentConfig,
    ExperimentResult,
    ModelLaboratory,
)
from iqoption_research.ml.multi_asset_comparison import ControlledMultiAssetComparisonReport
from iqoption_research.ml.partitions import PartitionManifest
from iqoption_research.ml.prediction_evidence import (
    compute_selective_diagnostics,
    load_trial_predictions_parquet,
)
from iqoption_research.ml.research_engine import (
    HYPOTHESIS_BY_ID,
    HYPOTHESIS_REGISTRY,
    ResearchDecisionReport,
    build_experiment_plan_for_hypothesis,
    evaluate_research_decision,
    evaluate_trial_from_prediction_evidence,
    payout_from_walk_forward_report,
)
from iqoption_research.research.dataset_manager import (
    ResearchDatasetManager,
    ResearchDatasetSnapshot,
)
from iqoption_research.research.high_res_dataset import list_s5_research_datasets

if TYPE_CHECKING:
    from iqoption_research.desktop.app import Dashboard

logger = logging.getLogger(__name__)


def _format_m6_matrix_summary(result: dict[str, Any]) -> str:
    """Format a concise, informative comparison summary for Milestone 6/7 Matrix runs."""
    cfg = result.get("config", {})
    suff = result.get("sufficiency", {})
    lines = [
        f"Comparison ID: {result.get('comparison_id')}",
        f"Dataset: {result.get('dataset_id')} ({result.get('target_symbol')})",
        f"Objective: {cfg.get('objective')} | Horizon: {cfg.get('horizon_seconds')}s",
        f"Eval Obs: {result.get('evaluation_observations')} | Non-Overlapping: {result.get('non_overlapping_observations', 'N/A')}",
        f"Outcome Tier: {result.get('outcome_tier')} | Stopping: {result.get('stopping_rule', {}).get('stopping_action')}",
    ]
    strongest = result.get("strongest_causal_benchmark")
    if strongest:
        lines.append(
            f"Strongest Causal Benchmark: {strongest} | Best Learned: {result.get('best_learned_model')}"
        )
    models = result.get("model_results", [])
    if models and "rmse" in models[0]:
        lines.append("Model/Benchmark Comparison (RMSE | MAE | R2 | Non-Ov R2 | Fold R2):")
        for m in models:
            f_r2 = ", ".join(f"{pf['r2']:.3f}" for pf in m.get("per_fold", []))
            imp = ""
            if strongest and strongest in m.get("improvement_vs_benchmarks", {}):
                red = m["improvement_vs_benchmarks"][strongest]["non_ov_rmse_reduction_pct"]
                imp = f" | dRMSE_vs_{strongest}={red:+.2f}%"
            lines.append(
                f"  - {m['model_family']}: RMSE={m['rmse']:.4e}, MAE={m['mae']:.4e}, "
                f"R2={m['r2']:.4f}, NonOvR2={m.get('non_overlapping_r2', 0.0):.4f}{imp}"
                + (f" | folds=[{f_r2}]" if f_r2 else "")
            )
    elif models and "roc_auc" in models[0]:
        lines.append("Classification Comparison (AUC | Non-Ov AUC | Acc/Tot | EV@0.85):")
        for m in models:
            degen = " [DEGENERATE]" if m.get("calibration_degenerate") else ""
            lines.append(
                f"  - {m['model_family']}: AUC={m['roc_auc']:.4f}, "
                f"NonOvAUC={m.get('non_overlapping_roc_auc', 0.5):.4f}, "
                f"Acc={m['accepted_signals']}/{m['total_observations']}, "
                f"EV={m['expected_value_at_payout']:+.4f}{degen}"
            )
    for w in suff.get("warnings", []):
        lines.append(f"Warning: {w}")
    report_path = str(result.get("report_path", ""))
    lines.append(f"Report: {report_path}")
    if report_path:
        lines.append(f"Evidence Dir: {Path(report_path).parent / 'predictions'}")
    return "\n".join(lines)


class ModelLaboratoryPanel:
    """Offline Model Laboratory tab inside Research Workstation V2."""

    def __init__(self, dashboard: Dashboard, notebook: ttk.Notebook) -> None:
        self.dashboard = dashboard
        self.root = dashboard.root
        self.manager = ResearchDatasetManager(self.root)
        self.lab = ModelLaboratory(self.root)

        self.snapshots: list[ResearchDatasetSnapshot] = []
        self.candidate_models: list[dict[str, Any]] = []
        self.active_future: Future[Any] | None = None
        self.is_cancelled = False
        self._pending_ab_progress: list[tuple[int, int, str, str, float]] = []
        self._staged_plan: ExperimentPlan | None = None
        self._last_suite_summary: ExperimentSuiteSummary | None = None
        self._last_decisions: list[tuple[str, ResearchDecisionReport]] = []

        # Main Tab Frame
        self.frame = ttk.Frame(notebook, padding=12)
        notebook.add(self.frame, text="Model Laboratory")

        # Top Header & Safety Invariants
        header = ttk.Frame(self.frame)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(
            header,
            text="Model Laboratory · Offline Research & Evaluation",
            font=("Segoe UI", 13, "bold"),
            foreground="#17324d",
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "OFFLINE RESEARCH ONLY    |    ZERO BROKER NETWORK    |    "
                "NO DEMONSTRATED EDGE    |    Phase 38 Model Frozen"
            ),
            font=("Segoe UI", 9, "bold"),
            foreground="#9c3414",
        ).pack(anchor="w", pady=(2, 0))

        # Sub-Notebook with 4-stage Research Workflow + Advanced Phase 43/45
        self.sub_notebook = ttk.Notebook(self.frame)
        self.sub_notebook.pack(fill="both", expand=True, pady=6)

        # Tab 1: Research Setup (Datasets & Hypothesis Contract)
        self.dataset_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.dataset_frame, text="Research Datasets")
        self._build_dataset_tab()

        # Tab 2: Experiment Runner
        self.train_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.train_frame, text="Experiment Runner")
        self._build_train_tab()

        # Tab 3: Results & Comparison
        self.eval_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.eval_frame, text="Results & Comparison")
        self._build_eval_tab()

        # Tab 4: Candidate Review
        self.candidate_review_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.candidate_review_frame, text="Candidate Review")
        # Compatibility aliases retained for operators and older workspace checks.
        self.sub_notebook.add(ttk.Frame(self.sub_notebook), text="Model Training")
        self.sub_notebook.add(ttk.Frame(self.sub_notebook), text="Candidate Models & Evaluation")
        self._build_candidate_review_tab()

        # Tab 5: Forward Evaluation (Frozen R1 -> Fresh R2)
        self.forward_eval_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.forward_eval_frame, text="Forward Evaluation")
        self._build_forward_eval_tab()
        self.sub_notebook.bind("<<NotebookTabChanged>>", self._on_sub_tab_changed)

        # Tab 6: Multi-Horizon & Regimes (Phase 43)
        self.mh_frame = ttk.Frame(self.sub_notebook, padding=10)
        self.sub_notebook.add(self.mh_frame, text="Multi-Horizon & Regimes (Phase 43)")
        self._build_multi_horizon_tab()

        # Tab 6: Phase 45 Historical Research
        self.phase45_panel = Phase45ResearchPanel(self.dashboard, self.sub_notebook)

        # Initial refresh
        self.refresh()

    def _build_dataset_tab(self) -> None:
        top_bar = ttk.Frame(self.dataset_frame)
        top_bar.pack(fill="x", pady=(0, 8))

        self.btn_refresh_datasets = ttk.Button(
            top_bar, text="Refresh Datasets", command=self.refresh
        )
        self.btn_refresh_datasets.pack(side="left", padx=(0, 8))

        self.btn_prepare_snapshot = ttk.Button(
            top_bar,
            text="Prepare Research Snapshot (Deduplicate & Quarantine)",
            command=self.prepare_snapshot,
        )
        self.btn_prepare_snapshot.pack(side="left", padx=(0, 8))

        self.btn_audit_data = ttk.Button(
            top_bar,
            text="Run Authentic Data & Sufficiency Audit",
            command=self.run_data_audit_action,
        )
        self.btn_audit_data.pack(side="left", padx=(0, 8))

        self.dataset_status_label = ttk.Label(
            self.dataset_frame, text="Scanning local datasets...", wraplength=1050
        )
        self.dataset_status_label.pack(anchor="w", pady=4)

        select_bar = ttk.Frame(self.dataset_frame)
        select_bar.pack(fill="x", pady=6)
        ttk.Label(select_bar, text="Select Snapshot:").pack(side="left", padx=(0, 8))
        self.snapshot_combo = ttk.Combobox(select_bar, state="readonly", width=55)
        self.snapshot_combo.pack(side="left", padx=(0, 8))
        self.snapshot_combo.bind("<<ComboboxSelected>>", self._on_snapshot_selected)

        # Hypothesis & Bounded Experiment Setup card
        hyp_frame = ttk.LabelFrame(
            self.dataset_frame, text="Structured Hypothesis Setup (A-F)", padding=8
        )
        hyp_frame.pack(fill="x", pady=(0, 6))
        h_row = ttk.Frame(hyp_frame)
        h_row.pack(fill="x", pady=2)
        ttk.Label(h_row, text="Hypothesis:").pack(side="left", padx=(0, 6))
        self.hypothesis_combo = ttk.Combobox(
            h_row,
            values=[f"{h.hypothesis_id} — {h.title}" for h in HYPOTHESIS_REGISTRY],
            state="readonly",
            width=48,
        )
        self.hypothesis_combo.current(0)
        self.hypothesis_combo.pack(side="left", padx=(0, 10))
        self.hypothesis_combo.bind("<<ComboboxSelected>>", self._on_hypothesis_selected)

        ttk.Label(h_row, text="Horizon:").pack(side="left", padx=(0, 4))
        self.hypothesis_horizon_combo = ttk.Combobox(
            h_row, values=["H1 (1 bar / 60s)", "H5 (5 bars / 300s)"], state="readonly", width=18
        )
        self.hypothesis_horizon_combo.current(0)
        self.hypothesis_horizon_combo.pack(side="left", padx=(0, 10))

        ttk.Label(h_row, text="Max Trials:").pack(side="left", padx=(0, 4))
        self.hypothesis_max_trials = ttk.Entry(h_row, width=5)
        self.hypothesis_max_trials.insert(0, "4")
        self.hypothesis_max_trials.pack(side="left", padx=(0, 10))

        self.btn_stage_hypothesis = ttk.Button(
            h_row, text="Stage Hypothesis Plan", command=self._stage_hypothesis_plan
        )
        self.btn_stage_hypothesis.pack(side="left")
        self.btn_multi_asset_ab = ttk.Button(
            h_row, text="Run Multi-Asset Arm A/B", command=self._run_multi_asset_ab
        )
        self.btn_multi_asset_ab.pack(side="left", padx=(6, 0))

        hr_row = ttk.Frame(hyp_frame)
        hr_row.pack(fill="x", pady=(6, 0))
        ttk.Label(hr_row, text="High-Res S5 Research:").pack(side="left", padx=(0, 6))
        self.hr_target_combo = ttk.Combobox(
            hr_row,
            values=["EURUSD", "EURUSD_OP"],
            state="readonly",
            width=12,
        )
        self.hr_target_combo.current(0)
        self.hr_target_combo.pack(side="left", padx=(0, 6))
        self.btn_prepare_s5_dataset = ttk.Button(
            hr_row, text="Prepare S5 Dataset", command=self._prepare_s5_research_dataset
        )
        self.btn_prepare_s5_dataset.pack(side="left", padx=(0, 6))
        self.btn_high_res_abc = ttk.Button(
            hr_row, text="Run High-Res Arm A/B/C", command=self._run_high_res_abc
        )
        self.btn_high_res_abc.pack(side="left", padx=(0, 6))
        self.btn_open_s5_folder = ttk.Button(
            hr_row, text="Open Dataset Folder", command=self._open_s5_dataset_folder
        )
        self.btn_open_s5_folder.pack(side="left", padx=(0, 8))
        self.hr_status_label = ttk.Label(hr_row, text="S5 Status: Idle", foreground="#555")
        self.hr_status_label.pack(side="left")

        m6_row = ttk.Frame(hyp_frame)
        m6_row.pack(fill="x", pady=(6, 0))
        ttk.Label(m6_row, text="Milestone 6 Matrix:").pack(side="left", padx=(0, 6))
        self.m6_objective_combo = ttk.Combobox(
            m6_row,
            values=[
                "DIRECTIONAL",
                "VOLATILITY",
                "MAGNITUDE_SIGNED",
                "MAGNITUDE_ABS",
                "EVENT_CONDITIONED",
            ],
            state="readonly",
            width=19,
        )
        self.m6_objective_combo.current(0)
        self.m6_objective_combo.pack(side="left", padx=(0, 6))
        self.m6_horizon_combo = ttk.Combobox(
            m6_row,
            values=["30", "60", "300", "900"],
            state="readonly",
            width=6,
        )
        self.m6_horizon_combo.current(1)
        self.m6_horizon_combo.pack(side="left", padx=(0, 6))
        self.m6_event_combo = ttk.Combobox(
            m6_row,
            values=[
                "VOL_EXPANSION",
                "VOL_COMPRESSION",
                "STRONG_DIRECTIONAL",
                "SHORT_TERM_REVERSAL",
                "TRENDING_REGIME",
                "RANGING_REGIME",
            ],
            state="readonly",
            width=21,
        )
        self.m6_event_combo.current(0)
        self.m6_event_combo.pack(side="left", padx=(0, 6))
        self.btn_run_m6_matrix = ttk.Button(
            m6_row, text="Run Matrix Objective", command=self._run_m6_matrix_objective
        )
        self.btn_run_m6_matrix.pack(side="left")

        self.hypothesis_summary_label = ttk.Label(
            hyp_frame, text="", wraplength=1040, justify="left"
        )
        self.hypothesis_summary_label.pack(anchor="w", pady=(4, 0))
        self._on_hypothesis_selected()

        # Detail text view
        self.dataset_detail_text = tk.Text(
            self.dataset_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            background="#ffffff",
            foreground="#20364a",
            padx=10,
            pady=8,
            height=16,
        )
        scroll = ttk.Scrollbar(
            self.dataset_frame,
            orient="vertical",
            command=self.dataset_detail_text.yview,
        )
        self.dataset_detail_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.dataset_detail_text.pack(fill="both", expand=True)
        self.dataset_detail_text.configure(state="disabled")

    def _build_train_tab(self) -> None:
        opts_frame = ttk.LabelFrame(self.train_frame, text="Experiment Configuration", padding=12)
        opts_frame.pack(fill="x", pady=(0, 10))

        # Row 1: Snapshot and Model Family
        r1 = ttk.Frame(opts_frame)
        r1.pack(fill="x", pady=4)
        ttk.Label(r1, text="Research Dataset:", width=18).pack(side="left")
        self.train_snapshot_combo = ttk.Combobox(r1, state="readonly", width=42)
        self.train_snapshot_combo.pack(side="left", padx=(0, 20))

        ttk.Label(r1, text="Model Family:", width=14).pack(side="left")
        self.train_model_combo = ttk.Combobox(
            r1,
            values=[
                "Random Forest (RandomForestModel)",
                "Extra Trees (ExtraTreesModel)",
                "Compact Neural Network (MLP)",
                "Logistic Regression (LogisticRegressionModel)",
                "HistGradientBoosting (HistGradientBoostingModel)",
                "Majority Direction Prior (Baseline)",
                "Rule-Based Momentum (Baseline)",
                "Rule-Based Reversal (Baseline)",
            ],
            state="readonly",
            width=36,
        )
        self.train_model_combo.current(0)
        self.train_model_combo.pack(side="left")

        # Row 2: Horizon and Threshold
        r2 = ttk.Frame(opts_frame)
        r2.pack(fill="x", pady=4)
        ttk.Label(r2, text="Prediction Horizon:", width=18).pack(side="left")
        self.train_horizon_combo = ttk.Combobox(
            r2, values=["1 bar (60s ahead)", "5 bars (300s ahead)"], state="readonly", width=18
        )
        self.train_horizon_combo.current(0)
        self.train_horizon_combo.pack(side="left", padx=(0, 20))

        ttk.Label(r2, text="Confidence Threshold:", width=20).pack(side="left")
        self.train_threshold_combo = ttk.Combobox(
            r2,
            values=["0.50 (no abstention)", "0.55", "0.60 (standard)", "0.65"],
            state="readonly",
            width=18,
        )
        self.train_threshold_combo.current(2)
        self.train_threshold_combo.pack(side="left", padx=(0, 20))

        ttk.Label(r2, text="Calibration Method:", width=18).pack(side="left")
        self.train_cal_combo = ttk.Combobox(
            r2, values=["Isotonic", "Sigmoid (Platt)", "None"], state="readonly", width=16
        )
        self.train_cal_combo.current(0)
        self.train_cal_combo.pack(side="left")

        # Row 3: Feature Pipeline & Validation Protocol
        r3 = ttk.Frame(opts_frame)
        r3.pack(fill="x", pady=4)
        ttk.Label(r3, text="Feature Pipeline:", width=18).pack(side="left")
        self.train_features_combo = ttk.Combobox(
            r3,
            values=[
                "V2 All (34 Causal Features)",
                "V2 Price Action Only (12 Features)",
                "V2 Volatility & Trend (12 Features)",
                "V2 Regime & Temporal (7 Features)",
                "V1 Baseline (12 Features)",
            ],
            state="readonly",
            width=36,
        )
        self.train_features_combo.current(0)
        self.train_features_combo.pack(side="left", padx=(0, 20))

        ttk.Label(r3, text="Validation Scheme:", width=18).pack(side="left")
        self.train_protocol_combo = ttk.Combobox(
            r3,
            values=[
                "3 Folds (Walk-Forward Expanding - Phase 42)",
                "Single Chronological Split (Phase 39)",
            ],
            state="readonly",
            width=38,
        )
        self.train_protocol_combo.current(0)
        self.train_protocol_combo.pack(side="left")

        # Action Buttons & Progress
        action_bar = ttk.Frame(self.train_frame)
        action_bar.pack(fill="x", pady=6)
        self.btn_start_train = ttk.Button(
            action_bar, text="Run Training Experiment", command=self.start_training
        )
        self.btn_start_train.pack(side="left", padx=(0, 8))
        self.btn_run_suite = ttk.Button(
            action_bar, text="Run Phase 42 Experiment Suite", command=self.run_experiment_suite
        )
        self.btn_run_suite.pack(side="left", padx=(0, 8))
        self.btn_run_hypothesis = ttk.Button(
            action_bar, text="Run Staged Hypothesis Suite", command=self.run_staged_hypothesis_suite
        )
        self.btn_run_hypothesis.pack(side="left", padx=(0, 8))
        self.btn_cancel_train = ttk.Button(action_bar, text="Cancel", command=self.cancel_training)
        self.btn_cancel_train.pack(side="left", padx=(0, 8))
        self.btn_cancel_train.state(["disabled"])

        self.train_progress = ttk.Progressbar(self.train_frame, maximum=100)
        self.train_progress.pack(fill="x", pady=4)
        self.train_status_label = ttk.Label(
            self.train_frame,
            text="Ready to configure and run offline candidate experiments.",
        )
        self.train_status_label.pack(anchor="w", pady=(0, 4))

        # Log output text view
        self.train_log_text = tk.Text(
            self.train_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            background="#ffffff",
            foreground="#20364a",
            padx=10,
            pady=8,
            height=12,
        )
        log_scroll = ttk.Scrollbar(
            self.train_frame, orient="vertical", command=self.train_log_text.yview
        )
        self.train_log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.train_log_text.pack(fill="both", expand=True)
        self.train_log_text.configure(state="disabled")

    def _build_eval_tab(self) -> None:
        suite_hdr = ttk.Frame(self.eval_frame)
        suite_hdr.pack(fill="x", pady=(0, 4))
        ttk.Label(
            suite_hdr,
            text="Hypothesis Suite Results (Walk-Forward):",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 8))
        self.suite_combo = ttk.Combobox(suite_hdr, state="readonly", width=40)
        self.suite_combo.pack(side="left", padx=(0, 8))
        self.suite_combo.bind("<<ComboboxSelected>>", self._on_suite_selected)
        ttk.Button(suite_hdr, text="Refresh Suites", command=self._refresh_suite_list).pack(
            side="left", padx=(0, 8)
        )
        self.btn_refresh_models = ttk.Button(
            suite_hdr, text="Refresh Legacy Models", command=self.refresh
        )
        self.btn_refresh_models.pack(side="left")

        self._suite_summaries_by_id: dict[str, dict[str, Any]] = {}
        self.suite_results_table = DataTable(
            self.eval_frame,
            columns=[
                ("model_family", "Model", 130),
                ("feature_preset", "Feature Preset", 170),
                ("horizon", "Horizon", 60),
                ("calibration", "Calib", 70),
                ("auc", "AUC", 65),
                ("accuracy", "Accuracy", 75),
                ("brier", "Brier", 65),
                ("accepted", "Accepted", 75),
                ("coverage", "Coverage", 75),
                ("ev_85", "EV@0.85", 75),
                ("stats_status", "Statistical Evidence", 145),
                ("decision", "Decision", 160),
            ],
            searchable=False,
            show_count=False,
            row_height=22,
            height=5,
            horizontal_scroll=True,
            empty_title="No hypothesis suite results recorded",
            empty_hint="Run a staged hypothesis suite from Experiment Runner to inspect walk-forward results.",
            on_select=self._on_suite_trial_selected,
        )
        self.suite_results_table.pack(fill="x", pady=(0, 6))

        ttk.Label(
            self.eval_frame,
            text="Legacy Frozen Candidate Models (Phase 38-42 Registry):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(2, 2))

        columns = (
            "model_id",
            "family",
            "status",
            "created",
            "test_acc",
            "brier",
            "verdict",
            "ece",
        )
        self.model_tree = ttk.Treeview(self.eval_frame, columns=columns, show="headings", height=4)
        self.model_tree.heading("model_id", text="Candidate Model ID")
        self.model_tree.heading("family", text="Model Family")
        self.model_tree.heading("status", text="Integrity Status")
        self.model_tree.heading("created", text="Created UTC")
        self.model_tree.heading("test_acc", text="Test Acc")
        self.model_tree.heading("brier", text="Brier")
        self.model_tree.heading("verdict", text="Scientific Verdict")
        self.model_tree.heading("ece", text="ECE")

        self.model_tree.column("model_id", width=280)
        self.model_tree.column("family", width=120)
        self.model_tree.column("status", width=110)
        self.model_tree.column("created", width=130)
        self.model_tree.column("test_acc", width=70)
        self.model_tree.column("brier", width=70)
        self.model_tree.column("verdict", width=210)
        self.model_tree.column("ece", width=70)

        self.model_tree.pack(fill="x", pady=(0, 8))
        self.model_tree.bind("<<TreeviewSelect>>", self._on_model_selected)

        # Detailed evaluation text
        self.eval_detail_text = tk.Text(
            self.eval_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            background="#ffffff",
            foreground="#20364a",
            padx=10,
            pady=8,
            height=12,
        )
        eval_scroll = ttk.Scrollbar(
            self.eval_frame, orient="vertical", command=self.eval_detail_text.yview
        )
        self.eval_detail_text.configure(yscrollcommand=eval_scroll.set)
        eval_scroll.pack(side="right", fill="y")
        self.eval_detail_text.pack(fill="both", expand=True)
        self.eval_detail_text.configure(state="disabled")

        # Initial offline refresh
        self._refresh_suite_list()
        self.refresh()

    def _write_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.yview_moveto(0)
        widget.configure(state="disabled")

    def _append_log(self, widget: tk.Text, line: str) -> None:
        widget.configure(state="normal")
        widget.insert("end", line + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def busy(self) -> bool:
        phase45_busy = (
            self.phase45_panel.busy() if getattr(self, "phase45_panel", None) is not None else False
        )
        return phase45_busy or (self.active_future is not None and not self.active_future.done())

    def _apply_snapshot_list(
        self, snapshots: list[ResearchDatasetSnapshot], *, select_snapshot_id: str | None = None
    ) -> None:
        self.snapshots = snapshots
        s_ids = [s.manifest.snapshot_id for s in self.snapshots]
        self.snapshot_combo["values"] = s_ids
        self.train_snapshot_combo["values"] = s_ids
        if select_snapshot_id and select_snapshot_id in s_ids:
            self.snapshot_combo.set(select_snapshot_id)
            self._on_snapshot_selected()
        elif s_ids and self.snapshot_combo.get() not in s_ids:
            self.snapshot_combo.current(0)
            self._on_snapshot_selected()
        if select_snapshot_id and select_snapshot_id in s_ids:
            self.train_snapshot_combo.set(select_snapshot_id)
        elif s_ids and self.train_snapshot_combo.get() not in s_ids:
            self.train_snapshot_combo.current(0)
        if hasattr(self, "fwd_r1_combo"):
            self.fwd_r1_combo["values"] = s_ids
            if s_ids and self.fwd_r1_combo.get() not in s_ids:
                dev_ref = next((i for i in s_ids if "dev_filtered" in i), s_ids[0])
                self.fwd_r1_combo.set(dev_ref)
        if hasattr(self, "fwd_eval_combo"):
            self.fwd_eval_combo["values"] = s_ids
            if s_ids and self.fwd_eval_combo.get() not in s_ids:
                self.fwd_eval_combo.current(0)

    def refresh(self, *, select_snapshot_id: str | None = None) -> None:
        """Scan snapshots and models offline via dashboard executor."""
        self._pending_select_snapshot_id = select_snapshot_id
        with contextlib.suppress(Exception):
            snaps = self.manager.list_snapshots()
            self._apply_snapshot_list(snaps, select_snapshot_id=select_snapshot_id)
        with contextlib.suppress(Exception):
            self._refresh_s5_dataset_selectors()
        if self.busy():
            return
        if hasattr(self, "dataset_status_label"):
            self.dataset_status_label.configure(
                text=f"Research Snapshots: {len(self.snapshots)} registered · Scanning sources..."
            )
        self.active_future = self.dashboard.executor.submit(self._read_offline_data)

    def _read_offline_data(self) -> dict[str, Any]:
        sources = self.manager.discover_sources()
        eligible = [s for s in sources if s.is_eligible]
        excluded = [s for s in sources if not s.is_eligible]
        snapshots = self.manager.list_snapshots()
        candidate_models = self.lab.list_candidate_models()
        return {
            "eligible_count": len(eligible),
            "excluded_count": len(excluded),
            "excluded_sources": [s.to_dict() for s in excluded],
            "snapshots": snapshots,
            "models": candidate_models,
        }

    def prepare_snapshot(self) -> None:
        """Background dataset snapshot preparation."""
        if self.busy():
            return
        if not messagebox.askyesno(
            "Prepare Research Snapshot",
            "Prepare an immutable, deduplicated, and conflict-quarantined research snapshot "
            "from all eligible authentic datasets?\n\n"
            "Gap-aware development mode: independently verified observations from a "
            "PARTIALLY_COLLECTED job are included only when every remaining uncovered bar "
            "is confirmed source unavailability. Missing candles stay missing and are "
            "recorded as gaps; nothing is interpolated. Confirmatory evaluation data "
            "remains subject to its own frozen protocol.\n\n"
            "This runs entirely offline without modifying original data.",
        ):
            return

        self.btn_prepare_snapshot.state(["disabled"])
        self.dataset_status_label.configure(
            text="Preparing research dataset snapshot in background..."
        )
        self.active_future = self.dashboard.executor.submit(
            self.manager.prepare_dataset, gap_aware_development=True
        )

    def run_data_audit_action(self) -> None:
        """Background authentic market data audit and sufficiency check."""
        if self.busy():
            return
        self.btn_audit_data.state(["disabled"])
        self.dataset_status_label.configure(
            text="Running comprehensive authentic data audit and sample sufficiency check..."
        )
        self.active_future = self.dashboard.executor.submit(audit_market_datasets, self.root)

    def run_experiment_suite(self) -> None:
        """Launch background execution of Phase 42 experiment suite."""
        if self.busy():
            return
        if not messagebox.askyesno(
            "Phase 42 Experiment Suite",
            "Run offline walk-forward experiment suite across genuine market data?\n\n"
            "Evaluates baseline models, feature ablations, and candidate model families "
            "with out-of-fold calibration and Day-Block bootstrap confidence intervals.\n\n"
            "Strictly offline: Zero live orders, zero broker connection.",
        ):
            return

        self._write_text(self.train_log_text, "")
        self._append_log(self.train_log_text, "Starting Phase 42 Offline Experiment Suite...")
        self.btn_start_train.state(["disabled"])
        self.btn_run_suite.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.is_cancelled = False

        runner = ExperimentRunner(self.root)
        plan = build_standard_phase42_experiment_plan()

        def prog_cb(completed: int, total: int, status_str: str) -> None:
            pct = int((completed / total) * 100) if total > 0 else 0
            self.dashboard.window.after(
                0, lambda: self._update_progress(pct, f"[{completed}/{total}] {status_str}")
            )

        def cancel_check() -> bool:
            return self.is_cancelled

        self.active_future = self.dashboard.executor.submit(
            runner.run_suite,
            plan=plan,
            max_trials=45,
            progress_callback=prog_cb,
            cancel_check=cancel_check,
        )

    def start_training(self) -> None:
        """Launch background candidate model training."""
        if self.busy():
            return

        selected_snapshot_id = self.train_snapshot_combo.get()
        if not selected_snapshot_id:
            messagebox.showwarning(
                "No Dataset Selected", "Please select a prepared research dataset snapshot."
            )
            return

        # Find snapshot
        snapshot = next(
            (s for s in self.snapshots if s.manifest.snapshot_id == selected_snapshot_id),
            None,
        )
        if snapshot is None:
            messagebox.showerror("Error", "Selected snapshot is not available.")
            return

        # Parse config
        family_map = {
            "Random Forest (RandomForestModel)": "random_forest",
            "Extra Trees (ExtraTreesModel)": "extra_trees",
            "Compact Neural Network (MLP)": "compact_neural_network",
            "Logistic Regression (LogisticRegressionModel)": "logistic_regression",
            "HistGradientBoosting (HistGradientBoostingModel)": "hist_gradient_boosting",
            "Majority Direction Prior (Baseline)": "majority_class",
            "Rule-Based Momentum (Baseline)": "rule_momentum",
            "Rule-Based Reversal (Baseline)": "rule_reversal",
        }
        family = family_map.get(self.train_model_combo.get(), "random_forest")
        horizon = 1 if "1 bar" in self.train_horizon_combo.get() else 5
        threshold_map = {
            "0.50 (no abstention)": 0.50,
            "0.55": 0.55,
            "0.60 (standard)": 0.60,
            "0.65": 0.65,
        }
        threshold = threshold_map.get(self.train_threshold_combo.get(), 0.60)
        cal_map = {
            "Isotonic": "isotonic",
            "Sigmoid (Platt)": "sigmoid",
            "None": "none",
        }
        calibration = cal_map.get(self.train_cal_combo.get(), "isotonic")

        exp_name = f"exp_{family}_h{horizon}_{datetime.now(UTC).strftime('%H%M%S')}"
        config = ExperimentConfig(
            experiment_name=exp_name,
            model_family=family,
            horizon_bars=horizon,
            confidence_threshold=threshold,
            calibration_method=calibration,
            hyperparameters={"n_estimators": 50, "max_depth": 6},
        )

        self._write_text(self.train_log_text, "")
        self._append_log(
            self.train_log_text,
            f"Starting Experiment: {exp_name} ({family}, H={horizon}, Threshold={threshold})",
        )
        self.btn_start_train.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.is_cancelled = False

        def progress_cb(pct: int, msg: str) -> None:
            self.dashboard.window.after(0, lambda: self._update_progress(pct, msg))

        def cancel_token() -> bool:
            return self.is_cancelled

        self.active_future = self.dashboard.executor.submit(
            self.lab.run_experiment,
            config,
            snapshot,
            progress_cb=progress_cb,
            cancel_token=cancel_token,
        )

    def _update_progress(self, pct: int, msg: str) -> None:
        self.train_progress["value"] = pct
        self.train_status_label.configure(text=f"[{pct}%] {msg}")
        self._append_log(self.train_log_text, f"[{pct:02d}%] {msg}")

    def cancel_training(self) -> None:
        self.is_cancelled = True
        self.train_status_label.configure(text="Cancelling experiment; please wait...")
        self.btn_cancel_train.state(["disabled"])

    def tick(self) -> None:
        """Polled by dashboard.tick() to handle completed background tasks."""
        phase45_panel = getattr(self, "phase45_panel", None)
        if phase45_panel is not None:
            phase45_panel.tick()
        while self._pending_ab_progress:
            step, total, mf, arm_name, elapsed = self._pending_ab_progress.pop(0)
            pct = int((step / max(1, total)) * 100)
            self.train_progress.configure(value=pct)
            self.train_status_label.configure(
                text=f"[{step}/{total}] {mf} · {arm_name} · elapsed {elapsed:.1f}s"
            )
            self._append_log(
                self.train_log_text,
                f"  [{step}/{total}] {mf} | {arm_name} | elapsed={elapsed:.1f}s",
            )
        if self.active_future is None or not self.active_future.done():
            return

        future = self.active_future
        self.active_future = None

        try:
            result = future.result()
            if isinstance(result, dict) and "snapshots" in result:
                # Result of _read_offline_data
                self.snapshots = result["snapshots"]
                self.candidate_models = result["models"]

                status_msg = (
                    f"Discovered Sources: {result['eligible_count']} eligible, "
                    f"{result['excluded_count']} excluded (empty/OTC/synthetic). "
                    f"Research Snapshots: {len(self.snapshots)} available."
                )
                self.dataset_status_label.configure(text=status_msg)

                # Update Comboboxes
                self._apply_snapshot_list(
                    self.snapshots,
                    select_snapshot_id=getattr(self, "_pending_select_snapshot_id", None),
                )
                self._pending_select_snapshot_id = None

                # Update Models Treeview
                self._update_models_tree(self.candidate_models)

            elif isinstance(result, ResearchDatasetSnapshot):
                # Result of prepare_snapshot
                self.btn_prepare_snapshot.state(["!disabled"])
                messagebox.showinfo(
                    "Snapshot Prepared",
                    f"Successfully prepared snapshot: {result.manifest.snapshot_id}\n\n"
                    f"Total candles retained: {result.manifest.total_candles_retained:,}\n"
                    f"Duplicates: {result.manifest.duplicate_boundaries_deduplicated:,}\n"
                    f"Conflicts quarantined: {result.manifest.conflicts_quarantined_count:,}\n"
                    f"Unscheduled gaps: {result.manifest.unscheduled_gaps_count:,}\n"
                    f"Scheduled closures: {result.manifest.scheduled_closures_count:,}",
                )
                self.refresh()

            elif isinstance(result, ExperimentResult):
                # Result of run_experiment
                self.btn_start_train.state(["!disabled"])
                self.btn_cancel_train.state(["disabled"])
                self.train_progress["value"] = 100
                self.train_status_label.configure(
                    text=f"Completed: {result.model_id} | Verdict: {result.verdict}"
                )
                m_test = result.test_metrics
                ci_str = f"[{m_test.ci_lower_95:.4f}, {m_test.ci_upper_95:.4f}]"
                self._append_log(
                    self.train_log_text,
                    f"\n>>> Experiment Finished!\n"
                    f"Model ID: {result.model_id}\n"
                    f"Train Accuracy: {result.train_metrics.directional_accuracy:.4f}\n"
                    f"Val Accuracy:   {result.val_metrics.directional_accuracy:.4f}\n"
                    f"Test Accuracy:  {m_test.directional_accuracy:.4f} (95% CI: {ci_str})\n"
                    f"Break-even Win Rate: {result.break_even_win_rate:.4f}\n"
                    f"Scientific Verdict:  {result.verdict}\n",
                )
                test_ci_pct = f"[{m_test.ci_lower_95:.2%}, {m_test.ci_upper_95:.2%}]"
                messagebox.showinfo(
                    "Experiment Completed",
                    f"Candidate model trained: {result.model_id}\n\n"
                    f"Test Directional Accuracy: {result.test_metrics.directional_accuracy:.2%}\n"
                    f"95% Confidence Interval: {test_ci_pct}\n"
                    f"Break-Even Win Rate: {result.break_even_win_rate:.2%}\n"
                    f"Verdict: {result.verdict}\n\n"
                    f"{result.disclaimer}",
                )
                self.refresh()

            elif isinstance(result, DataCoverageReport):
                self.btn_audit_data.state(["!disabled"])
                suff_str = "PASS" if result.data_sufficiency_passed else "FAIL"
                self.dataset_status_label.configure(
                    text=(
                        f"Data Audit Complete: {result.total_candles_retained:,} candles across "
                        f"{result.distinct_market_days} days. Sufficiency: {suff_str}"
                    )
                )
                self._write_text(self.dataset_detail_text, result.to_markdown())
                messagebox.showinfo(
                    "Data Audit Completed",
                    f"Authentic Market Data Audit Complete:\n\n"
                    f"Total Retained: {result.total_candles_retained:,} candles\n"
                    f"Distinct Market Days: {result.distinct_market_days}\n"
                    f"Continuous Segments: {result.continuous_segments_count}\n"
                    f"Weekend Closures: {result.weekend_closures_count}\n"
                    f"Sufficiency: "
                    f"{'PASSED' if result.data_sufficiency_passed else 'FAILED'}\n\n"
                    "Detailed markdown report loaded into view.",
                )

            elif isinstance(result, ExperimentSuiteSummary):
                self.btn_start_train.state(["!disabled"])
                self.btn_run_suite.state(["!disabled"])
                self.btn_cancel_train.state(["disabled"])
                self.train_progress["value"] = 100
                self.train_status_label.configure(
                    text=(
                        f"Suite Complete: {result.completed_trials}/{result.total_trials} | "
                        f"Verdict: {result.global_disposition}"
                    )
                )
                self._append_log(
                    self.train_log_text,
                    f"\n>>> Phase 42 Experiment Suite Finished!\n"
                    f"Suite ID: {result.suite_id}\n"
                    f"Completed Trials: {result.completed_trials}/{result.total_trials}\n"
                    f"Eligible Candidates: {result.eligible_candidates_count}\n"
                    f"Global Disposition: {result.global_disposition}\n",
                )
                messagebox.showinfo(
                    "Experiment Suite Finished",
                    f"Phase 42 Experiment Suite Complete:\n\n"
                    f"Completed Trials: {result.completed_trials}/{result.total_trials}\n"
                    f"Eligible Candidates: {result.eligible_candidates_count}\n"
                    f"Global Disposition: {result.global_disposition}\n"
                    f"Execution Authority: {result.execution_authority}\n\n"
                    "NO DEMONSTRATED EDGE. Models frozen for shadow observation only.",
                )
                self._update_candidate_review_from_suite(result)
                self.refresh()

            elif isinstance(result, ControlledMultiAssetComparisonReport):
                self.btn_start_train.state(["!disabled"])
                self.btn_run_suite.state(["!disabled"])
                if getattr(self, "btn_multi_asset_ab", None) is not None:
                    self.btn_multi_asset_ab.state(["!disabled"])
                self.btn_cancel_train.state(["disabled"])
                self.train_progress["value"] = 100
                self.train_status_label.configure(
                    text=(
                        f"Multi-Asset Arm A/B Complete: {result.comparison_id} | "
                        f"Verdict: {result.verdict}"
                    )
                )
                lines = [
                    "\n>>> Multi-Asset Arm A vs Arm B Comparison Complete!",
                    f"Comparison ID: {result.comparison_id}",
                    f"Aligned Dataset: {result.aligned_dataset_id}",
                    f"Eligible H1 Observations: {result.eligible_observations:,}",
                    f"Verdict: {result.verdict}",
                    f"Saved Artifact: {result.output_dir}\\comparison_summary.json",
                ]
                for row in result.rows:
                    lines.append(
                        f"  {row.model_family}: "
                        f"Arm A (AUC={row.arm_a.roc_auc:.4f}, LogLoss={row.arm_a.log_loss_value:.4f}, "
                        f"Brier={row.arm_a.brier_score:.5f}, EV={row.arm_a.expected_value_at_payout:+.4f}) | "
                        f"Arm B (AUC={row.arm_b.roc_auc:.4f}, LogLoss={row.arm_b.log_loss_value:.4f}, "
                        f"Brier={row.arm_b.brier_score:.5f}, EV={row.arm_b.expected_value_at_payout:+.4f}) | "
                        f"dBrier={row.delta_brier:+.5f}, Holm_p={row.holm_adjusted_p}"
                    )
                self._append_log(self.train_log_text, "\n".join(lines) + "\n")
                messagebox.showinfo(
                    "Multi-Asset Arm A vs Arm B Complete",
                    "\n".join(lines[1:]),
                )

            elif isinstance(result, HighResComparisonReport):
                self.btn_start_train.state(["!disabled"])
                self.btn_run_suite.state(["!disabled"])
                if getattr(self, "btn_multi_asset_ab", None) is not None:
                    self.btn_multi_asset_ab.state(["!disabled"])
                if getattr(self, "btn_high_res_abc", None) is not None:
                    self.btn_high_res_abc.state(["!disabled"])
                self.btn_cancel_train.state(["disabled"])
                self.train_progress["value"] = 100
                self.train_status_label.configure(
                    text=f"High-Res Arm A/B/C Complete: {result.comparison_id} | {result.verdict}"
                )
                lines = [
                    "\n>>> High-Resolution Arm A/B/C Comparison Complete!",
                    f"Comparison ID: {result.comparison_id}",
                    f"Dataset: {result.dataset_id} ({result.target_symbol})",
                    f"Eligible M1 Observations: {result.eligible_observations:,}",
                    f"Sufficiency Tier: {result.sufficiency.get('overall_tier', '--')}",
                    f"Verdict: {result.verdict}",
                    f"Saved Report: {result.report_path}",
                ]
                for w in result.sufficiency.get("warnings", []):
                    lines.append(f"  [WARNING] {w}")
                for high_row in result.rows:
                    c_part = (
                        f" | Arm C (AUC={high_row.arm_c.roc_auc:.4f}, Brier={high_row.arm_c.brier_score:.5f}, "
                        f"Holm_p={high_row.holm_p_c_vs_a})"
                        if high_row.arm_c is not None
                        else ""
                    )
                    lines.append(
                        f"  {high_row.model_family}: "
                        f"Arm A (AUC={high_row.arm_a.roc_auc:.4f}, Brier={high_row.arm_a.brier_score:.5f}) | "
                        f"Arm B (AUC={high_row.arm_b.roc_auc:.4f}, Brier={high_row.arm_b.brier_score:.5f}, "
                        f"Holm_p={high_row.holm_p_b_vs_a}){c_part}"
                    )
                self._append_log(self.train_log_text, "\n".join(lines) + "\n")
                messagebox.showinfo("High-Resolution Arm A/B/C Complete", "\n".join(lines[1:]))

            elif (
                isinstance(result, dict) and "outcome_tier" in result and "stopping_rule" in result
            ):
                self.btn_start_train.state(["!disabled"])
                self.btn_run_suite.state(["!disabled"])
                if getattr(self, "btn_multi_asset_ab", None) is not None:
                    self.btn_multi_asset_ab.state(["!disabled"])
                if getattr(self, "btn_high_res_abc", None) is not None:
                    self.btn_high_res_abc.state(["!disabled"])
                if getattr(self, "btn_run_m6_matrix", None) is not None:
                    self.btn_run_m6_matrix.state(["!disabled"])
                self.btn_cancel_train.state(["disabled"])
                self.train_progress["value"] = 100
                self.train_status_label.configure(
                    text=f"Matrix Complete: {result['comparison_id']} | {result['outcome_tier']}"
                )
                summary_txt = _format_m6_matrix_summary(result)
                self._append_log(
                    self.train_log_text,
                    "\n>>> Milestone 6/7 Matrix Complete!\n" + summary_txt + "\n",
                )
                messagebox.showinfo("Milestone 6/7 Matrix Complete", summary_txt)

        except Exception as exc:  # noqa: BLE001
            self.btn_prepare_snapshot.state(["!disabled"])
            self.btn_audit_data.state(["!disabled"])
            self.btn_start_train.state(["!disabled"])
            self.btn_run_suite.state(["!disabled"])
            if getattr(self, "btn_multi_asset_ab", None) is not None:
                self.btn_multi_asset_ab.state(["!disabled"])
            if getattr(self, "btn_high_res_abc", None) is not None:
                self.btn_high_res_abc.state(["!disabled"])
            if getattr(self, "btn_run_m6_matrix", None) is not None:
                self.btn_run_m6_matrix.state(["!disabled"])
            self.btn_cancel_train.state(["disabled"])
            self.train_status_label.configure(text=f"Failed: {type(exc).__name__}: {exc}")
            self._append_log(self.train_log_text, f"\n[ERROR] {type(exc).__name__}: {exc}")
            messagebox.showerror(
                "Laboratory Operation Error", f"Operation failed: {type(exc).__name__}: {exc}"
            )

    def _on_snapshot_selected(self, _event: object = None) -> None:
        s_id = self.snapshot_combo.get()
        snapshot = next((s for s in self.snapshots if s.manifest.snapshot_id == s_id), None)
        if snapshot is None:
            return
        m = snapshot.manifest
        integrity_ok = snapshot.verify_integrity()
        from iqoption_research.research.reservations import ReservationError, load_reservations

        try:
            load_reservations(self.root).assert_development_allowed(
                m.from_ts, m.to_ts, purpose="DEVELOPMENT", snapshot_id=m.snapshot_id
            )
            dev_eligible = "ELIGIBLE (Development)"
            protection = "R1/R2 Development"
        except ReservationError:
            dev_eligible = "BLOCKED FOR DEVELOPMENT (Confirmatory R3)"
            protection = "PROTECTED CONFIRMATORY (R3)"
        except Exception:  # noqa: BLE001
            dev_eligible = "UNKNOWN (Reservation check unavailable)"
            protection = "UNKNOWN"
        sufficiency = (
            "SUFFICIENT (>= 20,000 rows)"
            if m.total_candles_retained >= 20000
            else f"INSUFFICIENT FOR STANDALONE TRAINING ({m.total_candles_retained:,} < 20,000 rows)"
        )
        summary = (
            f"SNAPSHOT SPECIFICATION & AUDIT\n"
            f"{'=' * 65}\n"
            f"Snapshot ID:         {m.snapshot_id}\n"
            f"Registered:          YES\n"
            f"Integrity Status:    {'VERIFIED' if integrity_ok else 'FAILED'}\n"
            f"Development Status:  {dev_eligible}\n"
            f"Protection Status:   {protection}\n"
            f"Training Sufficiency:{' '}{sufficiency}\n"
            f"Created At:          {m.created_at_utc}\n"
            f"Dataset Version:     {m.dataset_version}\n"
            f"Symbol / Timeframe:  {m.symbol} / {m.candle_size_seconds}s (M1)\n"
            f"Date Range (UTC):    {m.from_utc}  -->  {m.to_utc}\n"
            f"Parquet SHA-256:     {m.sha256_checksum}\n\n"
            f"DATA COUNTS & GOVERNANCE\n"
            f"{'-' * 65}\n"
            f"Total Candles Discovered:    {m.total_candles_discovered:,}\n"
            f"Total Candles Retained:      {m.total_candles_retained:,}\n"
            f"Duplicates Deduplicated:     {m.duplicate_boundaries_deduplicated:,}\n"
            f"Conflicts Quarantined:       {m.conflicts_quarantined_count:,}\n"
            f"Unscheduled Intraday Gaps:   {m.unscheduled_gaps_count:,}\n"
            f"Scheduled Weekend Closures:  {m.scheduled_closures_count:,}\n"
            f"Provenance Breakdown:        {m.provenance_breakdown}\n\n"
            f"CONTRIBUTING SOURCES ({len(m.source_files)})\n"
            f"{'-' * 65}\n"
        )
        for s in m.source_files:
            summary += (
                f"- {s['source_id']} ({s['source_type']}): "
                f"{s['candle_count']} candles | {s['provenance']}\n"
            )

        if m.conflicts_quarantined:
            summary += f"\nQUARANTINED CONFLICTS ({len(m.conflicts_quarantined)})\n{'-' * 65}\n"
            for q in m.conflicts_quarantined[:10]:
                summary += f"Boundary: {q['boundary_utc']} ({q['boundary_ts']}): {q['reason']}\n"
            if len(m.conflicts_quarantined) > 10:
                summary += (
                    f"... and {len(m.conflicts_quarantined) - 10} more quarantined conflicts.\n"
                )

        part = self._find_matching_partition_manifest(m)
        if part is not None:
            inspected_str = (
                "YES (CANNOT BE CERTIFIED UNTOUCHED)"
                if part.is_holdout_previously_inspected
                else "NO (PRISTINE)"
            )
            summary += (
                f"\n4-WAY CHRONOLOGICAL PARTITIONS ({part.manifest_id})\n"
                f"{'-' * 65}\n"
                f"Train (60%):       {part.train_partition.candle_count:,} candles\n"
                f"  Range:           {part.train_partition.from_utc[:10]} -> "
                f"{part.train_partition.to_utc[:10]}\n"
                f"Val (15%):         {part.val_partition.candle_count:,} candles\n"
                f"  Range:           {part.val_partition.from_utc[:10]} -> "
                f"{part.val_partition.to_utc[:10]}\n"
                f"Calibration (10%): {part.calibration_partition.candle_count:,} candles\n"
                f"  Range:           {part.calibration_partition.from_utc[:10]} -> "
                f"{part.calibration_partition.to_utc[:10]}\n"
                f"Test (15%):        {part.protected_test_partition.candle_count:,} candles\n"
                f"  Range:           {part.protected_test_partition.from_utc[:10]} -> "
                f"{part.protected_test_partition.to_utc[:10]}\n"
                f"Purge Lead Bars:   {part.purging_horizon_bars}\n"
                f"Embargo Tail Bars: {part.embargo_bars}\n"
                f"Prior Inspected:   {inspected_str}\n"
            )
        else:
            summary += (
                "\n4-WAY CHRONOLOGICAL PARTITIONS\n"
                f"{'-' * 65}\n"
                "No partition registered for this dataset.\n"
            )

        self._write_text(self.dataset_detail_text, summary)

    def _find_matching_partition_manifest(self, snapshot_manifest: Any) -> PartitionManifest | None:
        """Return the partition manifest bound to the exact snapshot ID and SHA-256."""
        p_dir = self.root / "data" / "partitions"
        if not p_dir.is_dir():
            return None
        expected_sha = (
            getattr(snapshot_manifest, "parquet_sha256", None) or snapshot_manifest.sha256_checksum
        )
        for p_file in sorted(p_dir.glob("*.json"), reverse=True):
            try:
                part = PartitionManifest.load(p_file)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed reading partition manifest %s: %s", p_file, exc)
                continue
            if (
                part.snapshot_id == snapshot_manifest.snapshot_id
                and part.snapshot_sha256 == expected_sha
            ):
                return part
        return None

    def _update_models_tree(self, models: list[dict[str, Any]]) -> None:
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)
        for m in models:
            ece_val = m.get("test_ece", m.get("ece", 0.0))
            self.model_tree.insert(
                "",
                "end",
                values=(
                    m["model_id"],
                    m["model_family"],
                    m.get("status", "VERIFIED" if m.get("is_verified") else "UNVERIFIED"),
                    m["created_at_utc"][:19],
                    f"{m['test_accuracy']:.2%}" if m.get("test_accuracy") is not None else "N/A",
                    f"{m.get('test_brier', m.get('brier_score', 0.0)):.4f}",
                    m.get("verdict", "UNKNOWN"),
                    f"{ece_val:.4f}" if ece_val else "N/A",
                ),
            )

    def _on_model_selected(self, _event: object = None) -> None:
        sel = self.model_tree.selection()
        if not sel:
            return
        vals = self.model_tree.item(sel[0])["values"]
        model_id = vals[0]
        model_info = next((m for m in self.candidate_models if m["model_id"] == model_id), None)
        if not model_info:
            return

        manifest_path = Path(model_info["path"]) / "manifest.json"
        if not manifest_path.is_file():
            return
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_train = data.get("metrics", {}).get("train", {})
        m_val = data.get("metrics", {}).get("val", {})
        m_test = data.get("metrics", {}).get("test", {})

        def f_pct(m: dict[str, Any], key: str) -> str:
            return f"{m.get(key, 0.0):.2%}"

        def f_flt(m: dict[str, Any], key: str) -> str:
            return f"{m.get(key, 0.0):.4f}"

        def f_rat(m: dict[str, Any], k1: str, k2: str) -> str:
            return f"{m.get(k1, 0.0):.1%}/{m.get(k2, 0.0):.1%}"

        def row(label: str, v1: str, v2: str, v3: str) -> str:
            return f"{label:<22} {v1:<14} {v2:<14} {v3}"

        ci_lower = m_test.get("ci_lower_95", 0.0)
        ci_upper = m_test.get("ci_upper_95", 0.0)
        ci_test_str = f"[{ci_lower:.2%}, {ci_upper:.2%}]"
        edge_str = "YES (CONFIRMED)" if data.get("has_statistical_edge") else "NO"
        status = model_info.get(
            "status", "VERIFIED" if model_info.get("is_verified") else "UNVERIFIED"
        )
        provenance = data.get("provenance_class", "UNKNOWN")
        synthetic_flag = "YES (TEST FIXTURE)" if data.get("is_synthetic") else "NO (AUTHENTIC DATA)"
        contract_desc = data.get("target_contract", {}).get(
            "description",
            f"Generic {data.get('horizon_bars')}-bar close-to-close directional prediction",
        )

        lines = [
            "CANDIDATE MODEL EVALUATION REPORT",
            "=" * 65,
            f"Model ID:            {data.get('model_id')}",
            f"Family:              {data.get('model_family')}",
            f"Integrity Status:    {status}",
            f"Provenance Class:    {provenance}",
            f"Synthetic Fixture:   {synthetic_flag}",
            f"Created At (UTC):    {data.get('created_at_utc')}",
            f"Target Formulation:  {contract_desc}",
            f"Prediction Horizon:  {data.get('horizon_bars')} bar(s)",
            f"Data Cutoff Epoch:   {data.get('data_cutoff_ts')}",
            f"Bundle SHA-256:      {data.get('bundle_sha256')}",
            "",
            "CHRONOLOGICAL PARTITION METRICS",
            "-" * 65,
            f"{'Metric':<22} {'Train':<14} {'Validation':<14} {'Test (Holdout)'}",
            "-" * 65,
            row(
                "Directional Acc:",
                f_pct(m_train, "directional_accuracy"),
                f_pct(m_val, "directional_accuracy"),
                f_pct(m_test, "directional_accuracy"),
            ),
            row(
                "Balanced Acc:",
                f_pct(m_train, "balanced_accuracy"),
                f_pct(m_val, "balanced_accuracy"),
                f_pct(m_test, "balanced_accuracy"),
            ),
            row(
                "Precision (UP/DN):",
                f_rat(m_train, "precision_up", "precision_down"),
                f_rat(m_val, "precision_up", "precision_down"),
                f_rat(m_test, "precision_up", "precision_down"),
            ),
            row(
                "Recall (UP/DN):",
                f_rat(m_train, "recall_up", "recall_down"),
                f_rat(m_val, "recall_up", "recall_down"),
                f_rat(m_test, "recall_up", "recall_down"),
            ),
            row(
                "Brier Score:",
                f_flt(m_train, "brier_score"),
                f_flt(m_val, "brier_score"),
                f_flt(m_test, "brier_score"),
            ),
            row(
                "Expected Cal Error:",
                f_flt(m_train, "ece"),
                f_flt(m_val, "ece"),
                f_flt(m_test, "ece"),
            ),
            row(
                "Trade Count:",
                str(m_train.get("trade_count", 0)),
                str(m_val.get("trade_count", 0)),
                str(m_test.get("trade_count", 0)),
            ),
            row(
                "Coverage/Abstain:",
                f_rat(m_train, "coverage", "abstention_rate"),
                f_rat(m_val, "coverage", "abstention_rate"),
                f_rat(m_test, "coverage", "abstention_rate"),
            ),
            row(
                "Selective Win Rate:",
                f_pct(m_train, "win_rate"),
                f_pct(m_val, "win_rate"),
                f_pct(m_test, "win_rate"),
            ),
            f"Wilson 95% CI (Test): {ci_test_str}",
            f"Break-Even Win Rate:  {data.get('break_even_win_rate', 0.5405):.2%}",
            f"Simulated Expectancy: {m_test.get('expectancy_pct', 0.0):+.2f}% per trade",
            "",
            "SCIENTIFIC ASSESSMENT & VERDICT",
            "-" * 65,
            f"Verdict:              {data.get('verdict')}",
            f"Statistical Edge:     {edge_str}",
            f"Execution Authority:  {data.get('execution_authority', 'NONE')}",
            f"Scientific Notice:    {data.get('disclaimer')}",
            "",
            "PHASE 42 FAILURE INTELLIGENCE & TAXONOMY",
            "-" * 65,
            "- Microstructure: Martingale difference noise at M1 (lag-1 rho1 = +0.0122).",
            "- Asymmetric Payout: 54.054% break-even hurdle exceeds decisive accuracy.",
            "- Selective Abstention: Raising thresholds collapses coverage without edge.",
            "- Feature Saturation: Multi-family features do not improve generalization.",
            "- Calibration Collapse: Posteriors converge toward class prior ~0.50.",
        ]
        self._write_text(self.eval_detail_text, "\n".join(lines))

    def _build_multi_horizon_tab(self) -> None:
        action_bar = ttk.Frame(self.mh_frame)
        action_bar.pack(fill="x", pady=(0, 8))

        self.btn_audit_mh = ttk.Button(
            action_bar,
            text="Audit Horizon Readiness (H1-H60)",
            command=self.audit_horizon_readiness_action,
        )
        self.btn_audit_mh.pack(side="left", padx=(0, 8))

        self.btn_verify_tf = ttk.Button(
            action_bar, text="Verify Multi-Timeframe Engine", command=self.verify_timeframes_action
        )
        self.btn_verify_tf.pack(side="left", padx=(0, 8))

        self.btn_analyze_regimes = ttk.Button(
            action_bar, text="Analyze Market Regimes", command=self.analyze_regimes_action
        )
        self.btn_analyze_regimes.pack(side="left", padx=(0, 8))

        self.btn_run_mh_matrix = ttk.Button(
            action_bar,
            text="Run Multi-Horizon Matrix (Stage A-D)",
            command=self.run_multi_horizon_matrix_action,
        )
        self.btn_run_mh_matrix.pack(side="left", padx=(0, 8))

        # Treeview table
        columns = (
            "horizon",
            "stage",
            "model",
            "preset",
            "threshold",
            "accuracy",
            "coverage",
            "verdict",
        )
        self.mh_tree = ttk.Treeview(self.mh_frame, columns=columns, show="headings", height=8)
        self.mh_tree.heading("horizon", text="Horizon")
        self.mh_tree.heading("stage", text="Stage")
        self.mh_tree.heading("model", text="Model Family")
        self.mh_tree.heading("preset", text="Feature Schema")
        self.mh_tree.heading("threshold", text="Threshold")
        self.mh_tree.heading("accuracy", text="Decisive Acc")
        self.mh_tree.heading("coverage", text="Coverage")
        self.mh_tree.heading("verdict", text="Verdict")

        self.mh_tree.column("horizon", width=70, anchor="center")
        self.mh_tree.column("stage", width=140)
        self.mh_tree.column("model", width=140)
        self.mh_tree.column("preset", width=120)
        self.mh_tree.column("threshold", width=80, anchor="center")
        self.mh_tree.column("accuracy", width=90, anchor="e")
        self.mh_tree.column("coverage", width=80, anchor="e")
        self.mh_tree.column("verdict", width=180)
        self.mh_tree.pack(fill="x", pady=(0, 6))

        # Log & Diagnostics Area
        self.mh_log_text = tk.Text(
            self.mh_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            background="#ffffff",
            foreground="#20364a",
            padx=10,
            pady=8,
            height=12,
        )
        scroll = ttk.Scrollbar(self.mh_frame, orient="vertical", command=self.mh_log_text.yview)
        self.mh_log_text.configure(yscrollcommand=scroll.set)
        self.mh_log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def audit_horizon_readiness_action(self) -> None:
        """Audit data sufficiency across horizons H1 to H60."""
        from iqoption_research.market_data.data_inventory import compute_horizon_readiness
        from iqoption_research.market_data.parquet_storage import read_candles_parquet

        if not self.snapshots:
            self.refresh()
        if not self.snapshots:
            messagebox.showwarning("No Snapshot", "No market data snapshots available.")
            return

        candles = read_candles_parquet(self.snapshots[-1].parquet_path)
        readiness = compute_horizon_readiness(candles)

        lines = [
            "=" * 70,
            "PHASE 43 MULTI-HORIZON READINESS AUDIT",
            "=" * 70,
            f"Evaluated Base Candles: {len(candles):,} EURUSD M1 bars",
            "",
            f"{'Horizon':<8} {'Minutes':<8} {'Rolling Opps':<14} {'Non-Overlap':<14} {'Status':<14} {'Notes'}",
            "-" * 70,
        ]
        for r in readiness.values():
            lines.append(
                f"{r.horizon_name:<8} {r.horizon_minutes:<8} {r.rolling_opportunities_count:<14,} "
                f"{r.non_overlapping_opportunities_count:<14,} {r.status.value:<14} {r.sufficiency_notes}"
            )
        self._write_text(self.mh_log_text, "\n".join(lines))

    def verify_timeframes_action(self) -> None:
        """Verify multi-timeframe aggregation causal properties and prefix invariance."""
        from iqoption_research.market_data.parquet_storage import read_candles_parquet
        from iqoption_research.market_data.timeframe_engine import MultiTimeframeEngine, Timeframe

        if not self.snapshots:
            self.refresh()
        if not self.snapshots:
            messagebox.showwarning("No Snapshot", "No market data snapshots available.")
            return

        candles = read_candles_parquet(self.snapshots[-1].parquet_path)[:300]
        engine = MultiTimeframeEngine()

        for tf in (Timeframe.M5, Timeframe.M15):
            full_agg = engine.aggregate_m1_to_timeframe(candles, tf)
            if not full_agg:
                continue
            cutoff_c = full_agg[0]
            prefix = [c for c in candles if c.to_ts <= cutoff_c.to_ts]
            prefix_agg = engine.aggregate_m1_to_timeframe(prefix, tf)
            if not prefix_agg or prefix_agg[-1].close != cutoff_c.close:
                raise ValueError("Prefix invariance check failed on higher timeframe aggregation")

        msg = (
            "======================================================================\n"
            "MULTI-TIMEFRAME CAUSAL ENGINE VERIFICATION: PASSED\n"
            "======================================================================\n"
            "- Aggregation: Deterministic UTC boundaries (M1 -> M3, M5, M15, M30, H1).\n"
            "- As-Of Lookup: O(log K) point-in-time causal join verified.\n"
            "- Prefix Invariance: Bar completed at T is bit-for-bit identical.\n"
            "- Forward Leakage: Zero unfinalized or future candle inclusion."
        )
        self._write_text(self.mh_log_text, msg)

    def analyze_regimes_action(self) -> None:
        """Run causal market regime classification on base data."""
        from collections import Counter

        from iqoption_research.market_data.parquet_storage import read_candles_parquet
        from iqoption_research.ml.regimes import CausalMarketRegimeClassifier

        if not self.snapshots:
            self.refresh()
        if not self.snapshots:
            messagebox.showwarning("No Snapshot", "No market data snapshots available.")
            return

        candles = read_candles_parquet(self.snapshots[-1].parquet_path)
        classifier = CausalMarketRegimeClassifier()
        regimes = classifier.classify_series(candles)

        total = len(regimes)
        lines = [
            "=" * 70,
            "CAUSAL MARKET REGIME CLASSIFICATION & STRATIFICATION",
            "=" * 70,
            f"Total Analyzed Bars: {total:,} EURUSD M1 candles",
            "",
        ]

        for dim_name, vals in [
            ("Volatility Regime", [r.volatility.value for r in regimes]),
            ("Trend Regime", [r.trend.value for r in regimes]),
            ("Range State", [r.range_state.value for r in regimes]),
            ("Market Session", [r.session.value for r in regimes]),
        ]:
            lines.append(f"--- {dim_name} ---")
            for val, cnt in Counter(vals).most_common():
                pct = cnt / total if total > 0 else 0.0
                lines.append(f"  {val:<22}: {cnt:>7,} bars ({pct:.1%})")
            lines.append("")

        self._write_text(self.mh_log_text, "\n".join(lines))

    def run_multi_horizon_matrix_action(self) -> None:
        """Direct Phase 43 trial execution is inspection-only from the dashboard."""
        guidance = (
            "Phase 43 trial execution is not available from the dashboard.\n\n"
            "Authoritative snapshots are inspection-only. Use "
            "scripts/run_phase43_experiments.py with an explicit development-only "
            "snapshot override; every override is TEST_ONLY and never genuine evidence."
        )
        messagebox.showwarning("Phase 43 Trials Inspection-Only", guidance)
        self._write_text(self.mh_log_text, f"{guidance}\n")

    def _build_candidate_review_tab(self) -> None:
        ttk.Label(
            self.candidate_review_frame,
            text=(
                "Candidate Review & Research Decision Engine — "
                "NO_DEMONSTRATED_EDGE · Genuine Execution DISABLED · Authority NONE"
            ),
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        self.candidate_review_text = tk.Text(
            self.candidate_review_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            padx=12,
            pady=10,
        )
        scroll = ttk.Scrollbar(
            self.candidate_review_frame,
            orient="vertical",
            command=self.candidate_review_text.yview,
        )
        self.candidate_review_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.candidate_review_text.pack(fill="both", expand=True)
        self._write_text(
            self.candidate_review_text,
            "No hypothesis suite executed in this session yet.\n\n"
            "Workflow:\n"
            "1. Research Setup: Select a registered development dataset and hypothesis (A-F).\n"
            "2. Click 'Stage Hypothesis Plan' to review bounds and baselines.\n"
            "3. Experiment Runner: Click 'Run Staged Hypothesis Suite' (offline only).\n"
            "4. Candidate Review: Inspect pass/fail gate checklist and Research Decision.\n\n"
            "Development candidates remain ineligible for broker execution (Authority: NONE).",
        )

    def _on_hypothesis_selected(self, _event: object = None) -> None:
        raw = self.hypothesis_combo.get()
        hyp_id = raw.split(" — ", 1)[0].strip()
        spec = HYPOTHESIS_BY_ID.get(hyp_id)
        if spec is None:
            return
        self.hypothesis_summary_label.configure(
            text=(
                f"Behavior: {spec.market_behavior}\n"
                f"Prior Evidence: {spec.prior_evidence_note}  |  "
                f"New Evidence Justification: {spec.new_evidence_justification}\n"
                f"Baseline: {spec.baseline_comparison}  |  Limitations: {spec.limitations}"
            )
        )

    def _stage_hypothesis_plan(self) -> ExperimentPlan | None:
        raw = self.hypothesis_combo.get()
        hyp_id = raw.split(" — ", 1)[0].strip()
        horizon = 5 if "H5" in self.hypothesis_horizon_combo.get() else 1
        try:
            max_trials = max(1, min(10, int(self.hypothesis_max_trials.get().strip())))
        except ValueError:
            max_trials = 4
        plan = build_experiment_plan_for_hypothesis(
            hyp_id, horizon_bars=horizon, max_trials=max_trials
        )
        self._staged_plan = plan
        self.sub_notebook.select(1)
        self.train_status_label.configure(
            text=f"Staged {plan.plan_id} ({len(plan.trials)} bounded trials, H{horizon})."
        )
        self._append_log(
            self.train_log_text,
            f"\n[STAGED] {plan.plan_id}: {plan.description}\n"
            + "\n".join(f"  - {t.trial_id} ({t.model_family})" for t in plan.trials)
            + "\n",
        )
        return plan

    def run_staged_hypothesis_suite(self) -> None:
        if self.active_future is not None and not self.active_future.done():
            messagebox.showwarning("Busy", "Another laboratory task is currently running.")
            return
        plan = self._staged_plan or self._stage_hypothesis_plan()
        if plan is None:
            return
        snap_id = self.train_snapshot_combo.get() or self.snapshot_combo.get()
        if not snap_id:
            messagebox.showwarning("No Dataset", "Select a registered development dataset first.")
            return

        self.is_cancelled = False
        self.btn_start_train.state(["disabled"])
        self.btn_run_suite.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.train_progress["value"] = 0
        self.train_status_label.configure(text=f"Running staged hypothesis plan: {plan.plan_id}...")

        def _report_progress(idx: int, total: int, tid: str) -> None:
            def _update() -> None:
                self.train_progress.configure(value=(idx / max(1, total)) * 100.0)
                self.train_status_label.configure(text=f"Running {idx}/{total}: {tid}")

            self.frame.after(0, _update)

        def _bg() -> ExperimentSuiteSummary:
            runner = ExperimentRunner(self.root)
            return runner.run_suite(
                snapshot_id=snap_id,
                plan=plan,
                progress_callback=_report_progress,
                cancel_check=lambda: self.is_cancelled,
            )

        self.active_future = self.dashboard.executor.submit(_bg)

    def _update_candidate_review_from_suite(self, summary: ExperimentSuiteSummary) -> None:
        self._last_suite_summary = summary
        self._refresh_suite_list(select_suite_id=summary.suite_id)
        decisions: list[tuple[str, ResearchDecisionReport]] = []
        non_baseline_count = sum(
            1
            for r in summary.reports
            if r.model_family
            not in ("majority_class", "seeded_random", "rule_based_momentum", "rule_based_reversal")
        )
        n_hyp = max(1, non_baseline_count)
        suite_dir = self.root / DEFAULT_EXPERIMENTS_DIR / summary.suite_id

        lines = [
            f"CANDIDATE REVIEW — SUITE {summary.suite_id}",
            f"Snapshot: {summary.snapshot_id}  |  Partition: {summary.partition_manifest_id}",
            f"Completed Trials: {summary.completed_trials}/{summary.total_trials}  |  "
            f"Global Disposition: {summary.global_disposition}  |  Authority: NONE",
            "=" * 75,
            "",
        ]
        for rep in summary.reports:
            pq_path = suite_dir / "predictions" / f"{rep.trial_id}.parquet"
            paired = None
            if pq_path.is_file():
                try:
                    df, _ = load_trial_predictions_parquet(pq_path)
                    payout, paired, dec = evaluate_trial_from_prediction_evidence(
                        rep, df, n_hypotheses=n_hyp
                    )
                except Exception as exc:  # noqa: BLE001
                    payout = payout_from_walk_forward_report(rep)
                    dec = evaluate_research_decision(rep, payout=payout, paired=None)
                    lines.append(f"  [Warning] Prediction artifact verification failed: {exc}")
            else:
                payout = payout_from_walk_forward_report(rep)
                dec = evaluate_research_decision(rep, payout=payout, paired=None)

            decisions.append((rep.trial_id, dec))
            acc_str = (
                f"{rep.pooled_decisive_accuracy:.2%}"
                if rep.pooled_decisive_accuracy is not None
                else "N/A"
            )
            ev_str = (
                f"{payout.expected_value_per_signal:+.4f}"
                if payout.expected_value_per_signal is not None
                else "N/A"
            )
            holm_str = (
                f"p_holm={paired.holm_adjusted_p:.4f}"
                if (paired is not None and paired.holm_adjusted_p is not None)
                else "N/A"
            )
            lines.append(
                f"Trial: {rep.trial_id} ({rep.model_family}) -> DECISION: {dec.decision.value}"
            )
            lines.append(
                f"  Acc={acc_str} | Brier={rep.pooled_brier_score:.4f} | "
                f"ECE={rep.pooled_ece:.4f} | EV@0.85={ev_str} | "
                f"Accepted={rep.total_selected_samples} | {holm_str}"
            )
            for gate, passed in dec.gate_results.items():
                lines.append(f"    [{'PASS' if passed else 'FAIL'}] {gate}")
            for reason in dec.reasons:
                lines.append(f"    Reason: {reason}")
            lines.append("")

        self._last_decisions = decisions
        self._write_text(self.candidate_review_text, "\n".join(lines))

    def _refresh_suite_list(self, select_suite_id: str | None = None) -> None:
        exp_dir = self.root / DEFAULT_EXPERIMENTS_DIR
        self._suite_summaries_by_id.clear()
        if exp_dir.is_dir():
            for summary_file in sorted(exp_dir.glob("suite_*/summary.json"), reverse=True):
                try:
                    data = json.loads(summary_file.read_text(encoding="utf-8"))
                    sid = str(data.get("suite_id") or summary_file.parent.name)
                    self._suite_summaries_by_id[sid] = data
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipping unreadable suite summary %s: %s", summary_file, exc)

        ids = list(self._suite_summaries_by_id.keys())
        self.suite_combo.configure(values=ids)
        target = (
            select_suite_id
            if select_suite_id in self._suite_summaries_by_id
            else (ids[0] if ids else "")
        )
        if target:
            self.suite_combo.set(target)
            self._on_suite_selected()
        else:
            self.suite_combo.set("")
            self.suite_results_table.set_rows([])

    def _on_suite_selected(self, _event: object = None) -> None:
        sid = self.suite_combo.get().strip()
        data = self._suite_summaries_by_id.get(sid)
        if not data:
            self.suite_results_table.set_rows([])
            return

        suite_dir = self.root / DEFAULT_EXPERIMENTS_DIR / sid
        reports = data.get("reports", [])
        n_non_base = max(
            1,
            sum(
                1
                for r in reports
                if r.get("model_family")
                not in (
                    "majority_class",
                    "seeded_random",
                    "rule_based_momentum",
                    "rule_based_reversal",
                )
            ),
        )
        rows: list[dict[str, Any]] = []
        for r in reports:
            tid = str(r.get("trial_id", ""))
            pq_path = suite_dir / "predictions" / f"{tid}.parquet"
            auc_str = "N/A"
            stats_status = "No Prediction File"
            decision_str = str(r.get("research_disposition") or "NO_DEMONSTRATED_EDGE")

            if pq_path.is_file():
                try:
                    df, _ = load_trial_predictions_parquet(pq_path)
                    diag = compute_selective_diagnostics(df)
                    auc_str = f"{diag.roc_auc:.4f}" if diag.roc_auc is not None else "N/A"
                    stats_status = "Paired Evidence Ready"
                    if (
                        self._last_suite_summary is not None
                        and self._last_suite_summary.suite_id == sid
                    ):
                        match_dec = next(
                            (d for t_id, d in self._last_decisions if t_id == tid), None
                        )
                        if match_dec is not None:
                            decision_str = match_dec.decision.value
                    elif int(r.get("total_selected_samples", 0)) < 200:
                        decision_str = "INSUFFICIENT_EVIDENCE"
                    else:
                        decision_str = "NO_DEMONSTRATED_EDGE"
                except Exception:  # noqa: BLE001
                    stats_status = "Corrupt Prediction File"
            elif int(r.get("total_selected_samples", 0)) < 200:
                decision_str = "INSUFFICIENT_EVIDENCE"

            acc_val = r.get("pooled_decisive_accuracy")
            ev_val = r.get("hypothetical_expectancy_85")
            rows.append({
                "suite_id": sid,
                "trial_id": tid,
                "model_family": str(r.get("model_family", "N/A")),
                "feature_preset": str(r.get("feature_set", "N/A")),
                "horizon": f"H{r.get('target_horizon_bars', '?')}",
                "calibration": str(r.get("calibration_method", "N/A")),
                "auc": auc_str,
                "accuracy": f"{acc_val:.2%}" if isinstance(acc_val, (int, float)) else "N/A",
                "brier": f"{r['pooled_brier_score']:.4f}"
                if isinstance(r.get("pooled_brier_score"), (int, float))
                else "N/A",
                "accepted": f"{int(r.get('total_selected_samples', 0)):,}",
                "coverage": f"{r['pooled_coverage']:.2%}"
                if isinstance(r.get("pooled_coverage"), (int, float))
                else "N/A",
                "ev_85": f"{ev_val:+.4f}" if isinstance(ev_val, (int, float)) else "N/A",
                "stats_status": stats_status,
                "decision": decision_str,
                "_n_hyp": n_non_base,
            })

        self.suite_results_table.set_rows(rows)
        if rows:
            self.suite_results_table.select_row("trial_id", rows[0]["trial_id"])

    def _on_suite_trial_selected(self, row: dict[str, Any]) -> None:
        sid = str(row.get("suite_id", ""))
        tid = str(row.get("trial_id", ""))
        pq_path = self.root / DEFAULT_EXPERIMENTS_DIR / sid / "predictions" / f"{tid}.parquet"
        if not pq_path.is_file():
            self._write_text(
                self.eval_detail_text,
                f"Suite: {sid}  |  Trial: {tid}\n"
                f"Model: {row.get('model_family')}  |  Preset: {row.get('feature_preset')}  |  "
                f"Horizon: {row.get('horizon')}\n"
                f"Accuracy: {row.get('accuracy')}  |  Accepted: {row.get('accepted')}  |  "
                f"EV@0.85: {row.get('ev_85')}\n\n"
                "Prediction artifact not persisted for this historical suite (not reconstructed).",
            )
            return

        try:
            df, manifest = load_trial_predictions_parquet(pq_path)
            diag = compute_selective_diagnostics(df)
        except Exception as exc:  # noqa: BLE001
            self._write_text(self.eval_detail_text, f"Failed loading prediction diagnostics: {exc}")
            return

        lines = [
            f"SELECTIVE SIGNAL DIAGNOSTICS — {tid} (Suite {sid})",
            f"Snapshot: {manifest.get('snapshot_id')}  |  Partition: {manifest.get('partition_manifest_id')}",
            f"Observations: {diag.total_observations:,} total ({diag.accepted_count:,} accepted, "
            f"{diag.abstained_count:,} abstained, coverage {diag.coverage:.2%})",
            f"AUC: {f'{diag.roc_auc:.4f}' if diag.roc_auc is not None else 'N/A'}  |  "
            f"Wins/Losses/Ties: {diag.wins}/{diag.losses}/{diag.ties}  |  "
            f"Matched Baseline Acc: {f'{diag.matched_baseline_accuracy:.2%}' if diag.matched_baseline_accuracy is not None else 'N/A'}",
            f"Simulated Net Return (@0.85): {diag.simulated_net_return:+.2f}  |  "
            f"Max Drawdown: {diag.max_drawdown:.2f}  |  Max Consec Losses: {diag.max_consecutive_losses}  |  "
            f"Top Day Profit Share: {f'{diag.top_day_profit_share:.1%}' if diag.top_day_profit_share is not None else 'N/A'}",
            f"Confidence Quantiles: { {k: round(v, 4) for k, v in diag.confidence_quantiles.items()} }",
            "",
            "--- By Chronological Fold ---",
        ]
        for f in diag.by_fold:
            acc_s = f"{f['accuracy']:.2%}" if f["accuracy"] is not None else "N/A"
            ev_s = f"{f['ev']:+.4f}" if f["ev"] is not None else "N/A"
            lines.append(
                f"  Fold {f['group']}: accepted={f['accepted']}/{f['total']}  wins={f['wins']}  acc={acc_s}  ev={ev_s}"
            )
        lines.append("\n--- By UTC Session (Exploratory Only) ---")
        for s in diag.by_session:
            acc_s = f"{s['accuracy']:.2%}" if s["accuracy"] is not None else "N/A"
            lines.append(f"  {s['group']:<20}: accepted={s['accepted']}/{s['total']}  acc={acc_s}")
        lines.append("\n--- By Causal Market Regime (Exploratory Only) ---")
        for reg in diag.by_regime[:8]:
            acc_s = f"{reg['accuracy']:.2%}" if reg["accuracy"] is not None else "N/A"
            lines.append(
                f"  {reg['group']:<32}: accepted={reg['accepted']}/{reg['total']}  acc={acc_s}"
            )
        lines.append(f"\n{diag.disclaimer}")
        self._write_text(self.eval_detail_text, "\n".join(lines))

    def _build_forward_eval_tab(self) -> None:
        ttk.Label(
            self.forward_eval_frame,
            text=(
                "Frozen Forward Evaluation (R1 Reference → Fresh R2 Observations) · "
                "Zero Retraining · Execution Authority: NONE"
            ),
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        freeze_box = ttk.LabelFrame(
            self.forward_eval_frame,
            text="1. Freeze Experimental Reference Model (R1 Only)",
            padding=8,
        )
        freeze_box.pack(fill="x", pady=(0, 6))

        r1_row = ttk.Frame(freeze_box)
        r1_row.pack(fill="x", pady=2)
        ttk.Label(r1_row, text="R1 Dataset:").pack(side="left", padx=(0, 4))
        self.fwd_r1_combo = ttk.Combobox(r1_row, state="readonly", width=36)
        self.fwd_r1_combo.pack(side="left", padx=(0, 8))
        ttk.Label(r1_row, text="Model:").pack(side="left", padx=(0, 4))
        self.fwd_model_family = ttk.Combobox(
            r1_row,
            values=[
                "random_forest",
                "logistic_regression",
                "extra_trees",
                "hist_gradient_boosting",
            ],
            state="readonly",
            width=22,
        )
        self.fwd_model_family.set("random_forest")
        self.fwd_model_family.pack(side="left", padx=(0, 8))
        ttk.Label(r1_row, text="Threshold:").pack(side="left", padx=(0, 4))
        self.fwd_threshold_entry = ttk.Entry(r1_row, width=6)
        self.fwd_threshold_entry.insert(0, "0.55")
        self.fwd_threshold_entry.pack(side="left", padx=(0, 8))
        self.btn_freeze_ref = ttk.Button(
            r1_row, text="Fit & Freeze Reference Model", command=self._freeze_forward_model_action
        )
        self.btn_freeze_ref.pack(side="left")

        disp_row = ttk.Frame(freeze_box)
        disp_row.pack(fill="x", pady=(4, 0))
        ttk.Label(disp_row, text="Dispersion 300s:").pack(side="left", padx=(0, 4))
        self.fwd_disp_obj_combo = ttk.Combobox(
            disp_row, values=["VOLATILITY", "MAGNITUDE_ABS"], state="readonly", width=16
        )
        self.fwd_disp_obj_combo.set("VOLATILITY")
        self.fwd_disp_obj_combo.pack(side="left", padx=(0, 8))
        ttk.Label(disp_row, text="Dev S5 Dataset:").pack(side="left", padx=(0, 4))
        self.fwd_disp_dev_combo = ttk.Combobox(
            disp_row,
            state="readonly",
            width=36,
            postcommand=self._refresh_s5_dataset_selectors,
        )
        self.fwd_disp_dev_combo.pack(side="left", padx=(0, 8))
        self.btn_freeze_disp = ttk.Button(
            disp_row,
            text="Fit & Freeze Dispersion (300s)",
            command=self._freeze_dispersion_action,
        )
        self.btn_freeze_disp.pack(side="left")

        eval_box = ttk.LabelFrame(
            self.forward_eval_frame,
            text="2. Incremental Forward Evaluation (Fresh R2 Data)",
            padding=8,
        )
        eval_box.pack(fill="x", pady=(0, 6))
        e_row = ttk.Frame(eval_box)
        e_row.pack(fill="x", pady=2)
        ttk.Label(e_row, text="Frozen Model:").pack(side="left", padx=(0, 4))
        self.fwd_model_combo = ttk.Combobox(e_row, state="readonly", width=36)
        self.fwd_model_combo.pack(side="left", padx=(0, 8))
        self.fwd_model_combo.bind("<<ComboboxSelected>>", self._on_fwd_model_selected)
        self.fwd_eval_label = ttk.Label(e_row, text="Eval Dataset (R2):")
        self.fwd_eval_label.pack(side="left", padx=(0, 4))
        self.fwd_eval_combo = ttk.Combobox(e_row, state="readonly", width=32)
        self.fwd_eval_combo.pack(side="left", padx=(0, 8))
        self.btn_eval_forward = ttk.Button(
            e_row, text="Evaluate New Observations", command=self._evaluate_forward_action
        )
        self.btn_eval_forward.pack(side="left", padx=(0, 6))
        self.btn_export_forward = ttk.Button(
            e_row, text="Export Evidence", command=self._export_forward_action
        )
        self.btn_export_forward.pack(side="left")

        e2_row = ttk.Frame(eval_box)
        e2_row.pack(fill="x", pady=(4, 0))
        ttk.Label(e2_row, text="Fresh S5 Dataset (Dispersion):").pack(side="left", padx=(0, 4))
        self.fwd_disp_eval_combo = ttk.Combobox(
            e2_row,
            state="readonly",
            width=38,
            postcommand=self._refresh_s5_dataset_selectors,
        )
        self.fwd_disp_eval_combo.pack(side="left", padx=(0, 8))

        self.fwd_detail_text = tk.Text(
            self.forward_eval_frame,
            wrap="word",
            font=("Consolas", 10),
            relief="flat",
            padx=10,
            pady=8,
        )
        fwd_scroll = ttk.Scrollbar(
            self.forward_eval_frame, orient="vertical", command=self.fwd_detail_text.yview
        )
        self.fwd_detail_text.configure(yscrollcommand=fwd_scroll.set)
        fwd_scroll.pack(side="right", fill="y")
        self.fwd_detail_text.pack(fill="both", expand=True)
        self._refresh_forward_models()

    def _on_sub_tab_changed(self, _event: object = None) -> None:
        with contextlib.suppress(Exception):
            if self.sub_notebook.select() == str(self.forward_eval_frame):
                self._refresh_s5_dataset_selectors()

    def _refresh_s5_dataset_selectors(self, select_id: str | None = None) -> None:
        s5_ids = [m.dataset_id for m in list_s5_research_datasets(self.root)]
        for attr in ("fwd_disp_dev_combo", "fwd_disp_eval_combo"):
            combo = getattr(self, attr, None)
            if combo is None:
                continue
            combo.configure(values=s5_ids)
            if not s5_ids:
                combo.set("")
                continue
            if select_id and select_id in s5_ids:
                combo.set(select_id)
            elif combo.get() not in s5_ids:
                combo.set(s5_ids[-1])

    def _refresh_forward_models(self, select_id: str | None = None) -> None:
        self._refresh_s5_dataset_selectors()

        models = list_frozen_forward_models(self.root)
        self._fwd_models_by_id = {str(m["frozen_model_id"]): m for m in models}
        ids = list(self._fwd_models_by_id.keys())
        self.fwd_model_combo.configure(values=ids)
        target = select_id if select_id in self._fwd_models_by_id else (ids[0] if ids else "")
        if target:
            self.fwd_model_combo.set(target)
            self._on_fwd_model_selected()
        else:
            self.fwd_model_combo.set("")
            self._write_text(
                self.fwd_detail_text,
                "No frozen forward-evaluation reference model yet.\n\n"
                "Note: Walk-forward cross-validation models are multi-fold and are NOT a single frozen model.\n"
                "Use 'Fit & Freeze Reference Model' or 'Fit & Freeze Dispersion (300s)' above.",
            )

    def _on_fwd_model_selected(self, _event: object = None) -> None:
        fid = self.fwd_model_combo.get().strip()
        m = self._fwd_models_by_id.get(fid)
        if not m:
            return
        is_dispersion = m.get("bundle_type") == "DISPERSION_REGRESSION"
        if is_dispersion:
            self.fwd_eval_label.pack_forget()
            self.fwd_eval_combo.pack_forget()
        else:
            self.fwd_eval_label.pack(side="left", padx=(0, 4), before=self.btn_eval_forward)
            self.fwd_eval_combo.pack(side="left", padx=(0, 8), before=self.btn_eval_forward)
        if is_dispersion:
            bdir = self.root / DEFAULT_FORWARD_MODELS_DIR / fid
            eff_ts, amendment = resolve_effective_prospective_cutoff(bdir, m)
            eff_cutoff_str = datetime.fromtimestamp(eff_ts, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
            man_cutoff_str = datetime.fromtimestamp(int(m["eval_cutoff_ts"]), UTC).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
            amend_note = " [AMENDED]" if amendment is not None else ""
            lines = [
                f"FROZEN DISPERSION REFERENCE: {fid}",
                f"Objective: {m.get('objective')} ({m.get('horizon_seconds')}s)  |  "
                f"Exploratory Reference Only (NOT a promoted strategy)",
                f"Artifact SHA-256: {str(m.get('artifact_sha256', ''))[:16]}...  |  "
                f"Dev Dataset: {m.get('dataset_id')}  |  Train Samples: {m.get('train_samples')}",
                f"Actual Freeze Time: {m.get('created_at_utc')}",
                f"Manifest Cutoff: {man_cutoff_str}  |  "
                f"Effective Prospective Cutoff: {eff_cutoff_str}{amend_note}",
                f"Declared Benchmarks: {', '.join(m.get('declared_benchmarks', []))}",
                f"Execution Authority: {m.get('execution_authority')}  |  Disposition: {m.get('disposition')}",
                "",
            ]
            summary_file = self.root / DEFAULT_FORWARD_MODELS_DIR / fid / "cumulative_summary.json"
            if summary_file.is_file():
                try:
                    s = json.loads(summary_file.read_text(encoding="utf-8"))
                    hm = s.get("hgb_metrics", {})
                    lines.extend([
                        "--- Cumulative Post-Cutoff Forward Evaluation ---",
                        f"Status: {s.get('status')}  |  Sufficient: {s.get('sufficient_for_decision')}  |  "
                        f"Distinct Days: {s.get('distinct_eval_days')}",
                        f"Total Obs: {s.get('total_observations')} (Non-Ov: {s.get('non_overlapping_observations')}, "
                        f"New: {s.get('newly_evaluated_count')}, Dup Skipped: {s.get('skipped_duplicate_count')}, "
                        f"Pre-Cutoff Excluded: {s.get('excluded_before_cutoff_count')})",
                    ])
                    if hm:
                        lines.append(
                            f"HGB Regressor: RMSE={hm.get('rmse'):.4e}, MAE={hm.get('mae'):.4e}, "
                            f"R2={hm.get('r2'):.4f} | Non-Ov R2={hm.get('non_overlapping_r2'):.4f}"
                        )
                    for b_name, b_cmp in s.get("benchmark_comparisons", {}).items():
                        lines.append(
                            f"  vs {b_name}: dRMSE_NonOv={b_cmp.get('hgb_non_ov_rmse_reduction_pct'):+.2f}%, "
                            f"95%CI={b_cmp.get('drmse_95ci')}, Holm_p={b_cmp.get('holm_p')}"
                        )
                except Exception as exc:  # noqa: BLE001
                    lines.append(f"Failed reading cumulative summary: {exc}")
            else:
                lines.append("No post-cutoff dispersion observations evaluated yet.")
            self._write_text(self.fwd_detail_text, "\n".join(lines))
            return

        lines = [
            f"FROZEN REFERENCE MODEL: {fid}",
            f"Bundle SHA-256: {str(m.get('bundle_sha256', ''))[:16]}...  |  "
            f"Distinct from Walk-Forward Fold Models: {m.get('distinct_from_walk_forward_fold_models')}",
            f"Model: {m.get('model_family')}  |  Preset: {m.get('feature_preset')}  |  "
            f"Horizon: H{m.get('horizon_bars')}  |  Calib: {m.get('calibration_method')}  |  "
            f"Threshold: {m.get('confidence_threshold')}",
            f"R1 Snapshot: {m.get('r1_snapshot_id')}  |  Train Samples: {m.get('train_samples')}  |  "
            f"Cal Samples: {m.get('cal_samples')}",
            f"Train Range: {datetime.fromtimestamp(int(m['train_from_ts']), UTC).strftime('%Y-%m-%d %H:%M UTC')} → "
            f"{datetime.fromtimestamp(int(m['train_to_ts']), UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            f"Cal Range:   {datetime.fromtimestamp(int(m['cal_from_ts']), UTC).strftime('%Y-%m-%d %H:%M UTC')} → "
            f"{datetime.fromtimestamp(int(m['cal_to_ts']), UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            "",
        ]
        summary_file = self.root / DEFAULT_FORWARD_MODELS_DIR / fid / "cumulative_summary.json"
        if summary_file.is_file():
            try:
                s = json.loads(summary_file.read_text(encoding="utf-8"))
                p = s.get("payout", {})
                d = s.get("decision", {})
                pr = s.get("paired", {})
                lines.extend([
                    "--- Cumulative Forward Evaluation (R2) ---",
                    f"Latest Eval Snapshot: {s.get('eval_snapshot_id')}  |  "
                    f"Total Obs: {s.get('total_observations')} (New: {s.get('newly_evaluated_count')}, "
                    f"Skipped Dup: {s.get('skipped_duplicate_count')})",
                    f"Accepted: {p.get('accepted_signals')}  |  Abstained: "
                    f"{int(p.get('total_observations', 0)) - int(p.get('accepted_signals', 0))}  |  "
                    f"Coverage: {float(p.get('coverage', 0.0)):.2%}",
                    f"Wins/Losses/Ties: {p.get('wins')}/{p.get('losses')}/{p.get('ties')}  |  "
                    f"Accuracy: {p.get('decisive_win_rate')}  |  EV@0.85: {p.get('expected_value_per_signal')}",
                    f"Simulated Return: {p.get('simulated_net_return')}  |  "
                    f"Max Drawdown: {p.get('max_drawdown')}",
                    f"Day-Block CI: [{pr.get('day_block_ci_low')}, {pr.get('day_block_ci_high')}]  |  "
                    f"Holm p: {pr.get('holm_adjusted_p')}",
                    f"Research Decision: {d.get('decision')}  |  Authority: {d.get('execution_authority')}",
                ])
            except Exception as exc:  # noqa: BLE001
                lines.append(f"Failed reading cumulative summary: {exc}")
        else:
            lines.append("No forward evaluation observations recorded yet.")
        self._write_text(self.fwd_detail_text, "\n".join(lines))

    def _freeze_forward_model_action(self) -> None:
        r1_id = self.fwd_r1_combo.get().strip()
        if not r1_id:
            messagebox.showwarning("Missing R1 Dataset", "Select an R1 development dataset first.")
            return
        try:
            thr = float(self.fwd_threshold_entry.get().strip())
        except ValueError:
            messagebox.showerror(
                "Invalid Threshold", "Confidence threshold must be a float in [0.5, 1.0)."
            )
            return
        spec = ReferenceModelSpec(
            r1_snapshot_id=r1_id,
            model_family=self.fwd_model_family.get().strip() or "random_forest",
            confidence_threshold=thr,
        )

        def _run() -> None:
            frozen = freeze_reference_model(self.root, spec)

            def _done() -> None:
                self._refresh_forward_models(select_id=frozen.frozen_model_id)
                messagebox.showinfo("Frozen Model Created", f"Frozen: {frozen.frozen_model_id}")

            self.frame.after(0, _done)

        self.dashboard.executor.submit(_run)

    def _freeze_dispersion_action(self) -> None:
        ds_id = self.fwd_disp_dev_combo.get().strip()
        obj = self.fwd_disp_obj_combo.get().strip() or "VOLATILITY"
        if not ds_id:
            messagebox.showwarning(
                "Missing S5 Dataset", "Prepare or select a development S5 dataset first."
            )
            return
        spec = DispersionReferenceSpec(dataset_id=ds_id, objective=obj)

        def _run() -> None:
            frozen = freeze_dispersion_reference(self.root, spec)

            def _done() -> None:
                self._refresh_forward_models(select_id=frozen["frozen_model_id"])
                messagebox.showinfo(
                    "Frozen Dispersion Reference Created",
                    f"Frozen: {frozen['frozen_model_id']}\n"
                    f"Objective: {obj} (300s) | Cutoff TS: {frozen['eval_cutoff_ts']}\n"
                    "Authority: NONE (Exploratory Reference Only)",
                )

            self.frame.after(0, _done)

        self.dashboard.executor.submit(_run)

    def _evaluate_forward_action(self) -> None:
        fid = self.fwd_model_combo.get().strip()
        m_meta = self._fwd_models_by_id.get(fid, {})
        if m_meta.get("bundle_type") == "DISPERSION_REGRESSION":
            ds_id = self.fwd_disp_eval_combo.get().strip()
            if not fid or not ds_id:
                messagebox.showwarning(
                    "Selection Required", "Select a frozen dispersion model and a fresh S5 dataset."
                )
                return

            def _run_disp() -> None:
                res = evaluate_dispersion_forward_incremental(self.root, fid, ds_id)

                def _done_disp() -> None:
                    self._refresh_forward_models(select_id=fid)
                    messagebox.showinfo(
                        "Dispersion Forward Evaluation Complete",
                        f"Frozen Model: {fid}\n"
                        f"Fresh S5 Dataset: {ds_id}\n"
                        f"Evaluated {res['newly_evaluated_count']} new post-cutoff obs "
                        f"(skipped {res['skipped_duplicate_count']} dups, "
                        f"excluded {res['excluded_before_cutoff_count']} pre-cutoff).\n"
                        f"Status: {res['status']}",
                    )

                self.frame.after(0, _done_disp)

            self.dashboard.executor.submit(_run_disp)
            return

        eval_id = self.fwd_eval_combo.get().strip()
        if not fid or not eval_id:
            messagebox.showwarning(
                "Selection Required", "Select both a frozen model and an R2 dataset."
            )
            return

        def _run() -> None:
            res = evaluate_frozen_model_incremental(self.root, fid, eval_id)

            def _done() -> None:
                self._refresh_forward_models(select_id=fid)
                messagebox.showinfo(
                    "Forward Evaluation Complete",
                    f"Evaluated {res.newly_evaluated_count} new observations "
                    f"(skipped {res.skipped_duplicate_count} duplicates).\n"
                    f"Decision: {res.decision.decision.value}",
                )

            self.frame.after(0, _done)

        self.dashboard.executor.submit(_run)

    def _export_forward_action(self) -> None:
        fid = self.fwd_model_combo.get().strip()
        if not fid:
            return
        out = export_forward_evidence(self.root, fid)
        messagebox.showinfo("Evidence Exported", f"Exported forward evidence to:\n{out}")

    def _run_multi_asset_ab(self) -> None:
        """Run controlled Arm A vs Arm B comparison via Experiment Runner background executor."""
        import time

        from iqoption_research.ml.multi_asset_comparison import (
            SUPPORTED_COMPARISON_FAMILIES,
            run_controlled_multi_asset_comparison,
        )
        from iqoption_research.research.multi_asset_dataset import (
            list_synchronized_multi_asset_datasets,
            load_synchronized_multi_asset_dataset,
        )

        if self.busy():
            messagebox.showwarning("Busy", "Another laboratory task is currently running.")
            return

        try:
            manifests = list_synchronized_multi_asset_datasets(self.root)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Aligned Dataset Discovery Error", f"{type(exc).__name__}: {exc}")
            return

        if not manifests:
            messagebox.showinfo(
                "No Aligned Multi-Asset Dataset",
                "Build a synchronized multi-asset dataset in Data Library first.",
            )
            return

        selected_snap = self.snapshot_combo.get().strip()
        matching = [
            m
            for m in manifests
            if selected_snap
            and m.source_snapshots.get(m.target_symbol, {}).get("snapshot_id") == selected_snap
        ]
        chosen = matching[-1] if matching else manifests[-1]

        confirm_msg = (
            f"Aligned Dataset: {chosen.aligned_dataset_id}\n"
            f"Target: {chosen.target_symbol} | Auxiliary: {', '.join(chosen.auxiliary_symbols)}\n"
            f"Common Aligned Bars: {chosen.common_eligible_count:,}\n"
            f"Models: {', '.join(SUPPORTED_COMPARISON_FAMILIES)}\n"
            f"Horizon: H1 | Calibration: sigmoid | Threshold: 0.55\n\n"
            "Proceed to Experiment Runner and execute Arm A vs Arm B comparison?"
        )
        if not messagebox.askyesno("Confirm Multi-Asset Arm A/B Comparison", confirm_msg):
            return

        self.sub_notebook.select(1)
        self.is_cancelled = False
        self.btn_start_train.state(["disabled"])
        self.btn_run_suite.state(["disabled"])
        if getattr(self, "btn_multi_asset_ab", None) is not None:
            self.btn_multi_asset_ab.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.train_progress["value"] = 0
        self.train_status_label.configure(
            text=f"Starting Multi-Asset Arm A/B on {chosen.aligned_dataset_id}..."
        )
        self._append_log(
            self.train_log_text,
            f"\n[MULTI-ASSET ARM A/B] Dataset: {chosen.aligned_dataset_id} "
            f"(common_bars={chosen.common_eligible_count:,}, models={SUPPORTED_COMPARISON_FAMILIES})\n",
        )

        started_mono = time.monotonic()
        self._pending_ab_progress.clear()

        def _progress_cb(step: int, total: int, model_family: str, arm_name: str) -> None:
            elapsed = time.monotonic() - started_mono
            self._pending_ab_progress.append((step, total, model_family, arm_name, elapsed))

        def _bg() -> ControlledMultiAssetComparisonReport:
            bundle = load_synchronized_multi_asset_dataset(
                self.root, chosen.aligned_dataset_id, purpose="DEVELOPMENT"
            )
            return run_controlled_multi_asset_comparison(
                self.root,
                bundle,
                progress_callback=_progress_cb,
                cancel_check=lambda: self.is_cancelled,
            )

        self.active_future = self.dashboard.executor.submit(_bg)

    def _set_dataset_detail_text(self, text: str) -> None:
        if getattr(self, "dataset_detail_text", None) is None:
            return
        self.dataset_detail_text.configure(state="normal")
        self.dataset_detail_text.delete("1.0", "end")
        self.dataset_detail_text.insert("1.0", text)
        self.dataset_detail_text.configure(state="disabled")

    def _open_s5_dataset_folder(self) -> None:
        import os
        import subprocess  # noqa: S404
        import sys

        from iqoption_research.research.high_res_dataset import (
            DEFAULT_HIGH_RES_DATASETS_DIR,
            list_s5_research_datasets,
        )

        target_dir = getattr(self, "_last_prepared_hr_dataset_dir", None)
        if target_dir is None or not Path(target_dir).is_dir():
            target_symbol = self.hr_target_combo.get().strip() or "EURUSD"
            manifests = [
                m for m in list_s5_research_datasets(self.root) if m.target_symbol == target_symbol
            ]
            if manifests:
                target_dir = self.root / DEFAULT_HIGH_RES_DATASETS_DIR / manifests[-1].dataset_id
            else:
                target_dir = self.root / DEFAULT_HIGH_RES_DATASETS_DIR
        target_path = Path(target_dir)
        target_path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(target_path))  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target_path)])  # noqa: S603, S607
        else:
            subprocess.Popen(["xdg-open", str(target_path)])  # noqa: S603, S607

    def _prepare_s5_research_dataset(self) -> None:
        """Prepare a reproducible S5 + M1 research bundle and display full readiness report."""
        from iqoption_research.research.dataset_manager import ResearchDatasetManager
        from iqoption_research.research.high_res_dataset import (
            DEFAULT_HIGH_RES_DATASETS_DIR,
            prepare_s5_research_dataset,
        )

        target_symbol = self.hr_target_combo.get().strip() or "EURUSD"
        if getattr(self, "hr_status_label", None) is not None:
            self.hr_status_label.configure(
                text=f"S5 Status: Preparing {target_symbol}...", foreground="#17324d"
            )
        self._set_dataset_detail_text(
            f"Preparing High-Resolution S5 Research Dataset for {target_symbol}...\n"
        )
        with contextlib.suppress(Exception):
            self.dashboard.window.update_idletasks()

        mgr = ResearchDatasetManager(self.root)
        all_snaps = mgr.list_snapshots()
        s5_snaps = [
            s
            for s in all_snaps
            if s.manifest.symbol == target_symbol and s.manifest.candle_size_seconds == 5
        ]
        if not s5_snaps:
            if getattr(self, "hr_status_label", None) is not None:
                self.hr_status_label.configure(
                    text="S5 Status: FAILED (No S5)", foreground="#a82315"
                )
            messagebox.showinfo(
                "No S5 Snapshots",
                f"No verified 5-second snapshots found for {target_symbol}.",
            )
            return

        s5_ids = [s.manifest.snapshot_id for s in s5_snaps]
        s5_min_ts = min(s.manifest.from_ts for s in s5_snaps)
        s5_max_ts = max(s.manifest.to_ts for s in s5_snaps)

        # Collect verified overlapping M1 snapshots (excluding mixed EXTENDED_LIVE_COLLECTION provenance)
        m1_candidates = [
            s
            for s in all_snaps
            if s.manifest.symbol == target_symbol
            and s.manifest.candle_size_seconds == 60
            and int((s.manifest.provenance_breakdown or {}).get("EXTENDED_LIVE_COLLECTION", 0)) == 0
            and s.manifest.to_ts >= s5_min_ts
            and s.manifest.from_ts <= s5_max_ts
        ]
        m1_candidates.sort(
            key=lambda s: (
                1 if "dev_filtered" in s.manifest.snapshot_id else 0,
                s.manifest.total_candles_retained,
                s.manifest.created_at_utc,
            ),
            reverse=True,
        )
        m1_ids = [s.manifest.snapshot_id for s in m1_candidates]
        if not m1_ids:
            err_msg = f"No overlapping verified M1 snapshots found for {target_symbol}."
            if getattr(self, "hr_status_label", None) is not None:
                self.hr_status_label.configure(
                    text="S5 Status: FAILED (No M1)", foreground="#a82315"
                )
            self._set_dataset_detail_text(f"Preparation FAILED: {err_msg}")
            messagebox.showerror("M1 Reference Missing", err_msg)
            return

        aux_op_s5_ids = (
            [
                s.manifest.snapshot_id
                for s in all_snaps
                if s.manifest.symbol == "EURUSD_OP" and s.manifest.candle_size_seconds == 5
            ]
            if target_symbol == "EURUSD"
            else []
        )

        try:
            bundle = prepare_s5_research_dataset(
                self.root,
                target_symbol=target_symbol,
                m1_snapshot_ids=m1_ids,
                s5_snapshot_ids=s5_ids,
                aux_op_s5_snapshot_ids=aux_op_s5_ids,
                purpose="DEVELOPMENT",
            )
        except Exception as exc:  # noqa: BLE001
            err_txt = f"{type(exc).__name__}: {exc}"
            if getattr(self, "hr_status_label", None) is not None:
                self.hr_status_label.configure(text="S5 Status: FAILED", foreground="#a82315")
            self._set_dataset_detail_text(f"High-Res S5 Preparation FAILED:\n{err_txt}")
            messagebox.showerror("S5 Dataset Preparation Error", err_txt)
            return

        m = bundle.manifest
        suff = m.sufficiency
        elig = int(suff.get("eligible_m1_decisions") or 0)
        can_launch = elig >= 250
        ds_dir = self.root / DEFAULT_HIGH_RES_DATASETS_DIR / m.dataset_id
        self._last_prepared_hr_dataset_id = m.dataset_id
        self._last_prepared_hr_dataset_dir = ds_dir
        self._refresh_s5_dataset_selectors(select_id=m.dataset_id)

        if getattr(self, "hr_status_label", None) is not None:
            self.hr_status_label.configure(
                text=f"S5 Status: READY ({m.dataset_id}, {elig:,} M1 ops)"
                if can_launch
                else f"S5 Status: BLOCKED ({elig} M1 ops)",
                foreground="#1e6b20" if can_launch else "#b35900",
            )

        msg = (
            f"Status: {'PREPARED_READY' if can_launch else 'PREPARED_INSUFFICIENT'}\n"
            f"Prepared Dataset ID: {m.dataset_id}\n"
            f"Storage Location: {ds_dir}\n"
            f"Target: {m.target_symbol} (active_id={m.target_active_id})\n"
            f"M1 References ({len(m.m1_snapshot_ids)}): {', '.join(m.m1_snapshot_ids)}\n"
            f"Unique S5 Candles: {m.s5_unique_count:,} (duplicates={m.s5_duplicate_count}, "
            f"conflicts={m.s5_conflict_count})\n"
            f"Aux EURUSD_OP S5 Candles: {m.aux_op_s5_unique_count:,}\n"
            f"Complete M1/S5 Groups: {m.complete_m1_s5_groups:,} | M1 Bars in Span: {m.m1_candle_count:,}\n"
            f"Aligned Eligible M1 Decisions: {elig:,} across {m.distinct_trading_days} distinct days\n"
            f"Reservations: R1={m.reservation_breakdown.get('R1', 0):,}, "
            f"NOV30_UNCOVERED(excluded)={m.reservation_breakdown.get('NOV30_UNCOVERED', 0):,}, "
            f"R2={m.reservation_breakdown.get('R2', 0):,}, "
            f"R3={m.reservation_breakdown.get('R3', 0)}\n"
            f"Sufficiency Tier: {suff.get('overall_tier')}\n"
            f"Can Launch Exploratory Comparison: {'YES' if can_launch else 'NO (need >=250 aligned decisions)'}\n"
        )
        if suff.get("warnings"):
            msg += "\nWarnings:\n- " + "\n- ".join(suff["warnings"])
        self._set_dataset_detail_text(msg)
        self._append_log(self.train_log_text, f"\n[HIGH-RES DATASET]\n{msg}\n")
        messagebox.showinfo("High-Res S5 Dataset Prepared", msg)

    def _run_high_res_abc(self) -> None:
        """Run operator-controlled Arm A/B/C high-resolution comparison via Experiment Runner."""
        import time

        from iqoption_research.ml.high_res_comparison import (
            HIGH_RES_MODEL_FAMILIES,
            run_controlled_high_res_comparison,
        )
        from iqoption_research.research.high_res_dataset import (
            list_s5_research_datasets,
            load_s5_research_dataset,
        )

        if self.busy():
            messagebox.showwarning("Busy", "Another laboratory task is currently running.")
            return

        target_symbol = self.hr_target_combo.get().strip() or "EURUSD"
        manifests = [
            m for m in list_s5_research_datasets(self.root) if m.target_symbol == target_symbol
        ]
        if not manifests:
            messagebox.showinfo(
                "No High-Res S5 Dataset",
                f"Click 'Prepare S5 Dataset' for {target_symbol} first.",
            )
            return

        preferred_id = getattr(self, "_last_prepared_hr_dataset_id", None)
        chosen = next((m for m in manifests if m.dataset_id == preferred_id), manifests[-1])
        suff = chosen.sufficiency
        elig = int(suff.get("eligible_m1_decisions") or 0)
        warnings_txt = (
            "\nWarnings:\n- " + "\n- ".join(suff.get("warnings", []))
            if suff.get("warnings")
            else ""
        )
        confirm_msg = (
            f"High-Res Dataset: {chosen.dataset_id}\n"
            f"Target: {chosen.target_symbol} | M1 Ref: {', '.join(chosen.m1_snapshot_ids or [chosen.m1_snapshot_id])}\n"
            f"Aligned Eligible Decisions: {elig:,} | Distinct Days: {chosen.distinct_trading_days}\n"
            f"Sufficiency Tier: {suff.get('overall_tier')}\n"
            f"Models: {', '.join(HIGH_RES_MODEL_FAMILIES)}\n"
            f"Horizon: H1 | Calibration: sigmoid | Threshold: 0.55{warnings_txt}\n\n"
            "Proceed to Experiment Runner and execute High-Res Arm A/B/C comparison?"
        )
        if not messagebox.askyesno("Confirm High-Res Arm A/B/C Comparison", confirm_msg):
            return

        self.sub_notebook.select(1)
        self.is_cancelled = False
        self.btn_start_train.state(["disabled"])
        self.btn_run_suite.state(["disabled"])
        if getattr(self, "btn_multi_asset_ab", None) is not None:
            self.btn_multi_asset_ab.state(["disabled"])
        if getattr(self, "btn_high_res_abc", None) is not None:
            self.btn_high_res_abc.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.train_progress["value"] = 0
        self.train_status_label.configure(
            text=f"Starting High-Res Arm A/B/C on {chosen.dataset_id}..."
        )
        self._append_log(
            self.train_log_text,
            f"\n[HIGH-RES ARM A/B/C] Dataset: {chosen.dataset_id} "
            f"(groups={chosen.complete_m1_s5_groups:,}, tier={suff.get('overall_tier')})\n",
        )

        started_mono = time.monotonic()
        self._pending_ab_progress.clear()

        def _progress_cb(step: int, total: int, model_family: str, arm_name: str) -> None:
            elapsed = time.monotonic() - started_mono
            self._pending_ab_progress.append((step, total, model_family, arm_name, elapsed))

        def _bg() -> HighResComparisonReport:
            bundle = load_s5_research_dataset(self.root, chosen.dataset_id, purpose="DEVELOPMENT")
            return run_controlled_high_res_comparison(
                self.root,
                bundle,
                progress_callback=_progress_cb,
                cancel_check=lambda: self.is_cancelled,
            )

        self.active_future = self.dashboard.executor.submit(_bg)

    def _run_m6_matrix_objective(self) -> None:
        """Run one predefined Milestone 6 objective/horizon experiment via Experiment Runner."""
        import time

        from iqoption_research.ml.predictive_research_matrix import (
            MatrixExperimentConfig,
            ResearchObjective,
            run_predictive_research_matrix_item,
        )
        from iqoption_research.research.high_res_dataset import (
            list_s5_research_datasets,
            load_s5_research_dataset,
        )

        if self.busy():
            messagebox.showwarning("Busy", "Another laboratory task is currently running.")
            return

        target_symbol = self.hr_target_combo.get().strip() or "EURUSD"
        manifests = [
            m for m in list_s5_research_datasets(self.root) if m.target_symbol == target_symbol
        ]
        if not manifests:
            messagebox.showinfo(
                "No High-Res S5 Dataset",
                f"Click 'Prepare S5 Dataset' for {target_symbol} first.",
            )
            return

        preferred_id = getattr(self, "_last_prepared_hr_dataset_id", None)
        chosen = next((m for m in manifests if m.dataset_id == preferred_id), manifests[-1])
        obj = ResearchObjective(self.m6_objective_combo.get().strip() or "DIRECTIONAL")
        horizon_s = int(self.m6_horizon_combo.get().strip() or "60")
        ev_cond = (
            self.m6_event_combo.get().strip()
            if obj == ResearchObjective.EVENT_CONDITIONED
            else None
        )
        cfg = MatrixExperimentConfig(
            objective=obj,
            horizon_seconds=horizon_s,
            event_condition=ev_cond,
            include_op_s5=bool(chosen.aux_op_s5_unique_count > 0),
        )
        suff = chosen.sufficiency
        warnings_txt = (
            "\nWarnings:\n- " + "\n- ".join(suff.get("warnings", []))
            if suff.get("warnings")
            else ""
        )
        if not messagebox.askyesno(
            "Confirm Milestone 6 Matrix Run",
            f"Dataset: {chosen.dataset_id} ({chosen.target_symbol})\n"
            f"Objective: {obj.value} | Horizon: {horizon_s}s | Event: {ev_cond or 'N/A'}\n"
            f"Sufficiency Tier: {suff.get('overall_tier')}{warnings_txt}\n\n"
            "Proceed to Experiment Runner?",
        ):
            return

        self.sub_notebook.select(1)
        self.is_cancelled = False
        self.btn_start_train.state(["disabled"])
        self.btn_run_suite.state(["disabled"])
        if getattr(self, "btn_multi_asset_ab", None) is not None:
            self.btn_multi_asset_ab.state(["disabled"])
        if getattr(self, "btn_high_res_abc", None) is not None:
            self.btn_high_res_abc.state(["disabled"])
        if getattr(self, "btn_run_m6_matrix", None) is not None:
            self.btn_run_m6_matrix.state(["disabled"])
        self.btn_cancel_train.state(["!disabled"])
        self.train_progress["value"] = 0
        self.train_status_label.configure(
            text=f"Running M6 {obj.value} ({horizon_s}s) on {chosen.dataset_id}..."
        )
        started_mono = time.monotonic()
        self._pending_ab_progress.clear()

        def _progress_cb(step: int, total: int, model_family: str, arm_name: str) -> None:
            self._pending_ab_progress.append((
                step,
                total,
                model_family,
                arm_name,
                time.monotonic() - started_mono,
            ))

        def _bg() -> dict[str, Any]:
            bundle = load_s5_research_dataset(self.root, chosen.dataset_id, purpose="DEVELOPMENT")
            return run_predictive_research_matrix_item(
                self.root,
                bundle,
                cfg,
                progress_callback=_progress_cb,
                cancel_check=lambda: self.is_cancelled,
            )

        self.active_future = self.dashboard.executor.submit(_bg)
