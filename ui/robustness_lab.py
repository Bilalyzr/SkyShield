"""Robustness Lab: E1-E9 results as interactive charts, plus a CSV export.

Reads ``data/artifacts/experiment_metrics.json`` (written by
``scripts.run_experiments``) through the backend's
``/api/v1/experiments/metrics`` route. The export's aggregated leaves are
``{"mean": ..., "std": ..., "per_seed": [...]}``; the ``_mean`` helper unwraps
either that shape or a raw number, so the view tolerates both a multi-seed
aggregate and a single-seed run.

Each chart answers one research question: RQ1 adaptive recall (E3), RQ2
physics ablation (E4), RQ3 the clean-vs-robust trade-off (E5), RQ4
cross-region drop (E6), RQ5 poisoning vs. sanitization (E7), plus E1 detector
comparison, E2 attack-family recall and E8 CPU latency. Headline tiles carry
the E9 SHAP agreement next to the other key results; E1-E9 all appear in the
summary table and its CSV export.
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any

import plotly.graph_objects as go
from nicegui import ui

from ml_pipeline import config
from . import layout

METRICS_ROUTE = "/api/v1/experiments/metrics"


def _mean(node: Any, key: str | None = None) -> float:
    """A metric's mean from either an aggregate dict or a raw number (NaN when missing)."""
    if key is not None and isinstance(node, dict):
        node = node.get(key)
    if isinstance(node, dict):
        value = node.get("mean")
        return float(value) if value is not None else float("nan")
    try:
        return float(node)
    except (TypeError, ValueError):
        return float("nan")


def _finite(*values: float) -> bool:
    return any(math.isfinite(value) for value in values)


def _std(node: Any, key: str | None = None) -> float:
    if key is not None and isinstance(node, dict):
        node = node.get(key)
    if isinstance(node, dict):
        value = node.get("std")
        return float(value) if value is not None else 0.0
    return 0.0


def _per_seed(node: Any, key: str) -> list:
    """Per-seed values of ``node[key]``: stored either as a plain list or inside an aggregate."""
    value = node.get(key, []) if isinstance(node, dict) else []
    return value.get("per_seed", []) if isinstance(value, dict) else value if isinstance(value, list) else []


def _per_class(node: Any, key: str) -> list:
    """Per-seed ``{class: value}`` dicts of ``node[key]`` (an E2 per-class metric).

    An export keeps one aggregate per class, ``{"1": {"mean": ..., "per_seed": [...]}, ...}``.
    Exports written before the harness kept that schema keep the list of
    per-seed dicts itself; a class a seed's test split did not hold is absent
    there and ``None`` in a current export.
    """
    value = node.get(key, []) if isinstance(node, dict) else []
    if not isinstance(value, dict):
        return value if isinstance(value, list) else []
    if "per_seed" in value:
        return value["per_seed"]
    length = max((len(series.get("per_seed", [])) for series in value.values() if isinstance(series, dict)), default=0)
    return [{tag: series["per_seed"][index] for tag, series in value.items()
             if isinstance(series, dict) and index < len(series.get("per_seed", []))} for index in range(length)]


def _pct(value: float) -> str:
    return f"{value:.0%}" if math.isfinite(value) else "n/a"


def _empty(figure: go.Figure, message: str) -> go.Figure:
    figure.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                          font=dict(color=layout.THEME["muted"], size=12))
    return figure


def _frame(title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(**layout.PLOT_LAYOUT)
    figure.update_layout(title=dict(text=title, font=dict(size=12, color=layout.THEME["text"]), x=0, xanchor="left"))
    return figure


# ---------------------------------------------------------------------------
# One chart per experiment / research question
# ---------------------------------------------------------------------------


def e1_detector_comparison(experiments: dict) -> go.Figure:
    """E1: detection rate and false-alarm rate of every detector on the untouched test split."""
    e1 = experiments.get("E1", {})
    detectors = (("random_forest", "Random forest"), ("xgboost", "XGBoost"),
                 ("lstm_classifier", "LSTM classifier"), ("lstm_autoencoder", "LSTM autoencoder"))
    detection = [_mean(e1.get(key, {}), "detection_rate") for key, _ in detectors]
    false_alarm = [_mean(e1.get(key, {}), "false_alarm_rate") for key, _ in detectors]
    figure = _frame("E1 · Detector comparison on the held-out test split")
    if not _finite(*detection):
        return _empty(figure, "E1 not available in this export")
    names = [label for _, label in detectors]
    figure.add_trace(go.Bar(x=names, y=detection, name="detection rate", marker_color=layout.THEME["accent"],
                            text=[_pct(value) for value in detection], textposition="outside"))
    figure.add_trace(go.Bar(x=names, y=false_alarm, name="false-alarm rate", marker_color=layout.THEME["high"],
                            text=[_pct(value) for value in false_alarm], textposition="outside"))
    figure.update_layout(barmode="group", yaxis_range=[0, 1.1], height=300)
    return figure


def e2_family_recall(experiments: dict) -> go.Figure:
    """E2: recall per attack family of the family classifiers (class 0 is benign and left out).

    Seeds where a family was absent are left out; present seeds are weighted
    by the family's support, so a seed with few examples does not dominate.
    """
    e2 = experiments.get("E2", {})
    families = [(label.value, label.name.lower()) for label in config.TrackLabel if label != config.TrackLabel.CLEAN]
    figure = _frame("E2 · Attack-family recall of the family classifiers")
    drew = False
    for key, label, colour in (("xgboost", "XGBoost", layout.THEME["accent"]),
                               ("lstm_classifier", "LSTM classifier", layout.THEME["high"])):
        node = e2.get(key, {})
        recalls = _per_class(node, "per_class_recall")
        supports = _per_class(node, "per_class_support")
        values = []
        for class_id, _ in families:
            recall_sum = support_sum = 0.0
            tag = str(class_id)
            for index, per_class in enumerate(recalls):
                if not isinstance(per_class, dict) or per_class.get(tag) is None or index >= len(supports):
                    continue  # the seed's test split holds no window of this family
                support = float(supports[index].get(tag) or 0.0) if isinstance(supports[index], dict) else 0.0
                recall_sum += float(per_class[tag]) * support
                support_sum += support
            values.append(recall_sum / support_sum if support_sum else float("nan"))
        if _finite(*values):
            drew = True
            figure.add_trace(go.Bar(x=[name for _, name in families], y=values, name=label, marker_color=colour,
                                    text=[_pct(value) for value in values], textposition="outside"))
    if not drew:
        return _empty(figure, "E2 not available in this export")
    figure.update_layout(barmode="group", yaxis_range=[0, 1.1], height=300)
    return figure


def rq1_adaptive_recall(experiments: dict) -> go.Figure:
    """E3: recall of the sequence detector as the perturbation budget grows."""
    e3 = experiments.get("E3", {})
    figure = _frame("RQ1 · Clean vs. adaptive adversarial recall (E3)")
    drew = False
    for attack, colour in (("fgsm", layout.THEME["accent"]), ("pgd", layout.THEME["high"])):
        points = []
        for key, entry in e3.items():
            if key.startswith(f"{attack}_eps") and isinstance(entry, dict):
                recall = _mean(entry, "attacked_recall")
                if math.isfinite(recall):
                    points.append((float(key.rsplit("_eps", 1)[1]), recall))
        if points:
            drew = True
            points.sort()
            figure.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], mode="lines+markers",
                                        name=f"{attack.upper()} recall", line=dict(color=colour, width=2)))
    clean = next((_mean(entry, "clean_recall") for entry in e3.values()
                  if isinstance(entry, dict) and _finite(_mean(entry, "clean_recall"))), float("nan"))
    if _finite(clean):
        figure.add_hline(y=clean, line_dash="dash", line_color=layout.THEME["normal"],
                         annotation_text=f"clean recall {clean:.2f}", annotation_font_color=layout.THEME["normal"])
    if not drew:
        return _empty(figure, "E3 has no evaluated attack slices in this export")
    figure.update_layout(xaxis_title="perturbation budget ε (L-inf, standardized)", yaxis_title="attacked recall",
                         yaxis_range=[0, 1], height=300)
    return figure


def rq2_physics_ablation(experiments: dict) -> go.Figure:
    """E4: detection recall and FAR with vs. without the physics layer."""
    e4 = experiments.get("E4", {})
    variants = [("ml_only", "ML only"), ("fusion_without_physics", "Fusion w/o physics"), ("fusion_with_physics", "Fusion with physics")]
    recall = [_mean(e4.get(key, {}), "detection_recall") for key, _ in variants]
    far = [_mean(e4.get(key, {}), "false_alarm_rate") for key, _ in variants]
    recall_std = [_std(e4.get(key, {}), "detection_recall") for key, _ in variants]
    figure = _frame("RQ2 · Physics layer ablation (E4)")
    if not _finite(*recall):
        return _empty(figure, "E4 not available in this export")
    figure.add_trace(go.Bar(x=[label for _, label in variants], y=recall, name="detection recall",
                            marker_color=layout.THEME["accent"], error_y=dict(array=recall_std, color=layout.THEME["muted"])))
    figure.add_trace(go.Bar(x=[label for _, label in variants], y=far, name="false-alarm rate",
                            marker_color=layout.THEME["high"]))
    figure.update_layout(barmode="group", yaxis_range=[0, 1], height=300)
    return figure


def rq3_training_tradeoff(experiments: dict) -> go.Figure:
    """E5: clean vs. robust accuracy before and after adversarial training."""
    e5 = experiments.get("E5", {})
    variants = [("standard", "Standard"), ("hardened", "Adversarially trained")]
    robust = [_mean(e5.get(key, {}), "robust_accuracy") for key, _ in variants]
    clean = [_mean(e5.get(key, {}), "clean_accuracy") for key, _ in variants]
    robust_std = [_std(e5.get(key, {}), "robust_accuracy") for key, _ in variants]
    clean_std = [_std(e5.get(key, {}), "clean_accuracy") for key, _ in variants]
    figure = _frame("RQ3 · Adversarial training trade-off (E5)")
    if not _finite(*robust, *clean):
        return _empty(figure, "E5 not available in this export")
    figure.add_trace(go.Bar(name="robust accuracy (under PGD)", x=[label for _, label in variants], y=robust,
                            marker_color=layout.THEME["high"], error_y=dict(array=robust_std, color=layout.THEME["muted"])))
    figure.add_trace(go.Bar(name="clean accuracy", x=[label for _, label in variants], y=clean,
                            marker_color=layout.THEME["normal"], error_y=dict(array=clean_std, color=layout.THEME["muted"])))
    figure.update_layout(barmode="group", yaxis_range=[0, 1], height=300)
    return figure


def rq4_generalization(experiments: dict) -> go.Figure:
    """E6: F1 in-domain vs. unseen regions and unseen days."""
    e6 = experiments.get("E6", {})
    variants = [("in_domain", "In-domain"), ("cross_region", "Unseen regions"), ("cross_time", "Unseen days")]
    f1 = [_mean(e6.get(key, {}), "f1") for key, _ in variants]
    f1_std = [_std(e6.get(key, {}), "f1") for key, _ in variants]
    figure = _frame("RQ4 · Cross-region / cross-time generalization (E6)")
    if not _finite(*f1):
        return _empty(figure, "E6 not available in this export")
    band_colours = [layout.THEME["normal"], layout.THEME["elevated"], layout.THEME["high"]]
    figure.add_trace(go.Bar(x=[label for _, label in variants], y=f1, marker_color=band_colours,
                            error_y=dict(array=f1_std, color=layout.THEME["muted"]), showlegend=False,
                            text=[_pct(value) for value in f1], textposition="outside"))
    figure.update_layout(yaxis_range=[0, 1.1], height=300)
    return figure


def rq5_poisoning(experiments: dict) -> go.Figure:
    """E7: detection rate vs. poison rate, poisoned vs. sanitized training."""
    e7 = experiments.get("E7", {})
    poisoned, sanitized, baseline = [], [], []
    for key in sorted(e7):
        entry = e7[key]
        if not isinstance(entry, dict) or "poisoned" not in entry:
            continue
        rate = _mean(entry["poisoned"], "actual_poison_rate")
        poisoned.append((rate, _mean(entry["poisoned"], "detection_rate")))
        sanitized.append((rate, _mean(entry["sanitized"], "detection_rate")))
        baseline.append(_mean(entry, "clean_baseline"))
    figure = _frame("RQ5 · Poisoning vs. outlier-filtered sanitization (E7)")
    if not poisoned:
        return _empty(figure, "E7 not available in this export")
    figure.add_trace(go.Scatter(x=[r for r, _ in poisoned], y=[v for _, v in poisoned], mode="lines+markers",
                                name="poisoned training", line=dict(color=layout.THEME["high"], width=2)))
    figure.add_trace(go.Scatter(x=[r for r, _ in sanitized], y=[v for _, v in sanitized], mode="lines+markers",
                                name="sanitized retraining", line=dict(color=layout.THEME["accent"], width=2)))
    clean = next((value for value in baseline if math.isfinite(value)), float("nan"))
    if _finite(clean):
        figure.add_hline(y=clean, line_dash="dash", line_color=layout.THEME["normal"],
                         annotation_text=f"clean training {clean:.2f}", annotation_font_color=layout.THEME["normal"])
    figure.update_layout(xaxis_title="poison rate (share of training labels flipped)", yaxis_title="detection rate",
                         yaxis_range=[0, 1], height=300)
    return figure


def e8_latency(experiments: dict) -> go.Figure:
    """E8: per-update CPU latency per seed against the one-second budget."""
    e8 = experiments.get("E8", {})
    per_seed = e8.get("per_update_latency_ms", {})
    values = per_seed.get("per_seed", []) if isinstance(per_seed, dict) else []
    figure = _frame("E8 · CPU inference latency per single-track update")
    if not values:
        return _empty(figure, "E8 not available in this export")
    figure.add_trace(go.Bar(x=[f"seed {index + 1}" for index in range(len(values))], y=values, marker_color=layout.THEME["accent"],
                            name="mean latency (ms)", text=[f"{value:.0f}" for value in values], textposition="outside"))
    figure.add_hline(y=_mean(e8, "budget_ms"), line_dash="dash", line_color=layout.THEME["high"],
                     annotation_text="1 s budget", annotation_font_color=layout.THEME["high"])
    figure.add_hline(y=_mean(e8, "per_update_latency_ms"), line_color=layout.THEME["elevated"],
                     annotation_text=f"mean {_mean(e8, 'per_update_latency_ms'):.0f} ms", annotation_font_color=layout.THEME["elevated"])
    figure.update_layout(yaxis_title="milliseconds", height=260, showlegend=False)
    return figure


# ---------------------------------------------------------------------------
# Headline tiles, summary table and CSV export
# ---------------------------------------------------------------------------

#: Headline tiles above the charts: (experiment, caption, path, metric, unit).
KPI_ROWS: tuple[tuple[str, str, str | None, str, str], ...] = (
    ("E4", "Detection recall · fusion with physics", "fusion_with_physics", "detection_recall", "pct"),
    ("E5", "Robust accuracy · adversarially trained", "hardened", "robust_accuracy", "pct"),
    ("E6", "Cross-region F1 · unseen regions", "cross_region", "f1", "pct"),
    ("E8", "Mean CPU latency per track update", None, "per_update_latency_ms", "ms"),
    ("E9", "SHAP agreement with attack mechanics", None, "shap_attack_mechanic_agreement", "pct"),
)

SUMMARY_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("E1", "Baseline comparison", "random_forest", "detection_rate"),
    ("E1", "Baseline comparison", "xgboost", "detection_rate"),
    ("E1", "Baseline comparison", "xgboost", "false_alarm_rate"),
    ("E1", "Baseline comparison", "xgboost", "roc_auc"),
    ("E3", "Adaptive adversary (PGD ε=0.3)", "pgd_eps0.3", "attack_success_rate"),
    ("E4", "Physics ablation", "fusion_with_physics", "detection_recall"),
    ("E4", "Physics ablation", "fusion_without_physics", "detection_recall"),
    ("E5", "Adversarial training", "hardened", "robust_accuracy"),
    ("E6", "Cross-region", "cross_region", "f1"),
    ("E6", "Cross-region", "cross_region", "f1_drop"),
    ("E7", "Poisoning", "rate0.01", "clean_baseline"),
    ("E8", "Latency", None, "per_update_latency_ms"),
    ("E9", "SHAP agreement", None, "shap_attack_mechanic_agreement"),
)


def summary_rows(experiments: dict) -> list[tuple[str, str, str, float, float]]:
    """(experiment, metric, detail, mean, std) for the headline results, in :data:`SUMMARY_ROWS` order.

    ``detail`` names the model and the metric (``fusion_with_physics · detection_recall``)
    and is unique per row; mean and std are NaN when the export lacks the metric.
    """
    rows = []
    for experiment, label, path, metric in SUMMARY_ROWS:
        mean, std = aggregate(experiments, experiment, path, metric)
        rows.append((experiment, label, " · ".join(filter(None, (path, metric))), mean, std))
    return rows


def aggregate(experiments: dict, experiment: str, path: str | None, metric: str) -> tuple[float, float]:
    """(mean, std) of one metric; NaN when the export does not carry it."""
    node: Any = experiments.get(experiment, {})
    for key in filter(None, (path,)):
        node = node.get(key, {}) if isinstance(node, dict) else {}
    return _mean(node, metric), _std(node, metric)


def kpi_values(experiments: dict) -> list[tuple[str, float, str]]:
    """(caption, value, formatted) for each headline tile; NaN when the export lacks the metric."""
    values = []
    for experiment, caption, path, metric, unit in KPI_ROWS:
        value = aggregate(experiments, experiment, path, metric)[0]
        values.append((caption, value, format_kpi(value, unit)))
    return values


def format_kpi(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value:.0f} ms" if unit == "ms" else f"{value:.0%}"


def to_csv(experiments: dict) -> str:
    """The headline results as CSV data: plain numbers (empty when absent), UTF-8 with a byte-order
    mark so spreadsheets open it directly."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["experiment", "metric", "detail", "mean", "std"])
    for experiment, label, detail, mean, std in summary_rows(experiments):
        writer.writerow([experiment, label.replace("ε", "epsilon"), detail,
                         f"{mean:.4f}" if math.isfinite(mean) else "", f"{std:.4f}" if math.isfinite(std) else ""])
    return "\ufeff" + buffer.getvalue()


def summary_table_rows(experiments: dict) -> list[dict]:
    """The summary table's rows, formatted for display."""
    return [
        {"experiment": experiment, "metric": label, "detail": detail,
         "mean": f"{mean:.3f}" if math.isfinite(mean) else "n/a",
         "std": f"± {std:.3f}" if math.isfinite(std) else "n/a"}
        for experiment, label, detail, mean, std in summary_rows(experiments)
    ]


async def load(api: layout.ApiClient) -> tuple[dict | None, str | None]:
    """``(export, error)``: the experiments export, or why the route failed.

    A missing export is not an error: the first element is then None and the
    caller tells the operator how to produce it.
    """
    try:
        payload = await api.get(METRICS_ROUTE)
    except layout.ApiError as error:
        return None, f"The metrics route failed: {error}"
    if not payload.get("available"):
        return None, None
    return payload.get("export"), None


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------

#: Chart builders in display order, two per row.
CHARTS = (
    e1_detector_comparison,
    rq1_adaptive_recall,
    rq2_physics_ablation,
    rq3_training_tradeoff,
    rq4_generalization,
    rq5_poisoning,
    e2_family_recall,
    e8_latency,
)


def register_tab(api: layout.ApiClient, tabs) -> None:
    """The Robustness Lab tab.

    The headline tiles and the summary table load with the page. The charts
    are created the first time the tab is opened: a hidden tab panel is kept
    out of the DOM (NiceGUI keeps inactive panels alive), and plotly cannot
    size a chart that is not displayed.
    """
    with ui.column().classes("w-full q-pa-lg gap-3"):
        with ui.row().classes("items-center w-full no-wrap"):
            with ui.column().classes("gap-0"):
                ui.label("Robustness Lab").classes("text-h6 font-bold")
                ui.label("Multi-seed results of experiments E1–E9. Bars and lines are interactive; hover for exact values.").classes(
                    "text-caption text-[#8b9bb4]")
            ui.space()
            export = ui.button("Export summary CSV", icon="download").props("unelevated color=sky")
        tiles = ui.row().classes("w-full gap-3 flex-wrap")
        values: list = []
        with tiles:
            for _, caption, *_ in KPI_ROWS:
                with ui.card().classes("sky-panel q-pa-sm").props("flat").style("flex: 1 1 180px; min-width: 0"):
                    ui.label(caption).classes("text-[10px] tracking-wide text-[#8b9bb4] font-bold")
                    values.append(ui.label("—").classes("text-h5 sky-num font-bold q-mt-xs"))
        status = ui.label("Loading experiment export …").classes("text-caption text-[#8b9bb4]")
        charts = ui.column().classes("w-full gap-3")
        table_holder = ui.column().classes("w-full")
    loaded = {"export": None, "charts": False}

    def paint_values(export_data: dict | None) -> None:
        for label, (_, _, formatted) in zip(values, kpi_values(export_data.get("experiments", {})) if export_data else []):
            label.set_text(formatted)

    async def render_charts(export_data: dict) -> None:
        """Create the plotly elements; must run while the lab panel is attached."""
        experiments = export_data.get("experiments", {})
        charts.clear()
        with charts:
            for start in range(0, len(CHARTS), 2):
                with ui.row().classes("w-full gap-3 items-stretch flex-wrap"):
                    for builder in CHARTS[start:start + 2]:
                        with ui.card().classes("sky-panel q-pa-sm").props("flat").style("flex: 1 1 460px; min-width: 0"):
                            ui.plotly(layout.fixed_figure(builder(experiments))).classes("w-full")

    async def load_export() -> None:
        export_data, error = await load(api)
        loaded["export"] = export_data
        table_holder.clear()
        if export_data is None:
            for label in values:
                label.set_text("n/a")
            status.set_text(
                error or "No experiment export found. Run `python -m scripts.run_experiments` to produce "
                "data/artifacts/experiment_metrics.json."
            )
            export.disable()
            return
        experiments = export_data.get("experiments", {})
        seeds = export_data.get("seeds", [])
        status.set_text(
            f"Loaded {len(seeds)} seed(s) ({', '.join(str(seed) for seed in seeds)}) · generated "
            f"{str(export_data.get('generated_utc', ''))[:19]} UTC · means across seeds, bars show ±1 std"
        )
        paint_values(export_data)
        with table_holder:
            with ui.card().classes("sky-panel w-full q-pa-sm").props("flat"):
                ui.label("SUMMARY METRICS").classes("text-[10px] tracking-widest text-[#8b9bb4] font-bold q-mb-xs")
                ui.table(
                    columns=[{"name": "experiment", "label": "Exp", "field": "experiment", "align": "left"},
                             {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                             {"name": "detail", "label": "Model · metric", "field": "detail", "align": "left"},
                             {"name": "mean", "label": "Mean", "field": "mean", "align": "right"},
                             {"name": "std", "label": "Std", "field": "std", "align": "right"}],
                    rows=summary_table_rows(experiments),
                    row_key="detail",
                ).props("dense dark flat bordered").classes("sky-num w-full")
        if loaded["charts"]:
            await render_charts(export_data)

    def paint(reason: str) -> None:
        """On the first visit, start the charts once the panel has slid in."""
        if reason == "tab" and tabs.value == "lab" and not loaded["charts"]:
            loaded["charts"] = True
            if loaded["export"] is not None:
                ui.timer(0.35, lambda: render_charts(loaded["export"]), once=True)

    async def do_export():
        export_data, error = await load(api)
        if export_data is None:
            ui.notify(error or "No experiment export to download", type="warning", position="bottom-right")
            return
        # ui.download(...) would send a string as a URL; .content always downloads it as a file
        ui.download.content(to_csv(export_data.get("experiments", {})), filename="skyshield_summary_metrics.csv",
                            media_type="text/csv; charset=utf-8")
        ui.notify("Summary CSV exported", type="positive", position="bottom-right")

    export.on("click", do_export)
    ui.timer(0.1, load_export, once=True)
    layout.register_painter(paint)
