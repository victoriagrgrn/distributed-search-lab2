"""Aggregate simulation output, verify pairings, and render report figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


SCENARIOS = ("stable", "churn", "mass")
ALGORITHMS = ("kademlia", "ping_pong")
SCENARIO_NAMES = dict(zip(SCENARIOS, ("Стабильная", "Смена узлов", "Массовый отказ")))
ALGORITHM_NAMES = dict(zip(ALGORITHMS, ("Kademlia", "ping-pong")))
COLORS = dict(zip(ALGORITHMS, ("#275788", "#ac542b")))
METRICS = (
    ("hops", "Логические хопы", ""),
    ("latency_ms", "Задержка", "мс"),
    ("messages", "Сообщения на поиск", ""),
    ("state_size", "Контакты на узел", ""),
    ("success_pct", "Успешные поиски", "%"),
    ("maintenance_rate", "Обслуживание", "сооб./(узел·с)"),
)
KEYS = ["seed", "scenario", "algorithm"]


def validate(data: pd.DataFrame, state: pd.DataFrame, cfg: dict) -> None:
    expected_runs = len(cfg["seeds"]) * len(SCENARIOS) * len(ALGORITHMS)
    sizes = data.groupby(KEYS).size()
    if len(sizes) != expected_runs or not (sizes == cfg["lookups"]).all():
        raise ValueError("Incomplete simulation output")
    if data.duplicated(KEYS + ["request"]).any():
        raise ValueError("Duplicate request IDs")
    paired = data.pivot(index=["seed", "scenario", "request"], columns="algorithm",
                        values=["time_s", "active_replicas"])
    for field in ("time_s", "active_replicas"):
        if not (paired[field]["kademlia"] == paired[field]["ping_pong"]).all():
            raise ValueError(f"Unpaired requests or replica availability: {field}")
    values = data.loc[data.success == 1]
    if (values.active_replicas < 1).any() or values.hops.isna().any():
        raise ValueError("Invalid successful lookup")
    if (values.latency_ms > cfg["lookup_timeout_ms"]).any() or (data.messages < 0).any():
        raise ValueError("Timing or traffic invariant violated")
    if (data.loc[data.success == 0, "hops"].notna()).any():
        raise ValueError("Unsuccessful lookup recorded a hop count")
    steady = state[state.scenario == "stable"]
    churn = state[state.scenario == "churn"]
    mass = state[(state.scenario == "mass") & (state.time_s == cfg["event_s"])]
    offline = round(cfg["nodes"] * cfg["failure_fraction"])
    if not ((steady.alive == cfg["nodes"]).all() and
            (churn.alive == cfg["nodes"] - offline).all() and
            (mass.alive == cfg["nodes"] - offline).all()):
        raise ValueError("Unexpected number of active nodes")


def aggregate(data: pd.DataFrame, state: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    positive = data[data.success == 1]
    all_lookups = data.groupby(keys).agg(
        requests=("success", "size"),
        successful=("success", "sum"),
        messages_any=("messages", "mean"),
    )
    no_replica = data[data.active_replicas == 0].groupby(keys).size().rename("without_replica")
    successes = positive.groupby(keys).agg(
        hops=("hops", "mean"),
        hops_sd=("hops", "std"),
        transport_hops=("transport_hops", "mean"),
        latency_ms=("latency_ms", "mean"),
        latency_sd=("latency_ms", "std"),
        latency_p95=("latency_ms", lambda values: values.quantile(0.95)),
        messages=("messages", "mean"),
        messages_sd=("messages", "std"),
    )
    upkeep = state.groupby(keys).agg(
        state_size=("state_size", "mean"),
        mean_alive=("alive", "mean"),
        maintenance=("maintenance_sent", "sum"),
        active_node_seconds=("node_seconds", "sum"),
    )
    out = all_lookups.join(successes).join(upkeep).join(no_replica).reset_index()
    out["without_replica"] = out.without_replica.fillna(0).astype(int)
    out["success_pct"] = 100 * out.successful / out.requests
    out["maintenance_rate"] = out.maintenance / out.active_node_seconds
    return out


def recovery(windows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    interval = cfg["window_s"]
    shock = cfg["event_s"]
    for (seed, scenario, algorithm), part in windows[windows.scenario != "stable"].groupby(KEYS):
        pre = part[(part.window >= shock - 60) & (part.window < shock)]
        baseline = 100 * pre.successful.sum() / pre.requests.sum()
        threshold = baseline - cfg["recovery_tolerance_pp"]
        post = part[part.window >= shock].sort_values("window")
        qualify = post.success_pct.to_numpy() >= threshold
        first = next((i for i in range(len(qualify) - 1) if qualify[i] and qualify[i + 1]), None)
        first_bin_end = int(post.iloc[first].window + interval - shock) if first is not None else None
        rows.append((seed, scenario, algorithm, baseline, float(post.iloc[0].success_pct),
                     float(post.success_pct.min()), first_bin_end, first == 0))
    return pd.DataFrame(rows, columns=KEYS + ["baseline_pct", "first_post_pct", "lowest_post_pct",
                                           "recovery_s", "first_window"])


def figure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": "#8b939c", "axes.labelcolor": "#24303b",
        "text.color": "#24303b", "xtick.color": "#3c4751", "ytick.color": "#3c4751",
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def save(fig: plt.Figure, root: Path, name: str) -> None:
    fig.savefig(root / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def add_grid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#dbe1e7", linewidth=0.55)
    ax.set_axisbelow(True)


def metric_caption(name: str, unit: str) -> str:
    return f"{name}, {unit}" if unit else name


def summary_chart(summary: pd.DataFrame, root: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.4), layout="constrained")
    places = np.arange(len(SCENARIOS))
    for ax, (metric, label, unit) in zip(axes.flat, METRICS):
        for i, algorithm in enumerate(ALGORITHMS):
            section = summary[summary.algorithm == algorithm].set_index("scenario").loc[list(SCENARIOS)]
            ax.bar(places + (i - 0.5) * 0.34, section[metric], width=0.34,
                   color=COLORS[algorithm], label=ALGORITHM_NAMES[algorithm])
        ax.set_title(metric_caption(label, unit))
        ax.set_xticks(places, ("Стабильная", "Смена", "Массовый"))
        if metric == "messages":
            ax.set_yscale("log")
        if metric == "success_pct":
            ax.set_ylim(0, 106)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if metric != "messages":
            ax.yaxis.set_major_locator(MaxNLocator(5))
        add_grid(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    save(fig, root, "summary")


def hop_chart(data: pd.DataFrame, root: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35), sharey=True, layout="constrained")
    successful = data[data.success == 1]
    end = int(successful.hops.max())
    places = np.arange(end + 1)
    for scenario, ax in zip(SCENARIOS, axes):
        for i, algorithm in enumerate(ALGORITHMS):
            hops = successful.loc[(successful.scenario == scenario) & (successful.algorithm == algorithm), "hops"]
            counts = (hops.value_counts(normalize=True).reindex(places, fill_value=0) * 100)
            ax.bar(places + (i - 0.5) * 0.36, counts, width=0.36,
                   color=COLORS[algorithm], label=ALGORITHM_NAMES[algorithm])
        ax.set_title(SCENARIO_NAMES[scenario])
        ax.set_xlabel("Логические хопы")
        ax.set_xticks(places)
        add_grid(ax)
    axes[0].set_ylabel("Доля успешных запросов, %")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    save(fig, root, "hops")


def time_chart(windows: pd.DataFrame, cfg: dict, root: Path, name: str, metrics: tuple) -> None:
    means = windows.groupby(["scenario", "algorithm", "window"]).mean(numeric_only=True).reset_index()
    fig, axes = plt.subplots(3, 3, figsize=(11.4, 7.0), sharex=True, sharey="row", layout="constrained")
    for (metric, title, unit), row in zip(metrics, axes):
        for scenario, ax in zip(SCENARIOS, row):
            for i, algorithm in enumerate(ALGORITHMS):
                part = means[(means.scenario == scenario) & (means.algorithm == algorithm)]
                ax.plot(part.window + cfg["window_s"] / 2, part[metric], label=ALGORITHM_NAMES[algorithm],
                        color=COLORS[algorithm], linestyle="-" if i == 0 else "--",
                        linewidth=1.5, marker="o" if i == 0 else None, markersize=1.9)
            if scenario != "stable":
                ax.axvline(cfg["event_s"], color="#617283", linestyle=":", linewidth=1)
            if scenario == "mass":
                ax.axvspan(cfg["event_s"], cfg["mass_first_return_s"], color="#ebeff3", zorder=0)
            ax.set_xlim(0, cfg["duration_s"])
            ax.set_xticks(np.arange(0, cfg["duration_s"] + 1, 120))
            if metric == "messages":
                ax.set_yscale("log")
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4))
            if metric == "success_pct":
                ax.set_ylim(max(0.0, float(means.success_pct.min()) - 0.045), 100.024)
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=2))
            add_grid(ax)
        row[0].set_ylabel(metric_caption(title, unit))
    for scenario, ax in zip(SCENARIOS, axes[0]):
        ax.set_title(SCENARIO_NAMES[scenario])
    for ax in axes[-1]:
        ax.set_xlabel("Время симуляции, с")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    save(fig, root, name)


def recovery_chart(recovered: pd.DataFrame, root: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True, layout="constrained")
    for scenario, ax in zip(("churn", "mass"), axes):
        part = recovered[recovered.scenario == scenario]
        seeds = sorted(part.seed.unique())
        for i, algorithm in enumerate(ALGORITHMS):
            algorithm_rows = part[part.algorithm == algorithm].set_index("seed").loc[seeds]
            values = algorithm_rows.recovery_s.to_numpy(dtype=float)
            ax.bar(np.arange(len(seeds)) + (i - 0.5) * 0.34, values, width=0.34,
                   color=COLORS[algorithm], label=ALGORITHM_NAMES[algorithm])
            for index, value in enumerate(values):
                if np.isnan(value):
                    ax.text(index + (i - 0.5) * 0.34, 2, "×", color=COLORS[algorithm], ha="center")
        ax.set_xticks(np.arange(len(seeds)), np.arange(1, len(seeds) + 1))
        ax.set_title(SCENARIO_NAMES[scenario])
        ax.set_xlabel("Повтор")
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        add_grid(ax)
    axes[0].set_ylabel("Оценка восстановления, с")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2)
    save(fig, root, "recovery")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("variant20.json"))
    parser.add_argument("--data", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    lookups = pd.read_csv(args.data / "lookups.csv.gz")
    state = pd.read_csv(args.data / "maintenance.csv")
    validate(lookups, state, cfg)
    state["node_seconds"] = state.alive * state.duration_s
    window = cfg["window_s"]
    lookups["window"] = ((lookups.time_s // window) * window).astype(int)
    state["window"] = (state.time_s // window) * window
    by_run = aggregate(lookups, state, KEYS)
    summary = aggregate(lookups, state, ["scenario", "algorithm"])
    windows = aggregate(lookups, state, KEYS + ["window"])
    recovery_table = recovery(windows, cfg)
    variability = by_run.groupby(["scenario", "algorithm"]).success_pct.std().rename("success_run_sd")
    summary = summary.join(variability, on=["scenario", "algorithm"])
    for name, table in (("summary", summary), ("by_run", by_run), ("windows", windows), ("recovery", recovery_table)):
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8g")
    figure_style()
    summary_chart(summary, args.out)
    hop_chart(lookups, args.out)
    time_chart(windows, cfg, args.out, "time_performance", METRICS[:3])
    time_chart(windows, cfg, args.out, "time_reliability", (METRICS[4], METRICS[3], METRICS[5]))
    recovery_chart(recovery_table, args.out)
    print(summary[["scenario", "algorithm", "requests", "success_pct", "without_replica", "hops",
                   "transport_hops", "latency_ms", "messages", "state_size", "maintenance_rate"]].to_string(index=False))
    print(recovery_table.groupby(["scenario", "algorithm"]).recovery_s.agg(["count", "median", "max"]))
    print(f"{len(lookups):,} lookups and {len(state):,} maintenance observations validated.")


if __name__ == "__main__":
    main()
