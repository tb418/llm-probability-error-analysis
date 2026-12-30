import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns

MODEL_COLORS = {
    "gpt-6-luna": "#1f7a4d",
    "gpt-oss-120b": "#2f6fed",
    "deepseek-v4.1-flash-1214": "#7c3aed",
    "nemotron-3.5-lightning": "#c47b12",
    "gpt-oss-20b": "#db2777",
    "llama-3.1-8b-instruct": "#b42318",
}

SECTION_LABELS = {
    1: "S1\naxioms",
    2: "S2\nconditional",
    3: "S3\nRVs",
    4: "S4\ndiscrete",
    5: "S5\ncontinuous",
    6: "S6\nbivariate",
    7: "S7\nlimits",
    8: "S8\nprocesses",
}

REASONING_ORDER = {"max": 0, "high": 1, "medium": 2, "low": 3, "none": 4}
REASONING_LEVELS = ["low", "medium", "high", "max"]

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "accuracy_high_contrast",
    [
        (0.00, "#a50026"),
        (0.40, "#d73027"),
        (0.60, "#f46d43"),
        (0.75, "#feca7b"),
        (0.80, "#fee090"),
        (0.875, "#e1f3f6"),
        (0.92, "#7fb4d5"),
        (0.96, "#4168ae"),
        (0.98, "#2f338e"),
        (1.00, "#1a1a4e"),
    ],
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate graphs from logs.")

    parser.add_argument("files", nargs="+", type=pathlib.Path, metavar="FILE", help="Run files")
    parser.add_argument("-p", "--problems", type=pathlib.Path, default=pathlib.Path("data/problems.jsonl"), help="Problems file")
    parser.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("data/graphs"), help="Output directory")
    parser.add_argument("-f", "--format", default="png", choices=("png", "svg"), help="Output image format")

    return parser.parse_args()


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_files(files):
    resolved = []
    for path in files:
        text = str(path)
        if not path.is_file() and any(ch in text for ch in "*?["):
            matches = sorted(pathlib.Path().glob(text))
            if not matches:
                print(f"ERROR: No files match {path}")
                sys.exit(1)
            resolved.extend(matches)
        elif path.is_file():
            resolved.append(path)
        else:
            print(f"ERROR: Cannot read run file {path}")
            sys.exit(1)
    return resolved


def load_data(files, problems_path):
    if not problems_path.is_file():
        print(f"ERROR: Cannot read problems file {problems_path}")
        sys.exit(1)

    problems = pd.DataFrame(load_jsonl(problems_path))
    if problems.empty:
        print(f"ERROR: No rows in {problems_path}")
        sys.exit(1)

    run_rows = []
    for file in resolve_files(files):
        rows = load_jsonl(file)
        if not rows:
            print(f"ERROR: No rows in {file}")
            sys.exit(1)
        run_rows.extend(rows)

    runs = pd.DataFrame(run_rows)
    df = runs.merge(
        problems[["problem_id", "section", "bucket", "verification_mode"]],
        on="problem_id",
        how="left",
    )
    df["model_short"] = df["model"].astype(str).str.split("/").str[-1]
    df["reasoning"] = df["reasoning"].fillna("none").replace("", "none").astype(str)
    df["correct"] = df["correct"].astype(bool)
    if "error_label" in df.columns:
        df = df[df["error_label"].notna()].copy()
    return df


def build_palette(models):
    palette = dict(MODEL_COLORS)
    extras = [m for m in models if m not in palette]
    if extras:
        fallback = sns.color_palette("tab10", n_colors=len(extras)).as_hex()
        for model, color in zip(extras, fallback):
            palette[model] = color
    return palette


def model_order_by_best(df):
    scores = df.groupby(["model_short", "reasoning"])["correct"].mean()
    best = scores.groupby(level=0).max().sort_values(ascending=False)
    return list(best.index)


def set_image_title(fig, title, subtitle=None, pad_in=0.18):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = fig.get_tightbbox(renderer)
    fig_w, fig_h = fig.get_size_inches()
    cx = (bbox.x0 + bbox.x1) / 2.0 / fig_w
    top = bbox.y1 / fig_h

    if subtitle:
        sub_y = top + pad_in / fig_h
        title_y = sub_y + 0.24 / fig_h
        fig.text(cx, sub_y, subtitle, ha="center", va="bottom", fontsize=9.5, color="#555555")
        fig.text(cx, title_y, title, ha="center", va="bottom", fontsize=14, fontweight="bold", color="#111111")
    else:
        title_y = top + pad_in / fig_h
        fig.text(cx, title_y, title, ha="center", va="bottom", fontsize=14, fontweight="bold", color="#111111")


def save_fig(fig, path):
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


def plot_leaderboard(df, output_dir, fmt):
    lb = (
        df.groupby(["model_short", "reasoning"], as_index=False)
        .agg(correct=("correct", "sum"), total=("correct", "size"))
    )
    lb["accuracy"] = lb["correct"] / lb["total"]
    lb["reasoning_rank"] = lb["reasoning"].map(lambda r: REASONING_ORDER.get(r, 99))
    lb = lb.sort_values(
        ["accuracy", "model_short", "reasoning_rank"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    lb["label"] = lb["model_short"] + " (" + lb["reasoning"] + ")"

    models = model_order_by_best(df)
    palette = build_palette(models)

    fig_h = max(4.5, 0.38 * len(lb) + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    sns.barplot(
        data=lb,
        x="accuracy",
        y="label",
        hue="model_short",
        palette=palette,
        dodge=False,
        legend=False,
        width=0.62,
        ax=ax,
    )

    for tick, model in zip(ax.get_yticklabels(), lb["model_short"]):
        tick.set_color(palette[model])
        tick.set_fontsize(10)

    for idx, row in lb.iterrows():
        ax.text(
            row["accuracy"] + 0.014,
            idx,
            f"{int(row['correct'])}/{int(row['total'])}  {row['accuracy']:.1%}",
            va="center",
            ha="left",
            fontsize=9.5,
            color="#222222",
        )

    ax.set_xlim(0, 1.18)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", colors="#666666", labelsize=9.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.9)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True, bottom=True)

    handles = [Patch(facecolor=palette[m], label=m) for m in models]
    ax.legend(
        handles=handles,
        title="Models",
        title_fontsize=10,
        fontsize=9.5,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.09),
        ncol=min(3, len(models)),
        frameon=False,
        alignment="left",
    )

    set_image_title(fig, "Correct answers by model and reasoning")
    save_fig(fig, output_dir / f"leaderboard.{fmt}")


def plot_section_heatmap(df, output_dir, fmt):
    models = model_order_by_best(df)
    piv = df.pivot_table(
        index=["model_short", "reasoning"],
        columns="section",
        values="correct",
        aggfunc="mean",
    )

    ordered_index = []
    group_spans = []
    row_cursor = 0
    for model in models:
        sub = [idx for idx in piv.index if idx[0] == model]
        sub.sort(key=lambda pair: (REASONING_ORDER.get(pair[1], 99), pair[1]))
        if sub:
            group_spans.append((model, row_cursor, row_cursor + len(sub)))
            ordered_index.extend(sub)
            row_cursor += len(sub)

    piv = piv.reindex(ordered_index)
    sections = sorted(piv.columns)
    piv = piv[sections]

    col_labels = [SECTION_LABELS.get(int(s), f"S{int(s)}") for s in sections]
    row_labels = [pair[1] for pair in piv.index]

    fig_h = max(5.0, 0.38 * len(piv) + 2.0)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".0%",
        cmap=HEATMAP_CMAP,
        vmin=0.0,
        vmax=1.0,
        linewidths=1.2,
        linecolor="#ffffff",
        annot_kws={"fontsize": 9.5},
        cbar_kws={
            "orientation": "horizontal",
            "pad": 0.08,
            "fraction": 0.035,
            "aspect": 38,
            "ticks": [0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
        },
        ax=ax,
    )

    ax.xaxis.tick_top()
    ax.set_xticklabels(col_labels, rotation=0, fontsize=9.5, color="#222222")
    ax.set_yticklabels(row_labels, rotation=0, fontsize=9.5, color="#222222")
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Subtle group dividers and bold model labels on the left
    for i, (model, start, end) in enumerate(group_spans):
        if i > 0:
            ax.axhline(start, color="#ffffff", linewidth=5.5)
        mid = (start + end) / 2.0
        ax.text(
            -0.12,
            mid,
            model,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )

    cbar = ax.collections[0].colorbar
    cbar.ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    cbar.ax.tick_params(labelsize=9, colors="#333333")
    cbar.outline.set_visible(False)

    set_image_title(fig, "Accuracy by model, reasoning, and section", pad_in=0.22)
    save_fig(fig, output_dir / f"section_heatmap.{fmt}")


def plot_error_labels(df, output_dir, fmt):
    if "error_label" not in df.columns:
        print("Skipping error labels chart: no 'error_label' column found.")
        return

    err = df[df["error_label"].notna() & (df["error_label"] != "None")]
    if err.empty:
        print("Skipping error labels chart: no labeled errors found.")
        return

    models = [m for m in model_order_by_best(df) if m in set(err["model_short"])]
    palette = build_palette(models)

    ct = pd.crosstab(err["error_label"], err["model_short"]).reindex(columns=models, fill_value=0)
    totals = ct.sum(axis=1)
    ct = ct.loc[
        totals.reset_index()
        .sort_values([0, "error_label"], ascending=[True, False])["error_label"]
    ]
    totals = ct.sum(axis=1)
    total_errors = int(totals.sum())

    fig_h = max(6.0, 0.28 * len(ct) + 2.3)
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    ct.plot(
        kind="barh",
        stacked=True,
        color=[palette[m] for m in models],
        width=0.68,
        edgecolor="none",
        legend=False,
        ax=ax,
    )

    for idx in range(len(ct)):
        if idx % 2 == 1:
            ax.axhspan(idx - 0.5, idx + 0.5, color="#fafafa", zorder=0)

    max_count = int(totals.max())
    pad = max(3.0, max_count * 0.015)
    for idx, count in enumerate(totals):
        pct = count / total_errors
        ax.text(
            count + pad,
            idx,
            f"{int(count)}  {pct:.1%}",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#222222",
        )

    ax.set_xlim(0, max_count * 1.18)
    ax.tick_params(axis="y", labelsize=9, colors="#222222", length=0)
    ax.tick_params(axis="x", labelsize=9, colors="#666666", labeltop=True, labelbottom=True, length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.9)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True, bottom=True)

    handles = [Patch(facecolor=palette[m], label=m) for m in models]
    ax.legend(
        handles=handles,
        title="Models",
        title_fontsize=9.5,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.018),
        ncol=min(3, len(models)),
        frameon=False,
        alignment="left",
    )

    set_image_title(
        fig,
        f"Error labels across all runs ({total_errors:,} errors, {len(ct)} labels)",
        subtitle='Stacked by model; excludes "None"',
        pad_in=0.22,
    )
    save_fig(fig, output_dir / f"error_labels.{fmt}")


def plot_reasoning_curve(df, output_dir, fmt):
    agg = (
        df.groupby(["model_short", "reasoning"], as_index=False)
        .agg(correct=("correct", "sum"), total=("correct", "size"))
    )
    agg["accuracy"] = agg["correct"] / agg["total"]

    reasoning_df = agg[agg["reasoning"].isin(REASONING_LEVELS)].copy()
    if reasoning_df.empty:
        print("Skipping reasoning curve: no reasoning levels found.")
        return

    present_levels = [lvl for lvl in REASONING_LEVELS if lvl in set(reasoning_df["reasoning"])]
    level_pos = {lvl: idx for idx, lvl in enumerate(present_levels)}
    reasoning_df["x"] = reasoning_df["reasoning"].map(level_pos)

    models = [m for m in model_order_by_best(df) if m in set(reasoning_df["model_short"])]
    non_reasoning = agg[agg["reasoning"] == "none"].sort_values("accuracy", ascending=False)
    all_models = models + [m for m in non_reasoning["model_short"] if m not in models]
    palette = build_palette(all_models)

    y_min = max(0.0, (int((reasoning_df["accuracy"].min() - 0.05) * 20) / 20))
    y_max = 1.045

    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    for model in models:
        sub = reasoning_df[reasoning_df["model_short"] == model].sort_values("x")
        ax.plot(
            sub["x"],
            sub["accuracy"],
            marker="o",
            markersize=7.5,
            markeredgecolor="#ffffff",
            markeredgewidth=1.2,
            linewidth=2.4,
            color=palette[model],
            label=model,
            zorder=3,
        )

    min_gap = (y_max - y_min) * 0.044
    label_bbox = {"facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.85, "pad": 1.0}
    for lvl in present_levels:
        x_val = level_pos[lvl]
        col_pts = reasoning_df[reasoning_df["reasoning"] == lvl].sort_values("accuracy").reset_index(drop=True)
        is_last = x_val == len(present_levels) - 1

        placed = []
        for _, row in col_pts.iterrows():
            acc = row["accuracy"]
            if is_last:
                placed.append(acc)
            elif acc >= 0.95:
                placed.append(acc + 0.015)
            else:
                placed.append(acc - 0.014)

        for i in range(1, len(placed)):
            if placed[i] - placed[i - 1] < min_gap:
                placed[i] = placed[i - 1] + min_gap
        if placed and placed[-1] > y_max - 0.010:
            shift = placed[-1] - (y_max - 0.010)
            placed = [p - shift for p in placed]
            for i in range(len(placed) - 2, -1, -1):
                if placed[i + 1] - placed[i] < min_gap:
                    placed[i] = placed[i + 1] - min_gap

        x_pos = x_val + 0.09 if is_last else x_val
        ha = "left" if is_last else "center"
        for i, row in col_pts.iterrows():
            ax.text(
                x_pos,
                placed[i],
                f"{row['accuracy']:.1%}",
                color=palette[row["model_short"]],
                fontsize=9,
                fontweight="bold",
                va="center",
                ha=ha,
                bbox=label_bbox,
                zorder=5,
            )

    omitted_notes = []
    legend_handles = [
        Line2D([0], [0], color=palette[m], marker="o", linewidth=2.4, markersize=6.5, label=m)
        for m in models
    ]
    x_right = len(present_levels) - 0.48
    for _, row in non_reasoning.iterrows():
        m = row["model_short"]
        acc = row["accuracy"]
        if acc >= y_min:
            ax.axhline(acc, color=palette[m], linestyle="--", linewidth=1.6, alpha=0.85, zorder=2)
            ax.text(
                x_right - 0.04,
                acc - 0.013,
                f"{m} (none): {acc:.1%}",
                color=palette[m],
                fontsize=9,
                fontweight="bold",
                ha="right",
                va="top",
                bbox=label_bbox,
                zorder=5,
            )
            legend_handles.append(
                Line2D([0], [0], color=palette[m], linestyle="--", linewidth=1.6, label=f"{m} (none)")
            )
        else:
            omitted_notes.append(f"{m} (none): {acc:.1%}")

    ax.set_xlim(-0.25, x_right)
    ax.set_xticks(range(len(present_levels)))
    ax.set_xticklabels(present_levels, fontsize=10.5, color="#222222")
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([t for t in [0.6, 0.7, 0.8, 0.9, 1.0] if t >= y_min])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="y", colors="#666666", labelsize=9.5)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_xlabel("Reasoning effort", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylabel("Accuracy", fontsize=10.5, color="#333333", labelpad=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.9)
    ax.grid(axis="x", color="#f2f2f2", linewidth=0.8)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True, bottom=True)

    ax.legend(
        handles=legend_handles,
        title="Models",
        title_fontsize=10,
        fontsize=9.5,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.15),
        ncol=min(3, len(legend_handles)),
        frameon=False,
        alignment="left",
    )

    if omitted_notes:
        ax.text(
            0.0,
            -0.34,
            "Off-scale baseline (no reasoning): " + ", ".join(omitted_notes),
            transform=ax.transAxes,
            fontsize=8.8,
            color="#666666",
            ha="left",
            va="top",
        )

    set_image_title(fig, "Accuracy by reasoning effort")
    save_fig(fig, output_dir / f"reasoning_curve.{fmt}")


def main():
    args = parse_args()

    sns.set_theme(
        style="whitegrid",
        rc={"font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"]},
    )
    df = load_data(args.files, args.problems)
    args.output.mkdir(parents=True, exist_ok=True)

    plot_leaderboard(df, args.output, args.format)
    plot_section_heatmap(df, args.output, args.format)
    plot_reasoning_curve(df, args.output, args.format)
    plot_error_labels(df, args.output, args.format)


if __name__ == "__main__":
    main()
