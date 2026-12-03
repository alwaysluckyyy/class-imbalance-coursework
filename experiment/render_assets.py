"""Render document figures and LaTeX table inputs from the recorded study."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve

from study import HERE, LEVELS, METHODS, MODELS, SEEDS, TRAIN_SIZE


LABEL = {
    "base": "Без коррекции", "weight": "Веса", "rus": "RUS", "ros": "ROS", "smote": "SMOTE",
}
MODEL = {"LR": "Логистическая регрессия", "RF": "Случайный лес"}
COLOR = dict(zip(METHODS, ("#202020", "#00669a", "#b14000", "#794891", "#00825e")))
MARKER = dict(zip(METHODS, ("o", "s", "P", "D", "^")))
LINE = dict(zip(METHODS, ("-", "--", "-.", ":", "-")))
for font in ("PTF55F.ttf", "PTF75F.ttf", "PTF56F.ttf", "PTF76F.ttf"):
    font_manager.fontManager.addfont(HERE.parent / "assets" / "pt-serif" / font)
plt.rcParams.update({"font.family": "PT Serif", "mathtext.fontset": "cm",
                     "font.size": 9, "pdf.fonttype": 42})


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}".replace(".", ",")


def level(n):
    return f"{100 * n / TRAIN_SIZE:g}".replace(".", ",")


def row(*cells):
    return " & ".join(str(cell) for cell in cells) + r" \\"


def tabular(path, layout, heading, rows):
    lines = [r"\small", rf"\begin{{tabular}}{{{layout}}}", r"\toprule",
             row(*heading), r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tables(assets, metadata, summary, runs):
    varieties = metadata["raw_counts"]
    tabular(
        assets / "source_counts.tex", "lrrrr",
        ("Сорт", "Исходные", "Уникальные", "Пул обучения", "Тест"),
        [row(v, *(metadata[key][v] for key in ("raw_counts", "unique_counts",
                                              "pool_counts", "test_counts"))) for v in varieties]
        + [r"\midrule", row("Всего", 13611, 13543, 9480, 4063)],
    )
    selected = [(model, method, summary["BARBUNYA", 20, model, method])
                for model in MODELS for method in METHODS]
    tabular(
        assets / "extreme.tex", "llrrrrr",
        ("Модель", "Метод", "$P$", "$R$", "$F_1$", "AP", "$s(F_1)$"),
        [row(m, LABEL[k], *(fmt(d[f"{metric}_mean"]) for metric in ("precision", "recall", "f1", "ap")),
             fmt(d["f1_sd"])) for m, k, d in selected],
    )
    tabular(
        assets / "cost.tex", "llrrrrr",
        ("Модель", "Метод", "$FP$", "$FN$", "$L_1$", "$L_3$", "$L_{10}$"),
        [row(m, LABEL[k], fmt(d["fp_mean"], 1), fmt(d["fn_mean"], 1),
             *(fmt(d["fp_mean"] + cost * d["fn_mean"], 1) for cost in (1, 3, 10)))
         for m, k, d in selected],
    )
    tabular(
        assets / "bombay.tex", "lrrrrrr",
        ("Модель", r"\multicolumn{2}{c}{0,5 \%}", r"\multicolumn{2}{c}{2,5 \%}",
         r"\multicolumn{2}{c}{8 \%}"),
        [row("Метод", "$F_1$", "AP", "$F_1$", "AP", "$F_1$", "AP"), r"\midrule"]
        + [row(f"{m}, {LABEL[k]}", *(fmt(summary["BOMBAY", n, m, k][f"{metric}_mean"], 4)
                                    for n in LEVELS["BOMBAY"] for metric in ("f1", "ap")))
           for m in MODELS for k in METHODS],
    )
    tabular(
        assets / "individual.tex", "lllrrrr",
        (r"\texttt{seed}", "Модель", "Метод", "$TN$", "$FP$", "$FN$", "$TP$"),
        [row(SEEDS[0], m, LABEL[k], *(run[name] for name in ("tn", "fp", "fn", "tp")))
         for m, k, _ in selected if k in {"base", "rus", "smote"}
         for run in runs if run["target"] == "BARBUNYA" and int(run["n_positive"]) == 20
         and int(run["seed"]) == SEEDS[0] and run["model"] == m and run["method"] == k],
    )
    for m in MODELS:
        for part, levels in enumerate((LEVELS["BARBUNYA"][:3], LEVELS["BARBUNYA"][3:]), 1):
            data = [(n, k, summary["BARBUNYA", n, m, k]) for n in levels for k in METHODS]
            tabular(
                assets / f"details_{m.lower()}{part}.tex", "rlrrrrrr",
                ("$p$, %".replace("%", r"\%"), "Метод", "$A$", "$P$", "$R$", "$F_1$", "AP", r"$\Delta F_1$"),
                [row(level(n), LABEL[k], *(fmt(d[f"{metric}_mean"]) for metric in
                                           ("accuracy", "precision", "recall", "f1", "ap")),
                     fmt(d["delta_f1"], 4).replace("-", "$-$")) for n, k, d in data],
            )


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def architecture(assets):
    fig, ax = plt.subplots(figsize=(7.1, 3.22))
    ax.set(xlim=(0, 14), ylim=(0, 6.4))
    ax.axis("off")

    def box(x, y, w, h, title, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.07,rounding_size=.12",
                                   facecolor=fill, edgecolor="#333333", linewidth=.85))
        ax.text(x + w/2, y + h/2, title, va="center", ha="center", fontsize=9)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={
            "arrowstyle": "-|>", "color": "#333333", "lw": 1.0, "shrinkA": 0, "shrinkB": 0,
        })

    box(.18, 4.9, 3.60, .95, "Архив UCI\nи проверка ARFF", "#f3f3f3")
    box(5.18, 4.9, 3.64, .95, "Удаление дублей\nи разделение", "#f3f3f3")
    box(10.22, 4.9, 3.60, .95, "Общий тест\n4063 строки", "#edf5fa")
    box(4.42, 3.1, 5.16, 1.02, "Пул и отбор 4000 строк\nпо доле и значению seed", "#edf5fa")
    box(4.42, 1.47, 5.16, .92, "Стандартизация, коррекция\nи подгонка модели", "#edf5fa")
    box(10.22, 1.47, 3.60, .92, "Прогнозы и расчёт\nметрик на тесте", "#edf5fa")
    box(10.22, .12, 3.60, .76, "CSV, JSON и графики", "#f3f3f3")
    arrow(3.85, 5.38, 5.10, 5.38)
    arrow(8.90, 5.38, 10.14, 5.38)
    arrow(7, 4.83, 7, 4.19)
    arrow(7, 3.02, 7, 2.47)
    arrow(9.65, 1.93, 10.14, 1.93)
    arrow(12.02, 4.82, 12.02, 2.47)
    arrow(12.02, 1.39, 12.02, .96)
    save(fig, assets / "architecture.pdf")


def trends(assets, summary):
    proportions = np.arange(len(LEVELS["BARBUNYA"]))
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), sharex=True)
    for j, m in enumerate(MODELS):
        axes[0, j].set_title(MODEL[m])
        for i, metric in enumerate(("f1", "ap")):
            ax = axes[i, j]
            for k in METHODS:
                values = [summary["BARBUNYA", n, m, k] for n in LEVELS["BARBUNYA"]]
                ax.errorbar(proportions, [v[f"{metric}_mean"] for v in values],
                            [v[f"{metric}_sd"] for v in values], color=COLOR[k], ls=LINE[k],
                            marker=MARKER[k], ms=3.5, lw=1.1, capsize=1.8, label=LABEL[k])
            ax.set(ylabel="$F_1$" if i == 0 else "AP", ylim=(.33, 1.01) if i == 0 else (.39, 1.01))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 1)))
            ax.grid(axis="y", alpha=.3)
            ax.set_xticks(proportions, tuple(level(n) for n in LEVELS["BARBUNYA"]))
            if i == 1:
                ax.set_xlabel("Доля целевого сорта в обучении, %")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(left=.09, right=.99, bottom=.16, wspace=.36, hspace=.29)
    save(fig, assets / "trends.pdf")


def pr_plot(assets, scores):
    target = "BARBUNYA"
    labels = scores[f"true_{target}"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        for k in METHODS:
            precision, recall, _ = precision_recall_curve(labels, scores[f"{target}_{model}_{k}"])
            ax.step(recall, precision, where="post", color=COLOR[k], ls=LINE[k], lw=1.15,
                    label=LABEL[k])
        ax.axhline(labels.mean(), color="#6a6a6a", lw=.7, ls=":")
        ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel="Полнота", title=MODEL[model])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 1)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt(x, 1)))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Точность")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(bottom=.30, left=.09, right=.99, wspace=.15)
    save(fig, assets / "pr.pdf")


def tradeoff(assets, summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.12), sharey=True)
    for ax, model in zip(axes, MODELS):
        for k in METHODS:
            d = summary["BARBUNYA", 20, model, k]
            ax.scatter(d["fp_mean"], d["fn_mean"], marker=MARKER[k], color=COLOR[k],
                       s=48, label=LABEL[k], zorder=3)
        ax.set(xlim=(-12, 410), ylim=(0, 312), xlabel="Ложные срабатывания, FP",
               title=MODEL[model])
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Пропуски, FN")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.subplots_adjust(bottom=.28, left=.09, right=.99, wspace=.15)
    save(fig, assets / "tradeoff.pdf")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--assets", type=Path, default=HERE.parent / "assets")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.results / "metadata.json").read_text(encoding="utf-8"))
    summary = {}
    for record in read_csv(args.results / "summary.csv"):
        summary[record["target"], int(record["n_positive"]), record["model"], record["method"]] = {
            key: float(value) for key, value in record.items() if key.endswith(("_mean", "_sd"))
            or key.startswith(("delta_", "wins_"))
        }
    tables(args.assets, metadata, summary, read_csv(args.results / "runs.csv"))
    architecture(args.assets)
    trends(args.assets, summary)
    tradeoff(args.assets, summary)
    with np.load(args.results / "plot_scores.npz") as scores:
        pr_plot(args.assets, scores)


if __name__ == "__main__":
    main()
