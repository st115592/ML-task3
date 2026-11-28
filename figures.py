"""Рисунки отчёта и данные для диагностических кривых."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve, roc_curve

from analysis import (
    COMPONENTS,
    FEATURE_CODES,
    AnomalyResult,
    ClusterStudy,
    FactorResult,
    IntArray,
    PCAStudy,
)

BLUE = "#215779"
ORANGE = "#a8492c"
TEAL = "#267d70"
PURPLE = "#795398"
PALETTE = (BLUE, ORANGE, TEAL, PURPLE, "#9b760e", "#5f656b")
FAMILIES = ("Лес изоляции", "Расстояние PCA", "Остаток PCA")

plt.switch_backend("Agg")
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#252525",
        "axes.titlecolor": "#252525",
        "legend.frameon": False,
        "savefig.dpi": 240,
    }
)


def save(fig: Figure, folder: Path, name: str) -> Path:
    path = folder / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def pca_figures(
    folder: Path, standard: PCAStudy, centered: PCAStudy, y: IntArray
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.1), layout="constrained")
    numbers = np.arange(1, len(FEATURE_CODES) + 1)
    for label, color, study in (
        ("Стандартизация", BLUE, standard),
        ("Только центрирование", ORANGE, centered),
    ):
        shares = 100 * study.full.explained_variance_ratio_
        axes[0].plot(numbers, shares, "o--", color=color, alpha=0.8)
        axes[0].plot(numbers, shares.cumsum(), "s-", color=color, label=label)
        axes[1].plot(
            COMPONENTS,
            [study.errors_test[k].mean() for k in COMPONENTS],
            "o-",
            color=color,
            label=label,
        )
    axes[0].set(
        xlabel="Номер компоненты",
        ylabel="Доля дисперсии, %",
        xticks=numbers,
        ylim=(-4, 105),
        title="Спектр и накопленная доля",
    )
    axes[0].legend(loc="center right", fontsize=8)
    axes[1].set(
        xlabel="Число компонент",
        ylabel="Средний квадрат ошибки, безр.",
        title="Отложенные кандидаты",
        xticks=COMPONENTS,
    )
    axes[1].grid(axis="y", alpha=0.22)
    save(fig, folder, "pca")

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.3), layout="constrained")
    shares = 100 * standard.full.explained_variance_ratio_
    axes[0].bar(numbers, shares, color=BLUE, label="По компонентам")
    axes[0].plot(numbers, shares.cumsum(), "o-", color=ORANGE, label="Накопленная")
    axes[0].set(
        xlabel="Номер компоненты",
        ylabel="Доля дисперсии, %",
        xticks=numbers,
        ylim=(0, 105),
        title="Обучение",
    )
    axes[0].legend(loc="center right", fontsize=9)
    for flag, color, label, size, opacity in (
        (0, "#536b7d", "Помехи и шум", 6, 0.21),
        (1, ORANGE, "Пульсары", 10, 0.61),
    ):
        coords = standard.test[y == flag]
        axes[1].scatter(
            coords[:, 0],
            coords[:, 1],
            s=size,
            color=color,
            alpha=opacity,
            edgecolor="none",
            label=label,
        )
    axes[1].set(xlabel="PC1, безр.", ylabel="PC2, безр.", title="Отложенные кандидаты")
    axes[1].legend(loc="best", fontsize=9, markerscale=1.5)
    save(fig, folder, "physical_projection")


def loadings_figure(folder: Path, study: PCAStudy, factors: list[FactorResult]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.1), layout="constrained")
    panels = [(study.full.components_[:4].T, "PCA", "PC")]
    panels.extend(
        (factor.loadings, f"Факторный анализ, {factor.count}", "Ф")
        for factor in factors
    )
    limit = max(float(np.abs(matrix).max()) for matrix, _, _ in panels)
    for axis, (matrix, title, prefix) in zip(axes.flat, panels):
        image = axis.imshow(
            matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"
        )
        axis.set(
            title=title,
            xlabel="Компонента" if prefix == "PC" else "Фактор",
            xticks=range(matrix.shape[1]),
            xticklabels=[f"{prefix}{i + 1}" for i in range(matrix.shape[1])],
            yticks=range(len(FEATURE_CODES)),
            yticklabels=FEATURE_CODES,
        )
        for (row, column), value in np.ndenumerate(matrix):
            color = "white" if abs(value) > 0.63 * limit else "#151515"
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
    for axis in axes[:, 0]:
        axis.set_ylabel("Признак")
    fig.colorbar(image, ax=axes, label="Коэффициент, безр.", shrink=0.86)
    save(fig, folder, "loadings")


def cluster_figures(folder: Path, study: ClusterStudy, tree: dict) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(8.1, 3.0), sharex=True, sharey=True, layout="constrained"
    )
    for axis, fitted in zip(axes, study.selected.values()):
        coordinates = study.coordinates
        for index, label in enumerate(fitted.sizes):
            members = coordinates[fitted.labels == label]
            axis.scatter(
                members[:, 0],
                members[:, 1],
                s=10,
                alpha=0.65,
                color=PALETTE[index % len(PALETTE)],
                edgecolor="none",
            )
        noise = coordinates[fitted.labels == -1]
        if len(noise):
            axis.scatter(
                noise[:, 0],
                noise[:, 1],
                s=17,
                color="#252525",
                marker="x",
                linewidth=0.75,
                label="Шум",
            )
            axis.legend(loc="best", fontsize=9)
        axis.set(
            title=f"{fitted.method} ({len(fitted.sizes)} гр.)",
            xlabel="PC1, безр.",
        )
    axes[0].set_ylabel("PC2, безр.")
    save(fig, folder, "clusters")

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 3.3), layout="constrained")
    for method, color in (("KMeans", BLUE), ("Уорд", ORANGE)):
        runs = [r for r in study.candidates if r.method == method]
        axis = axes[0]
        axis.plot(
            [r.parameter for r in runs],
            [r.silhouette for r in runs],
            "o-",
            label=method,
            color=color,
        )
        axis = axes[1]
        axis.errorbar(
            [r.parameter for r in runs],
            [r.stability for r in runs],
            yerr=[r.stability_sd for r in runs],
            fmt="o-",
            capsize=2,
            label=method,
            color=color,
        )
    for axis, label in zip(axes[:2], ("Силуэт, безр.", "ARI, безр.")):
        axis.set(xlabel="Число групп", ylabel=label, xticks=range(2, 7))
        axis.legend(loc="best", fontsize=8)
        axis.grid(axis="y", alpha=0.22)
    axis = axes[2]
    axis.plot(np.arange(1, len(study.curve) + 1), study.curve, color=BLUE)
    chosen = study.selected["DBSCAN"]
    values = [
        r.parameter
        for r in study.candidates
        if r.method == "DBSCAN" and r.min_samples == chosen.min_samples
    ]
    axis.axhspan(min(values), max(values), color=TEAL, alpha=0.16, label="Сетка")
    axis.axhline(study.knee, color=ORANGE, linestyle=":", label="Излом")
    axis.axhline(
        study.selected["DBSCAN"].parameter,
        color="#252525",
        linestyle="--",
        label="Выбранный ε",
    )
    axis.set(
        xlabel="Ранг кандидата", ylabel=f"До {chosen.min_samples - 1}-го соседа, безр."
    )
    axis.legend(loc="upper left", fontsize=8)
    save(fig, folder, "cluster_parameters")

    fig, axis = plt.subplots(figsize=(8.1, 2.8), layout="constrained")
    for horizontal, vertical in zip(tree["icoord"], tree["dcoord"]):
        axis.plot(horizontal, vertical, color=BLUE, lw=0.9)
    ticks = np.linspace(0, len(tree["leaves"]) - 1, 6, dtype=int)
    axis.set(
        xlabel="Порядок листа",
        ylabel="Расстояние Уорда, безр.",
        xticks=5 + ticks * 10,
        xticklabels=ticks + 1,
    )
    save(fig, folder, "ward")


def enrichment_figure(
    folder: Path, results: list[AnomalyResult], baseline: float
) -> None:
    fig, axes = plt.subplots(
        1, 3, sharex=True, sharey=True, figsize=(8.1, 3.15), layout="constrained"
    )
    for axis, family in zip(axes, FAMILIES):
        for result in results:
            if result.scores.family != family or result.scores.dimension == 1:
                continue
            dimension = result.scores.dimension
            color = dict(zip((8, 2, 4, 6), PALETTE))[dimension]
            axis.plot(
                [100 * row.fraction for row in result.test_top],
                [100 * row.precision for row in result.test_top],
                "o-",
                color=color,
                label="8 (исх.)" if dimension == 8 else str(dimension),
            )
        axis.axhline(100 * baseline, color="#555555", linestyle=":", label="Фон")
        axis.set(
            xlabel="Верхняя доля списка, %",
            title=family,
            xticks=(1, 5, 10),
            ylim=(-3, 105),
        )
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Пульсары среди отобранных, %")
    save(fig, folder, "enrichment")


def rate_axis(axis: Axes, xlab: str, ylab: str) -> None:
    axis.set(xlabel=xlab, ylabel=ylab, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axis.grid(alpha=0.18)


def ranking_figures(folder: Path, results: list[AnomalyResult], y: IntArray) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(8.1, 7.4), layout="constrained")
    for (roc, pr), family in zip(axes, FAMILIES):
        roc.plot([0, 1], [0, 1], ":", color="#555555")
        pr.axhline(y.mean(), linestyle=":", color="#555555")
        for index, result in enumerate(r for r in results if r.scores.family == family):
            fpr, tpr, _ = roc_curve(y, result.scores.test)
            precision, recall, _ = precision_recall_curve(y, result.scores.test)
            count = str(result.scores.dimension)
            roc.plot(fpr, tpr, color=PALETTE[index], label=count)
            pr.plot(recall, precision, color=PALETTE[index], label=count)
        roc.set_title(f"{family}: ROC")
        pr.set_title(f"{family}: полнота и точность")
        rate_axis(roc, "Доля ложных тревог, безр.", "Полнота, безр.")
        rate_axis(pr, "Полнота, безр.", "Точность, безр.")
        roc.legend(loc="lower right", fontsize=8, title="Размерность", title_fontsize=8)
    save(fig, folder, "ranking")

    forest = [r for r in results if r.scores.family == FAMILIES[0]]
    fig, axes = plt.subplots(1, 4, figsize=(8.1, 2.35), layout="constrained")
    for axis, result in zip(axes, forest):
        counts = result.test_top[-1].confusion
        scaled = counts / counts.sum(axis=1, keepdims=True)
        axis.imshow(scaled, cmap="Blues", vmin=0, vmax=1)
        for (row, col), value in np.ndenumerate(counts):
            color = "white" if scaled[row, col] > 0.58 else "#151515"
            axis.text(
                col, row, str(value), va="center", ha="center", fontsize=12, color=color
            )
        dimension = result.scores.dimension
        axis.set(
            title="8 исходных" if dimension == 8 else f"PC1–PC{dimension}",
            xticks=(0, 1),
            xticklabels=("0", "1"),
            xlabel="Решение",
            yticks=(0, 1),
            yticklabels=("0", "1"),
        )
    axes[0].set_ylabel("Метка")
    save(fig, folder, "confusion")
