"""Полная сборка исследования HTRU2 и PDF."""

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
REPORT = ROOT / "report.pdf"


def configure_cache() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(BUILD / "matplotlib"))


configure_cache()

import numpy as np  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from analysis import (  # noqa: E402
    CLUSTER_DIM,
    CLUSTER_LIMIT,
    COMPONENTS,
    FA_TEST,
    FA_TRAIN,
    FEATURE_CODES,
    FEATURES,
    SEED,
    WARD_TREE_SIZE,
    AnomalyResult,
    Audit,
    ClusterStudy,
    FactorResult,
    FloatArray,
    IntArray,
    PCAStudy,
    anomaly_study,
    audit_features,
    clustering_study,
    evaluate_anomalies,
    factor_study,
    load_data,
    pca_study,
    split_indices,
    ward_tree,
)
from figures import (  # noqa: E402
    cluster_figures,
    enrichment_figure,
    loadings_figure,
    pca_figures,
    ranking_figures,
)


@dataclass
class Study:
    audit: Audit
    train_ids: IntArray
    test_ids: IntArray
    y_train: IntArray
    y_test: IntArray
    standard: PCAStudy
    centered: PCAStudy
    matched: PCAStudy
    factors: list[FactorResult]
    clusters: ClusterStudy
    alternate_clusters: ClusterStudy
    tree: dict
    anomalies: list[AnomalyResult]

    @property
    def cluster_truth(self) -> IntArray:
        return self.y_train[: len(self.clusters.coordinates)]


def calculate(x: FloatArray, y: IntArray) -> Study:
    if x.ndim != 2 or x.shape != (len(y), len(FEATURES)) or y.ndim != 1:
        raise ValueError("Размерности массива HTRU2 не согласованы.")
    i, j = split_indices(len(x))
    audit = audit_features(x)
    if (audit.missing | audit.infinite | audit.constant).any():
        raise ValueError(
            "Для исходного HTRU2 ожидались конечные непостоянные признаки."
        )
    if audit.duplicate_count:
        raise ValueError("Дубликаты следует разобрать до разделения выборки.")
    train, test = x[i], x[j]
    standard = pca_study(train, test, scale=True)
    centered = pca_study(train, test, scale=False)
    small_train, small_test = train[:FA_TRAIN], test[:FA_TEST]
    matched = pca_study(small_train, small_test, scale=True)
    factors = factor_study(small_train, small_test, matched.scaler)
    clusters = clustering_study(standard.train[:CLUSTER_LIMIT, :CLUSTER_DIM])
    alternate = clustering_study(centered.train[:CLUSTER_LIMIT, :CLUSTER_DIM])
    rng = np.random.default_rng(SEED)
    subset = rng.choice(len(clusters.coordinates), WARD_TREE_SIZE, replace=False)
    tree = ward_tree(clusters.coordinates[subset])
    scores = anomaly_study(standard, train, test)

    # До этой строки метки не использовались ни в одной модели или настройке.
    y_train, y_test = y[i], y[j]
    anomalies = evaluate_anomalies(scores, y_train, y_test)
    return Study(
        audit,
        i,
        j,
        y_train,
        y_test,
        standard,
        centered,
        matched,
        factors,
        clusters,
        alternate,
        tree,
        anomalies,
    )


def write_table(folder: Path, name: str, headers: tuple[str, ...], rows: list) -> None:
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def export_tables(folder: Path, s: Study) -> None:
    audit = s.audit
    write_table(
        folder,
        "audit",
        (
            "код",
            "признак",
            "пропуски",
            "бесконечности",
            "константа",
            "минимум",
            "медиана",
            "максимум",
            "стандартное отклонение",
            "вне границ Тьюки",
        ),
        list(
            zip(
                FEATURE_CODES,
                FEATURES,
                audit.missing,
                audit.infinite,
                audit.constant,
                audit.minimum,
                audit.median,
                audit.maximum,
                audit.deviation,
                audit.outliers,
            )
        ),
    )
    write_table(
        folder,
        "split",
        ("строка CSV с единицы", "выборка"),
        [(i + 1, "обучение") for i in s.train_ids]
        + [(i + 1, "отложенная") for i in s.test_ids],
    )
    variants = (
        ("стандартизация", s.standard),
        ("центрирование", s.centered),
        ("подвыборка FA", s.matched),
    )
    write_table(
        folder,
        "pca_spectrum",
        ("подготовка", "компонента", "доля", "накопленная доля"),
        [
            (name, index, share, cumulative)
            for name, study in variants
            for index, (share, cumulative) in enumerate(
                zip(
                    study.full.explained_variance_ratio_,
                    study.full.explained_variance_ratio_.cumsum(),
                ),
                1,
            )
        ],
    )
    write_table(
        folder,
        "pca_reconstruction",
        ("подготовка", "компонент", "MSE обучение", "MSE тест"),
        [
            (name, k, study.errors_train[k].mean(), study.errors_test[k].mean())
            for name, study in variants
            for k in COMPONENTS
        ],
    )
    write_table(
        folder,
        "pca_loadings",
        ("подготовка", "компонента", *FEATURE_CODES),
        [
            (name, c, *loading)
            for name, study in variants
            for c, loading in enumerate(study.full.components_, 1)
        ],
    )
    write_table(
        folder,
        "fa",
        (
            "факторов",
            "лог-правдоподобие обучение",
            "лог-правдоподобие тест",
            "итераций",
            *FEATURE_CODES,
        ),
        [
            (f.count, f.train_score, f.test_score, f.iterations, *f.noise)
            for f in s.factors
        ],
    )
    write_table(
        folder,
        "fa_loadings",
        ("факторов", "номер фактора", *FEATURE_CODES),
        [
            (f.count, i, *values)
            for f in s.factors
            for i, values in enumerate(f.loadings.T, 1)
        ],
    )
    write_table(
        folder,
        "clustering_grid",
        (
            "подготовка",
            "метод",
            "число групп или радиус",
            "выбран",
            "групп",
            "размеры",
            "доля шума",
            "силуэт",
            "индекс Дэвиса–Болдина",
            "среднее ARI",
            "стандартное отклонение ARI",
        ),
        [
            (
                name,
                p.method,
                p.parameter,
                p is study.selected[p.method],
                len(p.sizes),
                " ".join(str(n) for n in p.sizes.values()),
                p.noise,
                p.silhouette,
                p.db_index,
                p.stability,
                p.stability_sd,
            )
            for name, study in (
                ("стандартизация", s.clusters),
                ("центрирование", s.alternate_clusters),
            )
            for p in study.candidates
        ],
    )
    write_table(
        folder,
        "clustering_scale",
        ("метод", "ARI между нормировками"),
        [
            (
                name,
                adjusted_rand_score(
                    p.labels, s.alternate_clusters.selected[name].labels
                ),
            )
            for name, p in s.clusters.selected.items()
        ],
    )
    write_table(
        folder,
        "clustering_composition",
        ("метод", "метка группы", "всего", "пульсаров", "доля пульсаров"),
        [
            (
                name,
                label,
                int(mask.sum()),
                int(s.cluster_truth[mask].sum()),
                float(s.cluster_truth[mask].mean()),
            )
            for name, p in s.clusters.selected.items()
            for label in np.unique(p.labels)
            for mask in (p.labels == label,)
        ],
    )
    write_table(
        folder,
        "anomaly_ranking",
        ("оценка", "размерность", "AP обучение", "AP тест", "ROC AUC тест", "Жаккар"),
        [
            (
                r.scores.family,
                r.scores.dimension,
                r.train_ap,
                r.test_ap,
                r.test_auc,
                r.scores.stability,
            )
            for r in s.anomalies
        ],
    )
    write_table(
        folder,
        "anomaly_enrichment",
        (
            "оценка",
            "размерность",
            "выборка",
            "верхняя доля",
            "отобрано",
            "пульсаров",
            "точность",
            "полнота",
            "порог обучения",
            "TN",
            "FP",
            "FN",
            "TP",
        ),
        [
            (
                r.scores.family,
                r.scores.dimension,
                name,
                row.fraction,
                row.selected,
                row.pulsars,
                row.precision,
                row.recall,
                row.threshold,
                *row.confusion.ravel(),
            )
            for r in s.anomalies
            for name, budget in (("обучение", r.train_top), ("тест", r.test_top))
            for row in budget
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--author", default="Клименко Георгий", help="Имя для титульного листа"
    )
    args = parser.parse_args()
    output_figures = BUILD / "figures"
    output_tables = BUILD / "tables"
    for folder in (output_figures, output_tables):
        folder.mkdir(parents=True, exist_ok=True)

    print("Чтение HTRU2 и обучение моделей.", flush=True)
    with threadpool_limits(limits=1):
        study = calculate(*load_data(ROOT / "data" / "htru2.zip"))
    print("Построение рисунков и таблиц.", flush=True)
    pca_figures(output_figures, study.standard, study.centered, study.y_test)
    loadings_figure(output_figures, study.matched, study.factors)
    cluster_figures(output_figures, study.clusters, study.tree)
    enrichment_figure(output_figures, study.anomalies, float(study.y_test.mean()))
    ranking_figures(output_figures, study.anomalies, study.y_test)
    export_tables(output_tables, study)

    from report_layout import assemble_report

    assemble_report(REPORT, output_figures, study, args.author)
    print(f"Готово: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
