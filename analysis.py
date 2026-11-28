"""HTRU2: анализ признаков и модели, обучаемые без меток."""

from dataclasses import dataclass
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    confusion_matrix,
    davies_bouldin_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
ROWS = 17_898
PCA_LIMIT = 10_000
FA_TRAIN = 1_500
FA_TEST = 500
CLUSTER_LIMIT = 1_200
CLUSTER_DIM = 4
WARD_TREE_SIZE = 80
STABILITY_REPEATS = 10
STABILITY_FRACTION = 0.8
MIN_RETAINED = 0.10
ANOMALY_FRACTIONS = (0.01, 0.05, 0.10)
FOREST_SEEDS = (SEED, 43, 44, 45, 46)
COMPONENTS = (1, 2, 4, 6, 8)
FA_COUNTS = (2, 3, 5)
GROUP_COUNTS = range(2, 7)
EPS_QUANTILES = (0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99)
ARCHIVE_SHA256 = "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379"
FEATURES = (
    "Профиль: среднее",
    "Профиль: ст. откл.",
    "Профиль: эксцесс",
    "Профиль: асимметрия",
    "С/Ш: среднее",
    "С/Ш: ст. откл.",
    "С/Ш: эксцесс",
    "С/Ш: асимметрия",
)
FEATURE_CODES = ("П1", "П2", "П3", "П4", "С1", "С2", "С3", "С4")
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def load_data(path: Path) -> tuple[FloatArray, IntArray]:
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Контрольная сумма исходного архива HTRU2 не совпала.")
    with ZipFile(path) as archive, archive.open("HTRU_2.csv") as source:
        data = np.loadtxt(
            TextIOWrapper(source, encoding="ascii"), delimiter=",", ndmin=2
        )
    if data.shape != (ROWS, len(FEATURES) + 1):
        raise ValueError(f"Неожиданная размерность HTRU2: {data.shape}")
    if not np.isin(data[:, -1], (0, 1)).all():
        raise ValueError("Метки HTRU2 должны быть бинарными.")
    return data[:, :-1], data[:, -1].astype(np.int64)


@dataclass
class Audit:
    missing: IntArray
    infinite: IntArray
    constant: NDArray[np.bool_]
    duplicate_count: int
    minimum: FloatArray
    median: FloatArray
    maximum: FloatArray
    deviation: FloatArray
    outliers: IntArray


def audit_features(x: FloatArray) -> Audit:
    if x.ndim != 2 or not x.size:
        raise ValueError("Ожидается непустая матрица признаков.")
    invalid = ~np.isfinite(x)
    finite = np.where(invalid, np.nan, x)
    first, third = np.nanquantile(finite, (0.25, 0.75), axis=0)
    # Ограждения диаграммы размаха: NIST EDA, Box Plot (1.3.3.7).
    span = third - first
    outside = (finite < first - 1.5 * span) | (finite > third + 1.5 * span)
    return Audit(
        np.isnan(x).sum(axis=0),
        np.isinf(x).sum(axis=0),
        np.nanmin(finite, axis=0) == np.nanmax(finite, axis=0),
        len(x) - len(np.unique(x, axis=0)),
        np.nanmin(finite, axis=0),
        np.nanmedian(finite, axis=0),
        np.nanmax(finite, axis=0),
        np.nanstd(finite, axis=0),
        outside.sum(axis=0),
    )


def split_indices(n: int) -> tuple[IntArray, IntArray]:
    if n < 2:
        raise ValueError("Для разбиения нужны хотя бы две строки.")
    shuffled = np.random.default_rng(SEED).permutation(n)
    train_size = min(PCA_LIMIT, n * 4 // 5)
    return shuffled[:train_size], shuffled[train_size:]


def check_feature_sets(train: FloatArray, test: FloatArray) -> None:
    dimensions = len(FEATURES)
    if (
        train.ndim != 2
        or test.ndim != 2
        or train.shape[1] != dimensions
        or test.shape[1] != dimensions
        or len(train) < dimensions
        or len(test) == 0
    ):
        raise ValueError("Ожидаются непустые матрицы HTRU2 с восемью признаками.")


@dataclass
class PCAStudy:
    scaler: StandardScaler
    full: PCA
    train: FloatArray
    test: FloatArray
    errors_train: dict[int, FloatArray]
    errors_test: dict[int, FloatArray]


def pca_study(train: FloatArray, test: FloatArray, scale: bool) -> PCAStudy:
    check_feature_sets(train, test)
    reference_scale = np.std(train, axis=0)
    if not (reference_scale > 0).all():
        raise ValueError("Перед PCA удалите постоянные обучающие признаки.")
    scaler = StandardScaler(with_std=scale).fit(train)
    x_train, x_test = scaler.transform(train), scaler.transform(test)
    full = PCA(svd_solver="full", random_state=SEED).fit(x_train)
    errors: list[dict[int, FloatArray]] = [{}, {}]
    for count in COMPONENTS:
        model = PCA(n_components=count, svd_solver="full", random_state=SEED)
        model.fit(x_train)
        for output, transformed, raw in zip(errors, (x_train, x_test), (train, test)):
            restored = model.inverse_transform(model.transform(transformed))
            residual = (raw - scaler.inverse_transform(restored)) / reference_scale
            output[count] = np.mean(residual**2, axis=1)
    return PCAStudy(
        scaler, full, full.transform(x_train), full.transform(x_test), *errors
    )


@dataclass
class FactorResult:
    count: int
    loadings: FloatArray
    noise: FloatArray
    train_score: float
    test_score: float
    iterations: int


def factor_study(
    train: FloatArray, test: FloatArray, scaler: StandardScaler
) -> list[FactorResult]:
    check_feature_sets(train, test)
    train, test = scaler.transform(train), scaler.transform(test)
    results = []
    for count in FA_COUNTS:
        model = FactorAnalysis(
            n_components=count,
            svd_method="lapack",
            max_iter=5_000,
            tol=0.001,
            random_state=SEED,
        ).fit(train)
        results.append(
            FactorResult(
                count,
                model.components_.T,
                model.noise_variance_,
                model.score(train),
                model.score(test),
                model.n_iter_,
            )
        )
    return results


@dataclass
class Partition:
    method: str
    parameter: float
    labels: IntArray
    sizes: dict[int, int]
    noise: float
    silhouette: float | None
    db_index: float | None
    stability: float
    stability_sd: float


def cluster_metrics(
    x: FloatArray, labels: IntArray
) -> tuple[dict[int, int], float, float | None, float | None]:
    if x.ndim != 2 or labels.shape != (len(x),) or len(x) == 0:
        raise ValueError("Нужна одна метка на каждый объект непустой матрицы.")
    kept = labels != -1
    unique, counts = np.unique(labels[kept], return_counts=True)
    sizes = {int(label): int(size) for label, size in zip(unique, counts)}
    noise = int((~kept).sum()) / len(x)
    if not (1 - noise >= MIN_RETAINED and 2 <= len(unique) < kept.sum()):
        return sizes, noise, None, None
    return (
        sizes,
        noise,
        float(silhouette_score(x[kept], labels[kept])),
        float(davies_bouldin_score(x[kept], labels[kept])),
    )


def fit_partition(x: FloatArray, method: str, parameter: float, seed: int) -> IntArray:
    if method == "KMeans":
        model = KMeans(n_clusters=int(parameter), n_init=20, random_state=seed)
    elif method == "Уорд":
        model = AgglomerativeClustering(n_clusters=int(parameter), linkage="ward")
    elif method == "DBSCAN":
        model = DBSCAN(eps=parameter, min_samples=2 * x.shape[1])
    else:
        raise ValueError(f"Неизвестный метод: {method}")
    return model.fit_predict(x)


def evaluate_partition(
    x: FloatArray, method: str, parameter: float, pairs: IntArray
) -> Partition:
    labels = fit_partition(x, method, parameter, SEED)
    scores = []
    for index, (left, right) in enumerate(pairs):
        shared, i, j = np.intersect1d(left, right, return_indices=True)
        if len(shared) < 2:
            raise ValueError("Недостаточно общих кандидатов для оценки устойчивости.")
        first = fit_partition(x[left], method, parameter, SEED + 2 * index + 1)
        second = fit_partition(x[right], method, parameter, SEED + 2 * index + 2)
        scores.append(adjusted_rand_score(first[i], second[j]))
    return Partition(
        method,
        parameter,
        labels,
        *cluster_metrics(x, labels),
        float(np.mean(scores)),
        float(np.std(scores)),
    )


def neighbor_radii(x: FloatArray) -> tuple[FloatArray, float, FloatArray]:
    if x.ndim != 2 or x.shape[1] == 0 or len(x) <= 2 * x.shape[1]:
        raise ValueError("Недостаточно объектов для поиска k-го соседа.")
    # DBSCAN включает сам объект в min_samples; здесь k его не включает.
    min_samples = 2 * x.shape[1]
    search = NearestNeighbors(n_neighbors=min_samples).fit(x)
    distances, _ = search.kneighbors(x)
    curve = np.sort(distances[:, -1])
    grid = np.linspace(0, 1, len(curve))
    if curve[-1] == curve[0]:
        knee = curve[0]
    else:
        normalized = (curve - curve[0]) / (curve[-1] - curve[0])
        knee = curve[np.argmax(grid - normalized)]
    radii = np.unique(np.r_[np.quantile(curve, EPS_QUANTILES), knee])
    return curve, float(knee), radii[radii > 0]


@dataclass
class ClusterStudy:
    coordinates: FloatArray
    candidates: list[Partition]
    selected: dict[str, Partition]
    curve: FloatArray
    knee: float


def clustering_study(x: FloatArray) -> ClusterStudy:
    if x.ndim != 2 or x.shape[1] != CLUSTER_DIM or len(x) > CLUSTER_LIMIT:
        raise ValueError("Ожидаются четыре координаты и не более 1200 кандидатов.")
    rng = np.random.default_rng(SEED)
    size = int(STABILITY_FRACTION * len(x))
    pairs = np.array(
        [
            [rng.choice(len(x), size, replace=False) for _ in range(2)]
            for _ in range(STABILITY_REPEATS)
        ]
    )
    curve, knee, radii = neighbor_radii(x)
    if not len(radii):
        raise ValueError("Все расстояния до соседей равны нулю.")
    candidates = []
    selected = {}
    for method in ("KMeans", "Уорд", "DBSCAN"):
        grid = radii if method == "DBSCAN" else GROUP_COUNTS
        runs = [evaluate_partition(x, method, float(k), pairs) for k in grid]
        candidates.extend(runs)
        usable = [run for run in runs if run.silhouette is not None]
        if usable:
            selected[method] = max(usable, key=selection_score)
        else:
            selected[method] = min(runs, key=lambda run: abs(run.parameter - knee))
    return ClusterStudy(x, candidates, selected, curve, knee)


def selection_score(partition: Partition) -> float:
    if partition.silhouette is None:
        return -np.inf
    score = (partition.silhouette + partition.stability) / 2
    return score if partition.method != "DBSCAN" else score - partition.noise


def ward_tree(x: FloatArray) -> dict:
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Для дерева Уорда нужны хотя бы две строки.")
    model = AgglomerativeClustering(
        n_clusters=None, distance_threshold=0, linkage="ward"
    ).fit(x)
    # Формат scipy: потомки, высота и количество листьев под узлом.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html
    counts = np.ones(2 * len(x) - 1)
    for index, children in enumerate(model.children_):
        counts[len(x) + index] = counts[children].sum()
    linkage = np.column_stack((model.children_, model.distances_, counts[len(x) :]))
    return dendrogram(linkage, no_plot=True)


@dataclass
class AnomalyScores:
    family: str
    dimension: int
    train: FloatArray
    test: FloatArray
    stability: float | None = None

    @property
    def name(self) -> str:
        return f"{self.family}, {self.dimension}"


def top_indices(scores: FloatArray, fraction: float) -> IntArray:
    if scores.ndim != 1 or len(scores) == 0 or not 0 < fraction <= 1:
        raise ValueError("Нужны одномерные оценки и доля от 0 до 1.")
    size = int(np.ceil(fraction * len(scores)))
    return np.argsort(-scores, kind="stable")[:size]


def anomaly_study(
    study: PCAStudy, train: FloatArray, test: FloatArray
) -> list[AnomalyScores]:
    check_feature_sets(train, test)
    results = []
    for dimension in (8, 2, 4, 6):
        if dimension == 8:
            a, b = study.scaler.transform(train), study.scaler.transform(test)
        else:
            a, b = study.train[:, :dimension], study.test[:, :dimension]
        lists = []
        for seed in FOREST_SEEDS:
            forest = IsolationForest(
                n_estimators=256,
                max_samples=min(256, len(a)),
                contamination="auto",
                random_state=seed,
                n_jobs=1,
            ).fit(a)
            scores = -forest.score_samples(b)
            lists.append(set(top_indices(scores, 0.10)))
            if seed == SEED:
                result = AnomalyScores(
                    "Лес изоляции", dimension, -forest.score_samples(a), scores
                )
        result.stability = float(
            np.mean(
                [len(lists[0] & other) / len(lists[0] | other) for other in lists[1:]]
            )
        )
        results.append(result)
    for dimension in (8, 1, 2, 4, 6):
        a, b = study.train[:, :dimension], study.test[:, :dimension]
        results.append(
            AnomalyScores(
                "Расстояние PCA",
                dimension,
                np.linalg.norm(a, axis=1),
                np.linalg.norm(b, axis=1),
            )
        )
    for dimension in (2, 4, 6):
        results.append(
            AnomalyScores(
                "Остаток PCA",
                dimension,
                study.errors_train[dimension],
                study.errors_test[dimension],
            )
        )
    return results


@dataclass
class Enrichment:
    fraction: float
    selected: int
    pulsars: int
    precision: float
    recall: float
    threshold: float
    confusion: IntArray


@dataclass
class AnomalyResult:
    scores: AnomalyScores
    train_ap: float
    test_ap: float
    test_auc: float
    train_top: list[Enrichment]
    test_top: list[Enrichment]


def enrichment(
    scores: FloatArray, y: IntArray, reference: FloatArray, fraction: float
) -> Enrichment:
    if y.shape != scores.shape or not np.isin(y, (0, 1)).all() or not y.sum():
        raise ValueError("Нужны бинарные метки с хотя бы одним пульсаром.")
    selected = top_indices(scores, fraction)
    stars = int(y[selected].sum())
    # Порог переносится из обучения независимо от тестовых меток.
    threshold = float(reference[top_indices(reference, fraction)[-1]])
    matrix = confusion_matrix(y, scores >= threshold, labels=[0, 1])
    return Enrichment(
        fraction,
        len(selected),
        stars,
        stars / len(selected),
        stars / int(y.sum()),
        threshold,
        matrix,
    )


def evaluate_anomalies(
    scores: list[AnomalyScores], train: IntArray, test: IntArray
) -> list[AnomalyResult]:
    return [
        AnomalyResult(
            run,
            average_precision_score(train, run.train),
            average_precision_score(test, run.test),
            roc_auc_score(test, run.test),
            [enrichment(run.train, train, run.train, f) for f in ANOMALY_FRACTIONS],
            [enrichment(run.test, test, run.train, f) for f in ANOMALY_FRACTIONS],
        )
        for run in scores
    ]
