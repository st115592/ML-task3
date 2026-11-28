"""Граничные случаи и контроль исходных данных HTRU2."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from analysis import (
    ARCHIVE_SHA256,
    CLUSTER_DIM,
    FA_COUNTS,
    PCA_LIMIT,
    ROWS,
    SEED,
    Partition,
    audit_features,
    cluster_metrics,
    clustering_study,
    enrichment,
    factor_study,
    fit_partition,
    load_data,
    neighbor_radii,
    pca_study,
    selection_score,
    split_indices,
    top_indices,
    ward_tree,
)


@pytest.fixture(autouse=True)
def limit_threads() -> None:
    with threadpool_limits(limits=1):
        yield


def test_archival_shape_and_integrity() -> None:
    x, y = load_data(Path(__file__).parent / "data" / "htru2.zip")
    assert len(ARCHIVE_SHA256) == 64
    assert x.shape == (ROWS, 8)
    assert y.sum() == 1639
    assert audit_features(x).duplicate_count == 0


def test_changed_archive_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"wrong contents")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        load_data(archive)


def test_audit_flags_outliers_duplicates_and_constants() -> None:
    x = np.array(
        [[1, 0], [1, 0], [1, 0], [1, 100], [1, 0], [1, 0], [1, 0], [np.nan, np.inf]]
    )
    result = audit_features(x)
    np.testing.assert_array_equal(result.constant, [True, False])
    np.testing.assert_array_equal(result.outliers, [0, 1])
    np.testing.assert_array_equal(result.missing, [1, 0])
    np.testing.assert_array_equal(result.infinite, [0, 1])
    assert result.duplicate_count == 5


@pytest.mark.parametrize("n,limit", [(2, 1), (15, 12), (ROWS, PCA_LIMIT)])
def test_split_is_disjoint_reproducible_and_size_limited(n: int, limit: int) -> None:
    i, j = split_indices(n)
    second, _ = split_indices(n)
    assert len(i) == limit
    np.testing.assert_array_equal(i, second)
    np.testing.assert_array_equal(np.sort(np.r_[i, j]), np.arange(n))


def test_pca_reconstruction_exact_for_linear_data() -> None:
    direction = np.arange(1, 9, dtype=float)
    train = np.arange(36, dtype=float)[:, None] * direction
    test = np.array([[-100.0], [50.0]]) * direction
    for scale in (True, False):
        result = pca_study(train, test, scale)
        assert result.errors_test[1].max() < 1e-26
        assert result.full.explained_variance_ratio_[0] == pytest.approx(1)
        np.testing.assert_allclose(result.scaler.mean_, train.mean(axis=0))


def test_pca_full_recovery_and_monotonic_errors() -> None:
    rng = np.random.default_rng(SEED)
    train = rng.normal(size=(100, 8))
    test = rng.normal(5, size=(25, 8))
    result = pca_study(train, test, True)
    errors = [row.mean() for row in result.errors_test.values()]
    assert all(a >= b for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-26


def test_factor_analysis_uses_original_feature_count() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(240, 8))
    x[:, 1] += 3 * x[:, 0]
    train, test = x[:200], x[200:]
    scaler = pca_study(train, test, True).scaler
    result = factor_study(train, test, scaler)
    assert tuple(row.count for row in result) == FA_COUNTS
    for row in result:
        assert row.loadings.shape == (8, row.count)
        assert row.noise.shape == (8,)
        assert (row.noise > 0).all()
        assert np.isfinite(row.test_score)


@pytest.mark.parametrize(
    "labels,expected_noise",
    [([-1] * 6, 1), ([0] * 6, 0), (list(range(6)), 0)],
)
def test_undefined_cluster_metrics(labels: list[int], expected_noise: float) -> None:
    x = np.arange(6, dtype=float)[:, None]
    _, noise, silhouette, db = cluster_metrics(x, np.array(labels))
    assert noise == expected_noise
    assert silhouette is None
    assert db is None


def test_dbscan_metrics_exclude_noise() -> None:
    x = np.array([[0], [1], [12], [13], [10_000]], dtype=float)
    y = np.array([0, 0, 1, 1, -1])
    sizes, noise, sil, db = cluster_metrics(x, y)
    assert sizes == {0: 2, 1: 2}
    assert noise == pytest.approx(0.2)
    assert (sil, db) == cluster_metrics(x[:4], y[:4])[2:]
    x = np.arange(100, dtype=float)[:, None]
    y = np.r_[0, 0, 1, 1, np.repeat(-1, 96)]
    assert cluster_metrics(x, y)[2:] == (None, None)


def test_neighbor_distance_excludes_self() -> None:
    x = np.arange(10, dtype=float)[:, None]
    curve, knee, radii = neighbor_radii(x)
    np.testing.assert_array_equal(curve, np.ones(10))
    assert knee == 1
    np.testing.assert_array_equal(radii, [1.0])


@pytest.fixture
def isolated_groups() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    first = rng.normal(0, 0.02, (40, CLUSTER_DIM))
    second = rng.normal(5, 0.02, (40, CLUSTER_DIM))
    return np.r_[first, second], np.repeat([0, 1], (40, 40))


@pytest.mark.parametrize(
    "method,parameter", [("KMeans", 2), ("Уорд", 2), ("DBSCAN", 0.2)]
)
def test_algorithms_split_far_apart_groups(
    method: str, parameter: float, isolated_groups: tuple[np.ndarray, np.ndarray]
) -> None:
    x, truth = isolated_groups
    assert adjusted_rand_score(truth, fit_partition(x, method, parameter, SEED)) == 1


def test_stability_repetition_and_ward_tree(
    isolated_groups: tuple[np.ndarray, np.ndarray],
) -> None:
    x, truth = isolated_groups
    result = clustering_study(x)
    for method in ("KMeans", "Уорд"):
        selected = result.selected[method]
        assert selected.parameter == 2
        assert selected.stability == pytest.approx(1)
        assert adjusted_rand_score(truth, selected.labels) == 1
    tree = ward_tree(x)
    assert len(tree["leaves"]) == len(x)
    assert len(tree["dcoord"]) == len(x) - 1


def test_selection_penalizes_noise_and_handles_invalid_silhouette() -> None:
    x = np.arange(6, dtype=np.int64)
    valid = Partition(
        "DBSCAN",
        1,
        x,
        {0: 2, 1: 2},
        0.25,
        0.6,
        0.3,
        0.8,
        0.0,
        min_samples=8,
        group_ari=0.8,
        group_repeats=10,
    )
    empty = Partition("DBSCAN", 1, x, {}, 1.0, None, None, 1.0, 0.0)
    assert selection_score(valid) == pytest.approx(0.45)
    assert selection_score(empty) == -np.inf


def test_rank_ties_are_stable_and_budget_rounds_up() -> None:
    np.testing.assert_array_equal(top_indices(np.array([3, 1, 3]), 0.34), [0, 2])
    with pytest.raises(ValueError):
        top_indices(np.array([1]), 0)


def test_enrichment_uses_training_threshold_for_confusion() -> None:
    test = np.array([8, 7, 2, 1], dtype=float)
    truth = np.array([1, 0, 1, 0])
    reference = np.array([9, 8, 7, 6], dtype=float)
    result = enrichment(test, truth, reference, 0.5)
    assert (result.selected, result.pulsars, result.precision, result.recall) == (
        2,
        1,
        0.5,
        0.5,
    )
    assert result.threshold == 8
    np.testing.assert_array_equal(result.confusion, [[2, 0], [1, 1]])


def test_feature_names_follow_archival_arff() -> None:
    from io import StringIO
    from zipfile import ZipFile
    from scipy.io import arff
    from analysis import FEATURES

    path = Path(__file__).parent / "data" / "htru2.zip"
    with ZipFile(path) as archive:
        text = archive.read("HTRU_2.arff").decode("ascii").replace("\r", "\n")
    records, metadata = arff.loadarff(StringIO(text))
    names = metadata.names()
    assert names == [
        "Profile_mean",
        "Profile_stdev",
        "Profile_skewness",
        "Profile_kurtosis",
        "DM_mean",
        "DM_stdev",
        "DM_skewness",
        "DM_kurtosis",
        "class",
    ]
    x, y = load_data(path)
    np.testing.assert_array_equal(
        x, np.column_stack([records[name] for name in names[:-1]])
    )
    np.testing.assert_array_equal(y, records["class"].astype(np.int64))
    assert tuple(FEATURES[i] for i in (2, 3, 6, 7)) == (
        "Профиль: асимметрия",
        "Профиль: эксцесс",
        "С/Ш: асимметрия",
        "С/Ш: эксцесс",
    )


@pytest.mark.parametrize("retained,defined", [(10, True), (9, False)])
def test_cluster_metrics_at_retained_fraction_boundary(
    retained: int, defined: bool
) -> None:
    x = np.arange(100, dtype=float)[:, None]
    labels = np.repeat(-1, 100)
    labels[:5] = 0
    labels[5:retained] = 1
    _, _, silhouette, db_index = cluster_metrics(x, labels)
    assert (silhouette is not None) == defined
    assert (db_index is not None) == defined


def test_density_agreement_distinguishes_noise_from_groups() -> None:
    from analysis import density_agreement

    one_group = np.array([0, 0, 0, 0, -1, -1])
    ari, noise = density_agreement(one_group, one_group)
    assert ari is None
    assert noise == 1.0
    first = np.array([0, 0, 1, 1, -1, -1])
    second = np.array([4, 4, 3, 3, -1, 9])
    ari, noise = density_agreement(first, second)
    assert ari == 1.0
    assert noise == 0.5


def test_isolation_scores_constant_limit_and_dimensions() -> None:
    from analysis import isolation_scores

    train, test = np.zeros((32, 2)), np.zeros((5, 2))
    result = isolation_scores(train, test, "контроль", 2)
    assert result.train.shape == (32,)
    assert result.test.shape == (5,)
    np.testing.assert_allclose(result.test, result.test[0])
    assert result.stability == 1
    with pytest.raises(ValueError):
        isolation_scores(train, test[:, :1], "контроль", 2)


def test_dbscan_respects_explicit_min_samples() -> None:
    x = np.array([[0], [0.01], [0.02], [10], [10.01], [10.02]])
    labels = fit_partition(x, "DBSCAN", 0.05, SEED, min_samples=2)
    assert set(labels) == {0, 1}
    np.testing.assert_array_equal(
        fit_partition(x, "DBSCAN", 0.05, SEED, min_samples=4), np.repeat(-1, 6)
    )
    with pytest.raises(ValueError):
        neighbor_radii(x, min_samples=0)


@pytest.mark.parametrize("size, expected", [(9, {6, 8}), (10, {6, 8, 10})])
def test_clustering_with_small_sample(size: int, expected: set[int]) -> None:
    x = np.random.default_rng(SEED).normal(size=(size, CLUSTER_DIM))
    result = clustering_study(x)
    tried = {p.min_samples for p in result.candidates if p.method == "DBSCAN"}
    assert tried == expected
    assert result.selected["DBSCAN"].labels.shape == (size,)


def test_neighbor_radius_can_include_entire_sample() -> None:
    x = np.arange(10, dtype=float)[:, None]
    distances, _, _ = neighbor_radii(x, min_samples=len(x))
    np.testing.assert_allclose(distances, np.repeat(np.arange(5, 10), 2))
    with pytest.raises(ValueError):
        neighbor_radii(x, min_samples=len(x) + 1)
