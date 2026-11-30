"""Проверка полной сборки с исходного архива и чисел заключения."""

import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_report_build_from_source_archive(tmp_path: Path) -> None:
    root = Path(__file__).parent
    checkout = tmp_path / "project"
    checkout.mkdir()
    for source in root.glob("*.py"):
        shutil.copy2(source, checkout / source.name)
    (checkout / "data").mkdir()
    shutil.copy2(root / "data" / "htru2.zip", checkout / "data" / "htru2.zip")
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(checkout / "build" / "matplotlib")
    env["PYTHONIOENCODING"] = "utf-8"
    run = subprocess.run(
        [sys.executable, "build_report.py"],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    tables = checkout / "build" / "tables"
    controls = read_rows(tables / "pc1_controls.csv")
    centered = next(
        row
        for row in controls
        if row["подготовка"] == "центрирование" and row["верхняя доля"] == "0.01"
    )
    scaled = next(
        row
        for row in controls
        if row["подготовка"] == "стандартизация" and row["верхняя доля"] == "0.01"
    )
    assert centered["пульсаров"] == "0" and centered["отобрано"] == "79"
    assert scaled["пульсаров"] == "79" and scaled["отобрано"] == "79"
    assert float(centered["доля дисперсии"]) == pytest.approx(0.8664529434)
    assert float(scaled["доля дисперсии"]) == pytest.approx(0.5077766829)
    assert float(scaled["полнота"]) == pytest.approx(79 / 740)
    rotation = [
        row
        for row in read_rows(tables / "forest_rotation.csv")
        if row["верхняя доля"] == "0.01"
    ]
    assert [(r["представление"], r["пульсаров"]) for r in rotation] == [
        ("исходные признаки", "74"),
        ("все компоненты", "30"),
    ]
    density = read_rows(tables / "dbscan_sensitivity.csv")
    assert [row["min_samples"] for row in density] == ["6", "8", "10"]
    pdf = PdfReader(checkout / "report.pdf")
    text = [" ".join(page.extract_text().split()) for page in pdf.pages]
    start = next(i for i, t in enumerate(text) if re.match(r"^\d+ ЗАКЛЮЧЕНИЕ ", t))
    conclusion = " ".join(text[start:-1])
    assert (
        "ЗАКЛЮЧЕНИЕ На данных обзора HTRU2 первая главная компонента могла "
        "описывать большую часть разброса и при этом плохо выделять пульсары."
        in conclusion
    )
    assert "Метод главных компонент (PCA)" in conclusion
    for row in (centered, scaled):
        share = f'{100 * float(row["доля дисперсии"]):.1f}'.replace(".", ",")
        assert share in conclusion
    assert f'было {centered["пульсаров"]} пульсаров' in conclusion
    assert f'во всех {scaled["отобрано"]} отобранных записях' in conclusion
    extended = next(
        row
        for row in controls
        if row["подготовка"] == "стандартизация" and row["верхняя доля"] == "0.1"
    )
    assert (
        f'первых {extended["отобрано"]} записей по этому показателю нашли '
        f'{extended["пульсаров"]} из 740 пульсаров' in conclusion
    )
    enrichment = read_rows(tables / "anomaly_enrichment.csv")
    forest = {
        row["размерность"]: row["пульсаров"]
        for row in enrichment
        if row["оценка"] == "Лес изоляции"
        and row["выборка"] == "тест"
        and row["верхняя доля"] == "0.01"
    }
    assert (
        f'Из первых {rotation[0]["отобрано"]} записей лес изоляции (IsolationForest) '
        "нашёл "
        f'{forest["8"]} пульсара на восьми исходных показателях и '
        f'{forest["2"]}, {forest["4"]} и {forest["6"]} на двух, четырёх и шести '
        "компонентах соответственно." in conclusion
    )
    assert (
        f'число найденных пульсаров выросло с {rotation[1]["пульсаров"]} '
        f'до {forest["6"]}' in conclusion
    )
    assert "1 %, 5 % и 10 %" in conclusion
    composition = read_rows(tables / "clustering_composition.csv")
    noise = next(
        row
        for row in composition
        if row["метод"] == "DBSCAN" and row["метка группы"] == "-1"
    )
    total = sum(
        int(row["пульсаров"]) for row in composition if row["метод"] == "DBSCAN"
    )
    assert (
        f'{noise["пульсаров"]} из {total} пульсаров обучающей подвыборки' in conclusion
    )
    assert "обучающих кандидатов" in conclusion
    assert "повторные наблюдения одного пульсара" in conclusion.lower()
    assert pdf.metadata.author == "Клименко Георгий"
    assert f"Страниц — {len(pdf.pages)}," in text[1]
    assert "таблиц — 15" in text[1]
    assert all(len(t) > 100 for t in text)
    assert (
        sum(
            len(re.findall(r"^Рисунок \d+ –", page.extract_text(), re.M))
            for page in pdf.pages
        )
        == 9
    )
    assert (
        sum(
            len(re.findall(r"^Таблица \d+ –", page.extract_text(), re.M))
            for page in pdf.pages
        )
        == 15
    )
    first_pdf = hashlib.sha256((checkout / "report.pdf").read_bytes()).digest()
    first_tables = {p.name: p.read_bytes() for p in tables.glob("*.csv")}
    generated = (checkout / "build").resolve()
    assert generated.parent == checkout.resolve() and generated.name == "build"
    shutil.rmtree(generated)
    report = (checkout / "report.pdf").resolve()
    assert report.parent == checkout.resolve()
    report.unlink()
    rebuilt = subprocess.run(
        [sys.executable, "build_report.py"],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    assert rebuilt.returncode == 0, rebuilt.stdout + rebuilt.stderr
    assert hashlib.sha256(report.read_bytes()).digest() == first_pdf
    assert {p.name: p.read_bytes() for p in tables.glob("*.csv")} == first_tables
