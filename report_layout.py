"""Вёрстка отчёта по результатам расчёта, без ручного переноса чисел."""

import os
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

import numpy as np
from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents
from sklearn.metrics import adjusted_rand_score

from analysis import (
    CLUSTER_DIM,
    COMPONENTS,
    EPS_QUANTILES,
    FA_TEST,
    FA_TRAIN,
    FEATURE_CODES,
    FEATURES,
    FOREST_SEEDS,
    SEED,
    STABILITY_FRACTION,
    STABILITY_REPEATS,
    WARD_TREE_SIZE,
    DBSCAN_MIN_SAMPLES,
    selection_score,
    neighbor_radii,
)

if TYPE_CHECKING:
    from build_report import Study

TITLE = "Необычные радиоисточники и редкий класс пульсаров"
WIDTH = 165 * mm


def number(value: float | None, places: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{places}f}".replace(".", ",").replace("-", "−")


def percent(value: float, places: int = 1) -> str:
    return f"{number(100 * value, places)}\u00a0%"


def integer(value: int) -> str:
    return f"{value:,}".replace(",", "\u00a0")


def small_number(value: float) -> str:
    return number(value, 5) if abs(value) >= 1e-5 else "≈ 0"


def register_fonts() -> None:
    fonts = [
        (
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            "times.ttf",
            "timesbd.ttf",
        ),
        (
            Path("/usr/share/fonts/truetype/msttcorefonts"),
            "Times_New_Roman.ttf",
            "Times_New_Roman_Bold.ttf",
        ),
        (
            Path("/usr/share/fonts/truetype/liberation2"),
            "LiberationSerif-Regular.ttf",
            "LiberationSerif-Bold.ttf",
        ),
        (
            Path(get_data_path()) / "fonts" / "ttf",
            "DejaVuSerif.ttf",
            "DejaVuSerif-Bold.ttf",
        ),
    ]
    for folder, regular, bold in fonts:
        if (folder / regular).is_file() and (folder / bold).is_file():
            pdfmetrics.registerFont(TTFont("ReportSerif", str(folder / regular)))
            pdfmetrics.registerFont(TTFont("ReportSerifBold", str(folder / bold)))
            return
    raise FileNotFoundError("Не найден шрифт отчёта с кириллицей.")


class Document(BaseDocTemplate):
    def afterFlowable(self, flowable: object) -> None:
        if isinstance(flowable, Paragraph):
            levels = {"Heading": 0, "Subheading": 1}
            level = levels.get(flowable.style.name)
            if level is not None:
                title = flowable.getPlainText()
                key = f"section-{title}"
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (level, title, self.page, key))


class Layout:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.story = []
        self.figures = 0
        self.tables = 0
        self.body = ParagraphStyle(
            "Body",
            fontName="ReportSerif",
            fontSize=12,
            leading=18,
            firstLineIndent=12.5 * mm,
            alignment=TA_JUSTIFY,
            spaceAfter=3,
        )
        self.plain = ParagraphStyle("Plain", parent=self.body, firstLineIndent=0)
        self.center = ParagraphStyle("Center", parent=self.plain, alignment=TA_CENTER)
        self.structural = ParagraphStyle(
            "Structural",
            parent=self.center,
            fontName="ReportSerifBold",
            fontSize=14,
            leading=21,
            spaceAfter=14,
            keepWithNext=True,
        )
        self.heading = ParagraphStyle("Heading", parent=self.structural)
        self.section_heading = ParagraphStyle(
            "SectionHeading",
            parent=self.heading,
            alignment=TA_LEFT,
            firstLineIndent=12.5 * mm,
        )
        self.sub = ParagraphStyle(
            "Subheading",
            parent=self.section_heading,
            fontSize=12,
            leading=18,
            spaceBefore=8,
            spaceAfter=5,
        )
        self.cell = ParagraphStyle(
            "Cell",
            parent=self.plain,
            fontSize=10,
            leading=12,
            alignment=TA_LEFT,
            spaceAfter=0,
        )
        self.table_caption = ParagraphStyle(
            "TableCaption",
            parent=self.plain,
            alignment=TA_LEFT,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        )
        self.image_caption = ParagraphStyle(
            "ImageCaption",
            parent=self.center,
            fontSize=12,
            leading=16,
            spaceBefore=5,
            spaceAfter=7,
        )

    def paragraphs(self, *texts: str) -> None:
        for text in texts:
            self.story.append(Paragraph(text, self.body))

    def page(self) -> None:
        self.story.append(PageBreak())

    def heading_page(self, title: str, numbered: bool = False) -> None:
        self.page()
        style = self.section_heading if numbered else self.heading
        if numbered:
            style = ParagraphStyle("Heading", parent=style)
        self.story.append(Paragraph(title, style))

    def subheading(self, text: str) -> None:
        self.story.append(Paragraph(text, self.sub))

    def figure(self, filename: str, title: str) -> None:
        self.figures += 1
        image = Image(str(self.folder / f"{filename}.png"))
        image.drawHeight = WIDTH * image.imageHeight / image.imageWidth
        image.drawWidth = WIDTH
        self.story.append(
            KeepTogether(
                [
                    image,
                    Paragraph(f"Рисунок {self.figures} – {title}", self.image_caption),
                ]
            )
        )

    def table(self, title: str, headers: list[str], rows: list, widths: list) -> None:
        self.tables += 1
        self.story.append(
            Paragraph(f"Таблица {self.tables} – {title}", self.table_caption)
        )
        values = [
            [Paragraph(escape(str(value)), self.cell) for value in row]
            for row in [headers, *rows]
        ]
        table = Table(
            values,
            colWidths=[WIDTH * w / sum(widths) for w in widths],
            hAlign="LEFT",
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.65, colors.black),
                ]
            )
        )
        table.spaceAfter = 7
        self.story.append(table)


def introduction(r: Layout, s: "Study") -> None:
    r.heading_page("ВВЕДЕНИЕ")
    r.paragraphs(
        "Пульсар — это вращающаяся нейтронная звезда. Если её радиолуч проходит "
        "в направлении Земли, телескоп регистрирует повторяющиеся импульсы. "
        "Радиопомехи и случайный шум иногда дают похожие записи. Настоящие "
        "пульсары встречаются примерно в одной записи из десяти [1, 2]. "
        "Каждую запись описывают восемь показателей. Они характеризуют форму "
        "радиоимпульса и то, насколько хорошо сигнал различим на фоне шума.",
        "Чтобы сравнивать записи по меньшему числу показателей, исходные "
        "измерения можно объединить в новые показатели, которые называют "
        "главными компонентами. Первая главная компонента описывает наибольший "
        "разброс среди всех записей. Главный вопрос домашнего задания — может "
        "ли она описывать большую часть разброса и при этом плохо сохранять "
        "сведения о редких сигналах пульсаров?",
        "Сначала проверили, помогает ли первая компонента сама по себе "
        "выделить пульсары. Затем сравнили, как один и тот же способ поиска "
        "необычных записей работает с восемью исходными показателями и с "
        "несколькими главными компонентами. Записи, сильнее отличавшиеся "
        "от остальных, ставили в начало списка. Только после этого проверяли, "
        "какая доля первых записей действительно относилась к пульсарам.",
        "Отдельно выясняли, сохраняются ли группы похожих записей при разных "
        "способах сравнения и чаще ли в этих группах встречаются пульсары.",
    )
    r.heading_page("1 Данные и протокол проверки", numbered=True)
    r.subheading("1.1 Происхождение и признаки")
    total = len(s.y_train) + len(s.y_test)
    positives = int(s.y_train.sum() + s.y_test.sum())
    r.paragraphs(
        f"Набор HTRU2 из архива UCI собран в южной части обзора неба High Time "
        f"Resolution Universe по наблюдениям обсерватории Паркса [1, 2]. В нём "
        f"{integer(total)} кандидатов, из них {integer(positives)} подтверждённых "
        f"примеров ({percent(positives / total)}) и {integer(total - positives)} "
        "ложных срабатываний от помех и шума. Строка соответствует одному кандидату. "
        f"Уникальных восьмимерных векторов {integer(total - s.audit.duplicate_count)}. "
        "В архиве отсутствуют идентификаторы источников, сеансов и координаты. "
        "В статье авторов указаны 725 известных пульсаров с повторными "
        "обнаружениями и гармониками [2, раздел 5.1.1]. Поэтому уникальные "
        "векторы не гарантируют независимость источников. Установить, какие "
        "строки относятся к одному объекту, по опубликованным признакам нельзя.",
        "Статистики первого блока вычислены по импульсному профилю, свёрнутому "
        "по периоду и усреднённому по времени и частоте. Второй блок вычислен по "
        "ординатам кривой отношения сигнал/шум при разных пробных значениях "
        "дисперсионной меры. Все восемь входов и их единицы перечислены в таблице 1.",
    )
    r.table(
        "Порядок статистик в исходном CSV",
        ["Код", "Измерение", "Единицы"],
        [
            (code, name, unit)
            for code, name, unit in zip(
                FEATURE_CODES,
                FEATURES,
                ("единицы отсчёта профиля",) * 2
                + ("безразмерная",) * 2
                + ("отношение, безразмерная",) * 2
                + ("безразмерная",) * 2,
            )
        ],
        [15, 74, 76],
    )
    r.paragraphs(
        "Порядок столбцов CSV сверён с заголовками ARFF из того же архива. "
        "Числовые записи файлов совпадают. В каждом блоке третьей записана "
        "асимметрия, четвёртым — эксцесс. В текстовом описании архива эти "
        "две позиции перечислены в обратном порядке. Асимметрия характеризует "
        "несимметричность формы, эксцесс — выраженность редких крайних отсчётов [2].",
        "Абсолютная калибровка профиля в архиве не дана, перевод в единицы потока "
        "невозможен. Дисперсионная мера задаёт аргумент кривой. В таблице находятся "
        "статистики её безразмерной ординаты, отношения сигнал/шум [1, 2].",
    )
    r.page()
    r.subheading("1.2 Проверка данных и разбиение")
    a = s.audit
    r.paragraphs(
        f"В восьми признаках найдено {a.missing.sum()} пропусков, "
        f"{a.infinite.sum()} бесконечных значений, {a.constant.sum()} "
        f"постоянных столбцов и {a.duplicate_count} точных повторов векторов. "
        "В таблице 2 указаны границы наблюдений и число значений вне ограждений "
        "Тьюки, отстоящих на 1,5 межквартильного размаха от первого и третьего "
        "квартилей [3]. Эти значения сохранены: редкие физические сигналы и сильные "
        "помехи могут давать крайние статистики. Заполнение пропусков не потребовалось.",
    )
    r.table(
        "Диапазон и возможные выбросы",
        ["Код", "Минимум", "Медиана", "Максимум", "Ст. откл.", "Вне ограждений"],
        [
            (
                code,
                *(
                    number(v[i], 2)
                    for v in (a.minimum, a.median, a.maximum, a.deviation)
                ),
                integer(a.outliers[i]),
            )
            for i, code in enumerate(FEATURE_CODES)
        ],
        [15, 28, 28, 29, 30, 35],
    )
    r.paragraphs(
        f"После перемешивания строк без возвращения (генератор NumPy, начальное "
        f"состояние {SEED}) первые {integer(len(s.train_ids))} строк отведены на "
        f"обучение, оставшиеся {integer(len(s.test_ids))} — на отложенную проверку. "
        "Метки исключены из входов, разбиения и подбора параметров. Все "
        "средние, стандартные отклонения, главные оси и пороги тревоги оценены "
        "на обучении. Варианты подготовки — вычитание среднего и вычитание "
        "среднего с делением на обучающее стандартное отклонение.",
        f"Для факторного анализа заранее взяты первые {integer(FA_TRAIN)} строк "
        f"обучения и {FA_TEST} строк проверки. На них построена и сопоставимая "
        f"PCA. Кластеризация проведена на первых {integer(len(s.cluster_truth))} "
        "строках обучения. Матрица обучения PCA в формате float64 занимает "
        f"{number(len(s.train_ids) * 8 * 8 / 2**20, 2)} МиБ. Для расчёта метрик "
        "кластеризации полная квадратная матрица расстояний на 1 200 объектах "
        f"занимала бы {number(1200**2 * 8 / 2**20, 1)} МиБ. Это ориентиры по "
        "массивам, без расхода памяти библиотек.",
    )


def reduction(r: Layout, s: "Study") -> None:
    r.heading_page("2 Снижение размерности", numbered=True)
    r.subheading("2.1 Главные компоненты")
    a = s.standard.full.explained_variance_ratio_
    b = s.centered.full.explained_variance_ratio_
    dominant = int(np.argmax(np.abs(s.centered.full.components_[0])))
    r.paragraphs(
        "PCA выбирает ортогональные направления наибольшего разброса. В каждом "
        "пространстве подготовки проекция на первые компоненты минимизирует "
        "квадрат евклидовой ошибки восстановления [4]. Для сравнения двух "
        "подготовок использована одна шкала ошибки: после обратного "
        "преобразования остатки по каждому исходному признаку разделены на его "
        "обучающее стандартное отклонение, возведены в квадрат и усреднены по "
        "признакам и кандидатам.",
        f"На рисунке 1 без стандартизации PC1 захватывает {percent(b[0])} "
        f"дисперсии и сильнее всего направлена вдоль признака {FEATURE_CODES[dominant]} "
        f"({FEATURES[dominant]}). После стандартизации вклад PC1 равен "
        f"{percent(a[0])}, первых двух осей — {percent(a[:2].sum())}, первых "
        f"четырёх — {percent(a[:4].sum())}. Сильный перевес первой оси в "
        "центрированных координатах связан с численным масштабом исходных статистик.",
    )
    r.figure(
        "pca",
        "Дисперсия и восстановление. Сплошные линии слева показывают "
        "накопленные доли. Справа стандартизованная PCA уменьшает ошибку "
        "при малом числе компонент в общей шкале сравнения.",
    )
    r.paragraphs(
        "Численные значения ошибки на отложенных кандидатах приведены в таблице 3. "
        f"При четырёх стандартизованных компонентах ошибка на обучении "
        f"равна {small_number(s.standard.errors_train[4].mean())}, "
        f"на отложенных данных — {small_number(s.standard.errors_test[4].mean())}."
    )
    r.table(
        "Средний квадрат ошибки восстановления на отложенных данных, безразмерный",
        [
            "Компонент",
            "Центрирование",
            "Стандартизация",
            "Подвыборка факторного анализа",
        ],
        [
            (
                k,
                small_number(s.centered.errors_test[k].mean()),
                small_number(s.standard.errors_test[k].mean()),
                small_number(s.matched.errors_test[k].mean()),
            )
            for k in COMPONENTS
        ],
        [27, 42, 42, 54],
    )
    r.page()
    r.subheading("2.2 Факторная модель и нагрузки")
    ma = s.matched.full.explained_variance_ratio_
    f2, f3, f5 = s.factors
    r.paragraphs(
        "Факторная модель описывает совместную изменчивость признаков через общие "
        "латентные переменные и оценивает отдельную шумовую дисперсию каждого "
        "признака. Факторы имеют единичную ковариацию, а ковариация остаточного "
        "шума диагональна. Модель обучена на восьми стандартизованных исходных "
        "статистиках из той же подвыборки, что и сопоставимая PCA [4].",
        f"На этой подвыборке первые две главные компоненты сохраняют "
        f"{percent(ma[:2].sum())} дисперсии. Таблица 4 показывает средний "
        "логарифм плотности на кандидата, рассчитанный методом score. Он оценивает "
        "соответствие факторной модели отложенным данным.",
    )
    r.table(
        "Логарифм правдоподобия факторных моделей на одну строку",
        ["Факторов", "Обучение", "Проверка", "Итераций"],
        [
            (f.count, number(f.train_score), number(f.test_score), f.iterations)
            for f in s.factors
        ],
        [30, 45, 45, 45],
    )
    r.paragraphs(
        "На рисунке 2 показаны ведущие направления PCA и матрицы факторных нагрузок."
    )
    r.figure(
        "loadings",
        "На PC1 заметен вклад формы профиля и статистик кривой С/Ш. В двухфакторной "
        "модели первый фактор особенно сильно нагружен на асимметрию кривой С/Ш.",
    )
    r.page()
    r.subheading("2.3 Остаточная изменчивость и двухмерная проекция")
    large = int(np.argmax(f2.noise))
    f2f1 = np.argsort(np.abs(f2.loadings[:, 0]))[-3:][::-1]
    dominant_pca = np.argsort(np.abs(s.standard.full.components_[0]))[-3:][::-1]
    r.paragraphs(
        "Знаки осей условны. Поворот факторов может изменить нагрузки при той же "
        "ковариации. Поэтому физическую интерпретацию имеют совместные изменения "
        "измеренных статистик.",
        f"В двухфакторной модели наибольшие по модулю нагрузки первого фактора "
        f"имеют {', '.join(FEATURE_CODES[i] for i in f2f1)}. Больше всего "
        f"остаточной дисперсии у {FEATURE_CODES[large]} "
        f"({number(f2.noise[large])}, таблица 5). От двух к пяти факторам "
        f"среднее отложенное логарифмическое правдоподобие изменилось с "
        f"{number(f2.test_score)} до {number(f5.test_score)}. Для всех трёх "
        "размерностей оно ниже обучающего. Близкие к нулю остаточные дисперсии "
        "отражают подгонку модели к взаимосвязанным статистикам. Их нельзя "
        "интерпретировать как измеренный собственный шум телескопа.",
    )
    r.table(
        "Собственные шумовые дисперсии факторного анализа, безразмерные",
        ["Модель", *FEATURE_CODES],
        [(f"{f.count} факт.", *(number(v, 5) for v in f.noise)) for f in (f2, f3, f5)],
        [24, *(17 for _ in FEATURE_CODES)],
    )
    pc1 = s.standard.test[:, 0]
    med_positive = np.median(pc1[s.y_test == 1])
    med_negative = np.median(pc1[s.y_test == 0])
    r.paragraphs(
        f"В основной стандартизованной PCA самые крупные по модулю веса PC1 "
        f"приходятся на {', '.join(FEATURE_CODES[i] for i in dominant_pca)}. "
        "Это сочетание формы импульса и разброса отношения сигнал/шум. На "
        f"рисунке 3 медиана PC1 для пульсаров равна {number(med_positive, 2)}, "
        f"для помех и шума — {number(med_negative, 2)}. Метки добавлены "
        "после построения проекции."
    )
    r.figure(
        "physical_projection",
        "Дисперсия PCA и классы на плоскости PC1–PC2. "
        "Пульсары смещены по PC1, при этом облака кандидатов перекрываются.",
    )


def clustering(r: Layout, s: "Study") -> None:
    r.heading_page("3 Кластеризация кандидатов", numbered=True)
    r.subheading("3.1 Выбор параметров без меток")
    r.paragraphs(
        f"Метод k-средних (KMeans), агломеративный метод Уорда и DBSCAN "
        f"получили одни и те же {integer(len(s.cluster_truth))} кандидатов с "
        f"{CLUSTER_DIM} координатами стандартизованной PCA [5]. Компоненты "
        "оставлены в их естественном масштабе: евклидово расстояние учитывает "
        "больший разброс вдоль ранних осей. Для проверки влияния масштаба весь "
        "подбор повторён на тех же строках в PCA после одного центрирования.",
        f"Устойчивость оценивалась по {STABILITY_REPEATS} парам подвыборок по "
        f"{percent(STABILITY_FRACTION, 0)} строк от исходной подвыборки. Каждую "
        "пару кластеризовали заново и на её пересечении вычисляли скорректированный "
        "индекс Рэнда (ARI). ARI равен единице при совпадении разбиений и близок к "
        "нулю при случайном согласии. Для k-средних и Уорда проверены k от 2 до 6. "
        "Выбраны параметры с "
        "наибольшим средним из силуэта и среднего ARI.",
    )
    proportions = ", ".join(number(q * 100, 1) for q in EPS_QUANTILES)
    db = s.clusters.selected["DBSCAN"]
    values = [
        p.parameter
        for p in s.clusters.candidates
        if p.method == "DBSCAN" and p.min_samples == db.min_samples
    ]
    r.paragraphs(
        "Порог min_samples ограничивает образование групп из случайно близких "
        "пар. Для четырёх координат базовое значение равно 8. "
        "Это эвристика 2 × размерность, поэтому дополнительно проверены "
        "соседние значения 6 и 10. Для каждого построена своя сетка ε "
        "по расстоянию до соседа и выполнены те же повторные подвыборки.",
        f"Выбрано min_samples = {db.min_samples}. На рисунке 4 показано "
        f"расстояние до {db.min_samples - 1}-го соседа без самой точки. "
        "Сетка ε включала излом нормированной кривой и её процентили "
        f"{proportions}. Для выбранного min_samples диапазон ε составил "
        f"{number(min(values))}–{number(max(values))}.",
        "Устойчивость групп и шумовых меток оценена раздельно. "
        "Правило выбора параметров и полный контроль приведены в разделе 5.",
    )
    r.figure(
        "cluster_parameters",
        f"Выбор числа групп и радиуса. Метки на графике ARI "
        f"показывают средние, отрезки – ± одно стандартное отклонение. Для "
        f"DBSCAN выбран ε = {number(db.parameter)}.",
    )
    r.page()
    r.subheading("3.2 Проверенные разбиения и дерево слияний")
    r.paragraphs(
        "Силуэт выше при лучшем отделении групп. Индекс Дэвиса–Болдина "
        "уменьшается, когда внутригрупповой разброс мал относительно расстояний "
        "между группами. Для DBSCAN обе метрики посчитаны только на точках, "
        "вошедших в группы, при наличии хотя бы двух групп и сохранении не менее "
        "10 % точек. Таблицы 6 и 7 приводят проверенные параметры и результаты.",
    )
    r.table(
        "Число групп в k-средних и методе Уорда",
        [
            "Метод",
            "Групп",
            "Силуэт",
            "Индекс Д–Б",
            "ARI, среднее ± ст. откл.",
            "Выбран",
        ],
        [
            (
                p.method,
                int(p.parameter),
                number(p.silhouette),
                number(p.db_index),
                f"{number(p.stability)} ± {number(p.stability_sd)}",
                "да" if p is s.clusters.selected[p.method] else "",
            )
            for p in s.clusters.candidates
            if p.method != "DBSCAN"
        ],
        [28, 15, 25, 26, 48, 23],
    )
    r.table(
        f"Радиусы DBSCAN при min_samples = {db.min_samples}",
        ["ε", "Групп", "Шум", "Силуэт", "Индекс Д–Б", "Полный ARI"],
        [
            (
                number(p.parameter),
                len(p.sizes),
                percent(p.noise),
                number(p.silhouette),
                number(p.db_index),
                number(p.stability),
            )
            for p in s.clusters.candidates
            if p.method == "DBSCAN" and p.min_samples == db.min_samples
        ],
        [23, 19, 27, 28, 29, 39],
    )
    r.page()
    r.paragraphs(
        f"Дерево Уорда на рисунке 5 построено для {WARD_TREE_SIZE} случайно "
        "отобранных строк из общей подвыборки. Высокие слияния показывают масштаб, "
        "на котором ветви становятся общей группой.",
    )
    r.figure(
        "ward",
        "Дерево слияний. На верхних уровнях объединяются крупные ветви, "
        "на нижних видна неоднородность внутри этих ветвей.",
    )
    r.subheading("3.3 Сопоставление алгоритмов и проверка состава")
    r.paragraphs(
        "На рисунке 6 все алгоритмы показаны в одной плоскости. Их разбиения "
        "рассчитывались в четырёх координатах. Размеры и показатели выбранных "
        "решений приведены в таблице 8. Номера и цвета групп условны и относятся "
        "к каждому разбиению отдельно.",
    )
    r.figure(
        "clusters",
        "Разбиения в плоскости PC1–PC2. Методы расходятся в числе "
        "и границах групп. Крестиками отмечены кандидаты, отнесённые DBSCAN к шуму.",
    )
    r.table(
        "Выбранные разбиения на стандартизованной PCA",
        ["Метод", "Групп", "Размеры групп", "Шум", "Силуэт", "Индекс Д–Б", "ARI"],
        [
            (
                p.method,
                len(p.sizes),
                ", ".join(str(n) for n in p.sizes.values()),
                percent(p.noise),
                number(p.silhouette),
                number(p.db_index),
                number(p.stability),
            )
            for p in s.clusters.selected.values()
        ],
        [23, 15, 36, 22, 22, 25, 22],
    )
    r.page()
    r.paragraphs(
        f"После выбора параметров проверен состав групп (таблица 9). Доля "
        f"пульсаров в общей подвыборке равна {percent(s.cluster_truth.mean())}. "
        "Для шума DBSCAN состав приведён отдельной строкой."
    )
    rows = []
    for method, p in s.clusters.selected.items():
        for label in np.unique(p.labels):
            mask = p.labels == label
            rows.append(
                (
                    method,
                    "шум (−1)" if label == -1 else label,
                    int(mask.sum()),
                    int(s.cluster_truth[mask].sum()),
                    percent(s.cluster_truth[mask].mean()),
                )
            )
    r.table(
        "Состав выбранных групп по исходным меткам",
        ["Метод", "Метка группы", "Кандидатов", "Пульсаров", "Доля пульсаров"],
        rows,
        [30, 32, 28, 30, 45],
    )
    comparisons = []
    for name, original in s.clusters.selected.items():
        alternate = s.alternate_clusters.selected[name]
        agreement = adjusted_rand_score(original.labels, alternate.labels)
        comparisons.append(
            f"{name} — {number(agreement)} (групп {len(alternate.sizes)}, "
            f"силуэт {number(alternate.silhouette)}, шум {percent(alternate.noise)})"
        )
    km = s.clusters.selected["KMeans"]
    enriched = max(km.sizes, key=lambda k: s.cluster_truth[km.labels == k].mean())
    mask = km.labels == enriched
    r.paragraphs(
        f"В наиболее обогащённой группе k-средних "
        f"{s.cluster_truth[mask].sum()} пульсаров из {mask.sum()} кандидатов "
        f"({percent(s.cluster_truth[mask].mean())}). Всего в подвыборке "
        f"{s.cluster_truth.sum()} пульсаров. Сходство при повторном отборе "
        f"кандидатов в той же геометрии высокое (ARI k-средних "
        f"{number(km.stability)}), но проверка другой нормировки даёт следующее "
        f"согласие с основным разбиением. {' '.join(item + '.' for item in comparisons)}",
        "Выделенная область даёт обогащение пульсарами, но границы зависят от "
        "шкалы и определения группы. Для метода Уорда и DBSCAN стандартного "
        "предсказания метки новых объектов нет [5]. Здесь сравниваются разбиения "
        "общей подвыборки, а переносимость кластеров на отложенные данные "
        "отдельно не оценивалась.",
    )


def anomaly(r: Layout, s: "Study") -> None:
    r.heading_page("4 Поиск редких кандидатов", numbered=True)
    r.subheading("4.1 Оценки аномальности и бюджет проверки")
    baseline = float(s.y_test.mean())
    forest = [a for a in s.anomalies if a.scores.family == "Лес изоляции"]
    full, two, four, six = forest
    pc1 = next(
        a
        for a in s.anomalies
        if a.scores.family == "Расстояние PCA" and a.scores.dimension == 1
    )
    r.paragraphs(
        "Лес изоляции оценивает, насколько легко случайные пороги отделяют "
        "кандидата от других точек [6, 7]. Для каждого представления обучено "
        "256 деревьев с 256 строками на дерево. Базовый лес использует восемь "
        "стандартизованных исходных признаков. Остальные леса используют "
        "первые 2, 4 или 6 компонент PCA без дополнительного масштабирования.",
        "Для PCA отдельно рассмотрены расстояние от центра по сохранённым "
        "координатам и остаток восстановления. Для восьми компонент расстояние "
        "совпадает с расстоянием в полном стандартизованном пространстве. "
        "При полном числе компонент остаток равен нулю с точностью вычислений "
        "и ранжирования не даёт. Одномерный случай проверен по модулю PC1 в обеих "
        "шкалах. Лес также проверен на всех восьми компонентах для оценки "
        "влияния поворота осей без сокращения размерности (раздел 5).",
        f"Кандидаты отложенной части отсортированы по убыванию аномальности. "
        f"Рассмотрены верхние 1 %, 5 % и 10 % списка с округлением количества "
        f"записей вверх. Метки открыты для итогового подсчёта. Фоновая доля "
        f"пульсаров в отложенной части — {percent(baseline)}. Зависимость "
        "обогащения от бюджета и размерности показана на рисунке 7.",
    )
    r.figure(
        "enrichment",
        f"Пульсары среди отобранных. В верхнем 1 % исходный лес даёт "
        f"{percent(full.test_top[0].precision)}, лес на двух компонентах — "
        f"{percent(two.test_top[0].precision)}. Пунктир показывает фон.",
    )
    r.paragraphs(
        f"Метод с наибольшей сохранённой дисперсией среди сокращённых "
        f"пространств не обязан лучше ранжировать объекты. Например, на "
        f"четырёх компонентах лес дал {percent(four.test_top[0].precision)} "
        f"пульсаров в верхнем 1 %, на шести — {percent(six.test_top[0].precision)}."
    )
    r.page()
    r.subheading("4.2 Проверка ранжирования")
    r.paragraphs(
        "В таблице 10 приведены AP (средняя точность с взвешиванием по "
        "приращениям полноты) и площадь под ROC-кривой. Кривая точности и "
        "полноты особенно важна при малой доле пульсаров. ROC отражает "
        "соотношение доли ложных тревог и полноты. Оценки обогащения для всех "
        "бюджетов приведены в таблице 11.",
    )
    r.table(
        "Метрики ранжирования и устойчивость верхней десятой части",
        [
            "Оценка",
            "Размерность",
            "AP обучение",
            "AP проверка",
            "ROC AUC проверка",
            "Жаккар",
        ],
        [
            (
                a.scores.family,
                a.scores.dimension,
                number(a.train_ap),
                number(a.test_ap),
                number(a.test_auc),
                number(a.scores.stability),
            )
            for a in s.anomalies
        ],
        [43, 22, 25, 24, 31, 20],
    )
    r.table(
        "Доля пульсаров среди отобранных кандидатов на проверке",
        ["Оценка", "Размерность", "Верхний 1 %", "Верхние 5 %", "Верхние 10 %"],
        [
            (
                a.scores.family,
                a.scores.dimension,
                *(percent(t.precision) for t in a.test_top),
            )
            for a in s.anomalies
        ],
        [47, 23, 30, 32, 33],
    )
    r.page()
    r.paragraphs(
        f"Сходство списков леса оценено по Жаккару: размер пересечения "
        f"делится на размер объединения. Показано среднее совпадение списка "
        f"при основном начальном состоянии {FOREST_SEEDS[0]} с четырьмя "
        f"другими ({', '.join(map(str, FOREST_SEEDS[1:]))}). Оно лежит в "
        f"диапазоне {number(min(a.scores.stability for a in forest))}–"
        f"{number(max(a.scores.stability for a in forest))}. Это проверка "
        "случайности деревьев при том же наборе обучения.",
        f"Поведение кривых (рисунок 8) согласуется с таблицей 10: лес на восьми "
        f"входах превосходит свои сокращённые варианты по AP и ROC AUC. "
        f"Для |PC1| AP составила {number(pc1.train_ap)} на обучении и "
        f"{number(pc1.test_ap)} на отложенной части. Среди верхних "
        f"{pc1.test_top[0].selected} кандидатов по |PC1| обнаружено "
        f"{pc1.test_top[0].pulsars} пульсаров.",
    )
    r.figure(
        "ranking",
        "ROC-кривые и кривые точности и полноты на отложенных "
        "кандидатах. Низкая доля ложных тревог сама по себе может сочетаться "
        "с большим числом ложных кандидатов в верхней части списка.",
    )
    r.page()
    r.subheading("4.3 Порог, перенесённый из обучения")
    r.paragraphs(
        "Для матриц ошибок пороги рассчитаны по обучающим оценкам: порог равен "
        "оценке последней строки в верхних 1 %, 5 % или 10 % обучающего списка. "
        "На отложенных строках тревогой считалась оценка не ниже порога. "
        "Число тревог здесь может отличаться от размера верхней доли "
        "отложенного списка. На рисунке 9 показаны матрицы леса для порога "
        "10 % обучения. В таблице 12 для этого порога приведены доля тревог, "
        "точность и полнота. Матрицы для остальных порогов рассчитаны тем же способом.",
    )
    r.figure(
        "confusion",
        "Матрицы ошибок леса изоляции. Числа показывают количество "
        "кандидатов, насыщенность цвета – долю в строке. 1 означает пульсар "
        "на вертикальной оси и тревогу на горизонтальной.",
    )
    rows = []
    for a in forest:
        tn, fp, fn, tp = a.test_top[-1].confusion.ravel()
        rows.append(
            (
                a.scores.dimension,
                int(fp + tp),
                percent((fp + tp) / (tn + fp + fn + tp)),
                percent(tp / (fp + tp)),
                percent(tp / (fn + tp)),
            )
        )
    r.table(
        "Работа леса при пороге 10 % обучения",
        ["Размерность", "Тревог", "Доля тревог", "Точность", "Полнота"],
        rows,
        [35, 28, 36, 33, 33],
    )
    r.paragraphs(
        f"При выборе {percent(full.test_top[-1].fraction, 0)} именно из "
        f"отложенного списка точность исходного леса составила "
        f"{percent(full.test_top[-1].precision)}, полнота — "
        f"{percent(full.test_top[-1].recall)}. Это разные характеристики: "
        "первая показывает расход времени на ложные тревоги в отобранном "
        "списке, вторая — долю найденных пульсаров из всех известных."
    )


def control_checks(r: Layout, s: "Study") -> None:
    r.heading_page("5 Проверка масштаба, поворота осей и устойчивости", numbered=True)
    r.subheading("5.1 Первая компонента в двух шкалах")
    standard = next(
        a
        for a in s.anomalies
        if a.scores.family == "Расстояние PCA" and a.scores.dimension == 1
    )
    centered, rotated = s.controls
    r.paragraphs(
        f"Контроль выполнен на тех же {integer(len(s.y_test))} отложенных "
        f"кандидатах с {int(s.y_test.sum())} пульсарами. Оценка аномальности "
        "равна модулю первой координаты PCA. В одном варианте вычитали "
        "обучающее среднее, в другом дополнительно делили на обучающее "
        "стандартное отклонение. Результаты приведены в таблице 13.",
    )
    r.table(
        "Первая компонента и отбор пульсаров на отложенных строках",
        [
            "Подготовка",
            "Дисперсия",
            "Верхняя доля",
            "Пульсаров / отобрано",
            "Доля пульсаров",
            "Полнота",
        ],
        [
            (
                name,
                percent(study.full.explained_variance_ratio_[0]),
                percent(t.fraction, 0),
                f"{t.pulsars} / {t.selected}",
                percent(t.precision),
                percent(t.recall),
            )
            for name, study, result in (
                ("Центрирование", s.centered, centered),
                ("Стандартизация", s.standard, standard),
            )
            for t in result.test_top
        ],
        [34, 23, 23, 31, 28, 26],
    )
    dominant = int(np.argmax(np.abs(s.centered.full.components_[0])))
    r.paragraphs(
        f"Без стандартизации первую ось почти целиком задаёт "
        f"{FEATURES[dominant].lower()} ({FEATURE_CODES[dominant]}). "
        f"Она сохраняет {percent(s.centered.full.explained_variance_ratio_[0])} "
        f"дисперсии, но даёт {centered.test_top[0].pulsars} пульсаров среди "
        f"{centered.test_top[0].selected} первых записей и "
        f"{centered.test_top[1].pulsars} среди {centered.test_top[1].selected} "
        "при большем объёме отбора. Большой вклад в разброс здесь сочетается "
        "с плохим отбором редкого класса по этой оси.",
        f"После стандартизации в верхнем 1 % находятся "
        f"{standard.test_top[0].pulsars} пульсаров из "
        f"{standard.test_top[0].selected} отобранных. Полнота равна "
        f"{percent(standard.test_top[0].recall)} от всех известных пульсаров "
        "отложенной части. Высокая чистота короткого списка сама по себе "
        "не означает обнаружения всех пульсаров.",
    )
    r.page()
    r.subheading("5.2 Поворот осей без сокращения размерности")
    original = s.anomalies[0]
    r.paragraphs(
        "Лес изоляции сравнили на восьми стандартизованных признаках и "
        "на всех восьми координатах PCA. Строки, параметры деревьев и "
        "случайные состояния совпадают. Полное ортогональное преобразование "
        "сохраняет информацию и евклидовы расстояния. Результаты отбора "
        "приведены в таблице 14.",
    )
    r.table(
        "Лес изоляции до и после полного поворота осей",
        [
            "Представление",
            "Верхняя доля",
            "Пульсаров / отобрано",
            "Доля пульсаров",
            "Полнота",
        ],
        [
            (
                name,
                percent(t.fraction, 0),
                f"{t.pulsars} / {t.selected}",
                percent(t.precision),
                percent(t.recall),
            )
            for name, result in (
                ("Исходные признаки", original),
                ("Все восемь компонент", rotated),
            )
            for t in result.test_top
        ],
        [45, 26, 35, 31, 28],
    )
    r.paragraphs(
        f"В верхнем 1 % число пульсаров изменилось с "
        f"{original.test_top[0].pulsars} до {rotated.test_top[0].pulsars} "
        "без уменьшения числа координат. Лес строит разрезы вдоль выбранных "
        "осей, поэтому поворот меняет его работу. Ухудшение после перехода "
        "к двум, четырём или шести компонентам нельзя целиком объяснять "
        "потерей информации при отбрасывании остальных осей.",
    )
    r.page()
    r.subheading("5.3 Группы DBSCAN и повторяемость шума")
    best = [
        max(
            (
                p
                for p in s.clusters.candidates
                if p.method == "DBSCAN" and p.min_samples == m
            ),
            key=selection_score,
        )
        for m in DBSCAN_MIN_SAMPLES
    ]
    r.paragraphs(
        "Для DBSCAN отдельно оценены совпадение шумовых меток по Жаккару "
        "и ARI групп на общих точках, вошедших в группы в обоих повторах. "
        "ARI групп определён только при наличии минимум двух групп в обоих "
        "разбиениях на этих точках. В выборе параметров использовано среднее "
        "силуэта и ARI групп, умноженного на долю таких повторов, "
        "с вычитанием доли шума. Полный ARI с меткой шума приведён в "
        "таблицах 7 и 8 как дополнительная характеристика. Проверка "
        "чувствительности приведена в разделе 5.",
        "Для каждого min_samples в таблице 15 показан лучший радиус по "
        "неразмеченным данным. Совпадение меток шума и сохранение двух "
        "или более групп оцениваются раздельно. При отсутствии шума в обоих "
        "повторах его совпадение принято равным единице.",
    )
    r.table(
        "Чувствительность плотностного разбиения",
        [
            "min_samples",
            "ε",
            "Групп",
            "Шум",
            "ARI групп",
            "Повторов с группами",
            "Жаккар шума",
        ],
        [
            (
                p.min_samples,
                number(p.parameter),
                len(p.sizes),
                percent(p.noise),
                number(p.group_ari),
                f"{p.group_repeats} / {STABILITY_REPEATS}",
                number(p.noise_jaccard),
            )
            for p in best
        ],
        [24, 22, 18, 23, 24, 30, 24],
    )
    base_curve, _, _ = neighbor_radii(s.clusters.coordinates, 8)
    base_radius = float(np.quantile(base_curve, 0.95))
    base = min(
        (
            p
            for p in s.clusters.candidates
            if p.method == "DBSCAN" and p.min_samples == 8
        ),
        key=lambda p: abs(p.parameter - base_radius),
    )
    one_group = min(
        (
            p
            for p in s.clusters.candidates
            if p.method == "DBSCAN" and p.min_samples == 8 and len(p.sizes) == 1
        ),
        key=lambda p: p.parameter,
    )
    chosen = s.clusters.selected["DBSCAN"]
    r.paragraphs(
        f"При min_samples = 8 и ε = {number(one_group.parameter)} полный "
        f"ARI составляет {number(one_group.stability)}, хотя получена одна "
        "группа и шум. Такое значение не подтверждает наличие двух устойчивых "
        f"групп. При радиусе 95-го процентиля (ε = {number(base.parameter)}) "
        f"две группы на общих нешумовых точках сохранились в {base.group_repeats} "
        f"из {STABILITY_REPEATS} повторов. Шумом в этом разбиении помечены "
        f"{int(s.cluster_truth[base.labels == -1].sum())} из "
        f"{int(s.cluster_truth.sum())} пульсаров подвыборки.",
        f"В выбранном разбиении min_samples = {chosen.min_samples}, "
        f"ε = {number(chosen.parameter)} шумом помечены "
        f"{int(s.cluster_truth[chosen.labels == -1].sum())} пульсаров. "
        "Это кандидаты на дополнительную проверку, и их автоматическое "
        "исключение потеряло бы настоящие сигналы.",
    )


def conclusion(r: Layout, s: "Study") -> None:
    r.heading_page("ЗАКЛЮЧЕНИЕ")
    centered, rotated = s.controls
    distance = {
        a.scores.dimension: a
        for a in s.anomalies
        if a.scores.family == "Расстояние PCA"
    }
    forest = {
        a.scores.dimension: a.test_top[0]
        for a in s.anomalies
        if a.scores.family == "Лес изоляции"
    }
    raw = centered.test_top[0]
    scaled = distance[1].test_top[0]
    extended = distance[1].test_top[-1]
    original, two, four, six = (forest[k] for k in (8, 2, 4, 6))
    distance_two, distance_four, distance_six = (
        distance[k].test_top[0].pulsars for k in (2, 4, 6)
    )
    rotation = rotated.test_top[0]
    db = s.clusters.selected["DBSCAN"]
    other_thresholds = [m for m in DBSCAN_MIN_SAMPLES if m != db.min_samples]
    other_repeats = [
        max(
            (p for p in s.clusters.candidates if p.min_samples == threshold),
            key=selection_score,
        ).group_repeats
        for threshold in other_thresholds
    ]
    truth = s.cluster_truth
    excluded = int(truth[db.labels == -1].sum())
    km = s.clusters.selected["KMeans"]
    ward = s.clusters.selected["Уорд"]
    enriched = max(km.sizes, key=lambda label: truth[km.labels == label].mean())
    group = km.labels == enriched
    test_pulsars = int(s.y_test.sum())
    r.paragraphs(
        "На данных обзора HTRU2 первая главная компонента могла описывать "
        "большую часть разброса и при этом плохо выделять пульсары. Метод "
        f"главных компонент (PCA) проверили на {integer(len(s.y_test))} отложенных "
        f"записях. В {test_pulsars} из них были сигналы пульсаров. В каждом "
        f"варианте брали верхний {percent(raw.fraction, 0)} "
        f"списка — {raw.selected} записей с наибольшим отклонением от среднего "
        "вдоль первой компоненты. "
        "После одного вычитания средних она описывала "
        f"{percent(s.centered.full.explained_variance_ratio_[0])} разброса, "
        f"а в списке было {raw.pulsars} пульсаров. В общей шкале она описывала "
        f"{percent(s.standard.full.explained_variance_ratio_[0])} разброса, "
        f"а сигналы пульсаров были во всех {scaled.selected} отобранных записях. "
        f"Это {percent(scaled.recall)} всех пульсаров выборки.",
        "Для выделения пульсаров помогли сведения о форме усреднённого "
        "радиоимпульса и о том, как менялось отношение сигнал/шум при разных "
        "поправках на задержку радиоволн. Профиль импульса пульсаров обычно "
        "был более асимметричным. Значения у двух классов частично перекрывались.",
        f"Из первых {original.selected} записей лес изоляции (IsolationForest) нашёл "
        f"{original.pulsars} пульсара на восьми исходных показателях и "
        f"{two.pulsars}, {four.pulsars} и {six.pulsars} на двух, четырёх и шести "
        "компонентах соответственно. При проверке верхних 1 %, 5 % и 10 % списка "
        "лучше всего сработали исходные показатели, а среди сокращённых "
        "вариантов — две компоненты. Поворот осей с сохранением "
        f"всех восьми компонент уже снизил результат до {rotation.pulsars}. "
        "При сокращении до шести компонент число найденных пульсаров выросло "
        f"с {rotation.pulsars} до {six.pulsars} при "
        f"{percent(s.standard.full.explained_variance_ratio_[:6].sum())} "
        "сохранённого разброса. На тех же наборах из двух, четырёх и шести "
        "компонент отбор по отклонению от среднего дал соответственно "
        f"{distance_two}, {distance_four} и {distance_six} подтверждённых сигналов "
        f"пульсаров в списках из {original.selected} записей.",
        "Методы k-средних, Уорда и поиска плотных скоплений (DBSCAN) дали "
        f"{len(km.sizes)}, {len(ward.sizes)} и {len(db.sizes)} группы. Их границы "
        "зависели от шкалы. В одной группе k-средних доля пульсаров составила "
        f"{percent(truth[group].mean())}, а во всей подвыборке из "
        f"{integer(len(truth))} обучающих кандидатов — {percent(truth.mean())}. В "
        f"{db.group_repeats} из {STABILITY_REPEATS} пар подвыборок оба разбиения DBSCAN "
        "дали хотя бы две группы среди общих записей вне шума. При минимуме "
        f"{other_thresholds[0]} и {other_thresholds[1]} точек таких пар было "
        f"{other_repeats[0]} и {other_repeats[1]} соответственно. Вне групп "
        f"осталось {excluded} из {int(truth.sum())} пульсаров "
        "обучающей подвыборки.",
        "Модель с пятью факторами лучше других проверенных вариантов описала "
        "совместные изменения показателей на отложенных записях. Эти связи "
        "допускают разные физические объяснения. По двумерной проекции нельзя "
        "установить, соответствуют ли группы разным типам источников.",
        "Восемь показателей удалось свести к одному, полезному для первичного поиска. "
        f"При проверке первых {extended.selected} записей по этому показателю "
        f"нашли {extended.pulsars} из {test_pulsars} пульсаров ({percent(extended.recall)}). "
        "Долю сохранённого разброса и пользу для поиска оценивали отдельно. "
        "Для поиска сравнивали число найденных пульсаров при равном объёме проверки. "
        "Повторные наблюдения одного пульсара могли попасть "
        "в обе части данных. Качество поиска на новых источниках остаётся неизвестным.",
    )


REFERENCES = (
    (
        "Lyon R. HTRU2 [набор данных]. UCI Machine Learning Repository, 2015. "
        "DOI: 10.24432/C5DK6R.",
        "https://doi.org/10.24432/C5DK6R",
    ),
    (
        "Lyon R. J., Stappers B. W., Cooper S., Brooke J. M., Knowles J. D. "
        "Fifty years of pulsar candidate selection: from simple filters to a new "
        "principled real-time classification approach // MNRAS. 2016. "
        "Vol. 459, no. 1. P. 1104–1123. DOI: 10.1093/mnras/stw656.",
        "https://doi.org/10.1093/mnras/stw656",
    ),
    (
        "NIST/SEMATECH e-Handbook of Statistical Methods. Box Plot, § 1.3.3.7.",
        "https://www.itl.nist.gov/div898/handbook/eda/section3/eda337.htm",
    ),
    (
        "Документация scikit-learn 1.8. Разложение сигналов на компоненты.",
        "https://scikit-learn.org/1.8/modules/decomposition.html",
    ),
    (
        "Документация scikit-learn 1.8. Кластеризация.",
        "https://scikit-learn.org/1.8/modules/clustering.html",
    ),
    (
        "Liu F. T., Ting K. M., Zhou Z.-H. Isolation Forest // IEEE International "
        "Conference on Data Mining. 2008. P. 413–422. DOI: 10.1109/ICDM.2008.17.",
        "https://doi.org/10.1109/ICDM.2008.17",
    ),
    (
        "Документация scikit-learn 1.8. Обнаружение новизны и выбросов.",
        "https://scikit-learn.org/1.8/modules/outlier_detection.html",
    ),
)


def front_matter(r: Layout, s: "Study", author: str, pages: int) -> None:
    r.story.append(Paragraph("Машинное обучение в механике", r.center))
    r.story.append(Spacer(1, 65 * mm))
    r.story.append(Paragraph("ДОМАШНЕЕ ЗАДАНИЕ", r.structural))
    r.story.append(Spacer(1, 10 * mm))
    r.story.append(Paragraph(TITLE, r.structural))
    r.story.append(Spacer(1, 10 * mm))
    r.story.append(Paragraph("Снижение размерности и кластеризация", r.center))
    r.story.append(Spacer(1, 26 * mm))
    if author:
        r.story.append(Paragraph(f"Выполнил {escape(author)}", r.center))
    r.story.append(Spacer(1, 24 * mm))
    r.story.append(Paragraph("2026", r.center))

    r.page()
    r.story.append(Paragraph("РЕФЕРАТ", r.structural))
    r.story.append(
        Paragraph(
            f"Страниц — {pages}, рисунков — 9, таблиц — 15, "
            f"источников — {len(REFERENCES)}.",
            r.plain,
        )
    )
    r.story.append(
        Paragraph(
            "ПУЛЬСАРЫ, РАДИОСИГНАЛЫ, РАДИОПОМЕХИ, ГЛАВНЫЕ КОМПОНЕНТЫ, "
            "ПОИСК НЕОБЫЧНЫХ СИГНАЛОВ",
            r.plain,
        )
    )
    r.paragraphs(
        "В домашнем задании проверили, можно ли упростить описание радиосигналов "
        "и по-прежнему выделять редкие сигналы пульсаров. Восемь характеристик "
        "сигнала заменяли меньшим числом показателей — главными компонентами. "
        "Первая компонента описывает самое заметное различие между записями. "
        "Результат проверяли на заранее отложенных записях.",
        "Первая компонента сохраняла большую часть общего разброса, "
        "но при одной подготовке данных почти не выделяла пульсары среди "
        "наиболее необычных записей. Приведение характеристик к общей шкале "
        "существенно улучшило отбор. Отдельная проверка показала, что "
        "качество поиска зависит и от направления осей даже без сокращения "
        "числа показателей. Проверены другие записи того же обзора. "
        "Перенос результата на новые источники остаётся непроверенным.",
    )
    r.page()
    r.story.append(Paragraph("СОДЕРЖАНИЕ", r.structural))
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "TOC", parent=r.plain, leftIndent=0, spaceBefore=6, spaceAfter=4
        ),
        ParagraphStyle("TOCSub", parent=r.plain, leftIndent=5 * mm, spaceAfter=1),
    ]
    toc.dotsMinLevel = 0
    r.story.append(toc)
    r.heading_page("ПЕРЕЧЕНЬ СОКРАЩЕНИЙ И ОБОЗНАЧЕНИЙ")
    r.paragraphs("В домашнем задании используются следующие сокращения и обозначения.")
    terms = (
        ("С/Ш", "отношение сигнал/шум"),
        ("AP", "средняя точность ранжирования"),
        ("ARI", "скорректированный индекс Рэнда"),
        (
            "DBSCAN",
            "кластеризация с пространственным выделением плотных областей и шума",
        ),
        ("HTRU2", "набор кандидатов из обзора High Time Resolution Universe"),
        ("PC1, PC2", "первая и вторая главные компоненты"),
        ("PCA", "метод главных компонент"),
        ("ROC", "кривая полноты в зависимости от доли ложных тревог"),
        ("ROC AUC", "площадь под ROC-кривой"),
        ("ε", "радиус окрестности в DBSCAN"),
    )
    for symbol, definition in terms:
        r.story.append(Paragraph(f"{symbol} – {definition}", r.plain))


def page_number(canvas: object, doc: Document) -> None:
    if doc.page > 1:
        canvas.setFont("ReportSerif", 12)
        canvas.drawCentredString(A4[0] / 2, 11 * mm, str(doc.page))


def assemble_report(path: Path, figures: Path, study: "Study", author: str) -> None:
    register_fonts()
    page_count = 0
    temporary = path.with_suffix(".tmp")
    for _ in range(3):
        layout = Layout(figures)
        front_matter(layout, study, author, page_count)
        introduction(layout, study)
        reduction(layout, study)
        clustering(layout, study)
        anomaly(layout, study)
        control_checks(layout, study)
        conclusion(layout, study)
        layout.heading_page("СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
        for i, (description, link) in enumerate(REFERENCES, 1):
            layout.paragraphs(
                f'{i}. {escape(description)} <link href="{link}">{link}</link>'
            )
        if (layout.figures, layout.tables) != (9, 15):
            raise ValueError("Проверьте число рисунков и таблиц в реферате.")
        doc = Document(
            str(temporary),
            pagesize=A4,
            leftMargin=30 * mm,
            rightMargin=15 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
            title=TITLE,
            author=author,
            pageCompression=1,
            invariant=1,
        )
        frame = Frame(
            30 * mm,
            20 * mm,
            WIDTH,
            A4[1] - 40 * mm,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        doc.addPageTemplates(PageTemplate(id="A4", frames=[frame], onPage=page_number))
        doc.multiBuild(layout.story)
        if doc.page == page_count:
            temporary.replace(path)
            return
        page_count = doc.page
    raise RuntimeError("Число страниц отчёта не стабилизировалось.")
