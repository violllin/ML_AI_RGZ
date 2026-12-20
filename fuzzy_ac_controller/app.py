from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

from PyQt5.QtCore import Qt, QSignalBlocker, QLocale
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fuzzy_engine import FuzzyACController, run_experiments


APP_DIR = Path(__file__).resolve().parent

COLORS = {

    "navy": "#35204F", "navy_2": "#4B2D6D",
    "blue": "#7042A5", "blue_soft": "#EEE8F7",
    "teal": "#8054B5", "teal_soft": "#F3EFF9",
    "purple": "#7042A5", "orange": "#E6B83F",
    "pink": "#7042A5", "green": "#7652A5", "red": "#B75B89",
    "text": "#30263B", "muted": "#777080", "border": "#E5E0EB",
    "surface": "#FFFFFF", "canvas": "#FFFFFF",
}

TERM_COLORS = [
    "#4B2678", "#168AAD", "#2A9D68", "#E3A12F", "#D65A68", "#7966B2", "#8C9A45",
]

TEMPERATURE_TERM_COLORS = {
    "Холодно": "#4385C5",
    "Прохладно": "#1BA6A6",
    "Комфортно": "#36A269",
    "Тепло": "#E5A23A",
    "Жарко": "#D85D68",
}

HUMIDITY_TERM_COLORS = {
    "Сухо": "#7561B5",
    "Пониженная": "#4385C5",
    "Нормальная": "#36A269",
    "Влажно": "#E5A23A",
    "Очень влажно": "#D85D68",
}

OUTPUT_TERM_COLORS = {
    "Выкл.": "#7561B5",
    "Очень низкая": "#4385C5",
    "Низкая": "#1BA6A6",
    "Средняя": "#36A269",
    "Высокая": "#E5A23A",
    "Очень высокая": "#E2763C",
    "Максимальная": "#D85D68",
}

PAGE_META = {
    "controller": ("Контроллер", ""),
    "graphs": ("Графики", ""),
    "membership": ("Функции принадлежности", "Типы функций принадлежности и параметры лингвистических термов."),
    "rules": ("База нечетких правил", ""),
    "experiments": ("Эксперименты", ""),
    "analysis_data": (
        "Анализ данных",
        "Оценка адекватности по контрольным сценариям и чувствительности к небольшим изменениям входных данных.",
    ),
}


def fmt(value: float, digits: int = 1) -> str:
    """Форматировать число для русскоязычного интерфейса без лишних знаков."""
    return f"{value:.{digits}f}".replace(".", ",")


def make_card(title: str | None = None, subtitle: str | None = None, *, object_name: str = "Card") -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName(object_name)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)
    if title:
        title_label = QLabel(title)
        title_label.setObjectName("CardTitle")
        layout.addWidget(title_label)
    if subtitle:
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("CardSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)
    return card, layout


def make_section_title(title: str, hint: str = "") -> QWidget:
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    title_label = QLabel(title)
    title_label.setObjectName("SectionTitle")
    layout.addWidget(title_label)
    layout.addStretch(1)
    if hint:
        hint_label = QLabel(hint)
        hint_label.setObjectName("MutedText")
        layout.addWidget(hint_label)
    return widget


def make_figure_canvas(figsize: tuple[float, float] = (4.4, 2.7)) -> tuple[Figure, FigureCanvas]:
    fig = Figure(figsize=figsize, dpi=100, facecolor="#FFFFFF", tight_layout=True)
    canvas = FigureCanvas(fig)
    canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    canvas.setMinimumHeight(225)
    return fig, canvas


class FiredRuleDelegate(QStyledItemDelegate):

    def paint(self, painter, option, index) -> None:
        alpha = index.data(Qt.UserRole)
        if alpha is not None and float(alpha) > 0:
            painter.save()
            rect = option.rect
            painter.fillRect(rect, QColor("#F8D3E8"))
            painter.setPen(QColor(COLORS["navy"]))
            font = QFont(option.font)
            font.setBold(True)
            painter.setFont(font)
            text = str(index.data(Qt.DisplayRole) or "")
            painter.drawText(rect, Qt.AlignCenter, text)
            painter.restore()
        else:
            super().paint(painter, option, index)


class ClimaLogicApp(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Система нечеткого управления кондиционером")
        self.resize(1480, 940)
        self.setMinimumSize(1180, 780)

        self.controller = FuzzyACController(output_step=0.1)
        self.temperature = 28.0
        self.humidity = 60
        self.current_result = self.controller.evaluate(self.temperature, self.humidity)
        self.surface_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.experiment_rows: list[dict[str, Any]] = []
        self.active_page = "controller"
        self.nav_buttons: dict[str, QPushButton] = {}
        self.pages: dict[str, QWidget] = {}

        self._build_ui()
        self._update_all()
        self.show_page("controller")

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(292)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(14, 18, 14, 18)
        side.setSpacing(8)

        side.addSpacing(4)
        nav_items = [
            ("controller", "⌂", "Контроллер"),
            ("graphs", "▥", "Графики"),
            ("membership", "∿", "Функции принадлежности"),
            ("rules", "▦", "База правил"),
            ("experiments", "▤", "Эксперименты"),
            ("analysis_data", "▧", "Анализ данных"),
        ]
        for key, glyph, title in nav_items:
            btn = QPushButton(f"{glyph}    {title}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(52)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setToolTip(title)
            btn.clicked.connect(lambda checked=False, page=key: self.show_page(page))
            side.addWidget(btn)
            self.nav_buttons[key] = btn

        side.addStretch(1)

        status_card = QFrame()
        status_card.setObjectName("SidebarStatus")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(14, 13, 14, 13)
        status_layout.setSpacing(4)
        status_caption = QLabel("ТЕКУЩЕЕ СОСТОЯНИЕ")
        status_caption.setObjectName("SidebarStatusCaption")
        self.sidebar_temp = QLabel("28,0 °C")
        self.sidebar_temp.setObjectName("SidebarStatusValue")
        self.sidebar_hum = QLabel("Влажность 60 %")
        self.sidebar_hum.setObjectName("SidebarStatusText")
        self.sidebar_power = QLabel("Охлаждение  —")
        self.sidebar_power.setObjectName("SidebarStatusAccent")
        status_layout.addWidget(status_caption)
        status_layout.addSpacing(4)
        status_layout.addWidget(self.sidebar_temp)
        status_layout.addWidget(self.sidebar_hum)
        status_layout.addWidget(self.sidebar_power)
        side.addWidget(status_card)
        root_layout.addWidget(self.sidebar)

        content = QWidget()
        content.setObjectName("ContentArea")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(30, 24, 30, 24)
        content_layout.setSpacing(16)

        header = QWidget()
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 10)
        header_layout.setSpacing(4)
        self.page_title = QLabel("Контроллер")
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel(PAGE_META["controller"][1])
        self.page_subtitle.setObjectName("PageSubtitle")
        self.page_subtitle.setWordWrap(True)
        self.page_subtitle.setVisible(bool(PAGE_META["controller"][1]))
        header_layout.addWidget(self.page_title)
        header_layout.addWidget(self.page_subtitle)
        content_layout.addWidget(header)

        self.stack = QStackedWidget()
        self.stack.setObjectName("PageStack")
        content_layout.addWidget(self.stack, 1)
        root_layout.addWidget(content, 1)

        self._build_controller_page()
        self._build_graphs_page()
        self._build_membership_page()
        self._build_rules_page()
        self._build_experiments_page()
        self._build_analysis_data_page()

    def _wrap_page(self, key: str) -> tuple[QWidget, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setObjectName("PageScroll")
        page = QWidget()
        page.setObjectName("PageContent")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 8, 10)
        layout.setSpacing(16)
        scroll.setWidget(page)
        self.stack.addWidget(scroll)
        self.pages[key] = scroll
        return page, layout

    def show_page(self, key: str) -> None:
        if key not in self.pages:
            return
        self.active_page = key
        self.stack.setCurrentWidget(self.pages[key])
        for name, button in self.nav_buttons.items():
            button.setChecked(name == key)
        title, subtitle = PAGE_META[key]
        self.page_title.setText(title)
        self.page_subtitle.setText(subtitle)
        self.page_subtitle.setVisible(bool(subtitle))
        if key == "graphs":
            self._draw_graphs_page()
        elif key == "rules":
            self._refresh_rules_page()

    def _build_controller_page(self) -> None:
        page, layout = self._wrap_page("controller")
        input_row = QHBoxLayout()
        input_row.setSpacing(14)

        temp_card, temp_layout = make_card(
            "Температура в помещении", "Входная лингвистическая переменная T"
        )
        temp_value_row = QHBoxLayout()
        self.temp_value = QLabel("28,0 °C")
        self.temp_value.setObjectName("MetricValue")
        self.temp_value.setStyleSheet("color: #7042A5;")
        temp_value_row.addWidget(self.temp_value)
        temp_value_row.addStretch(1)
        temp_range = QLabel("16–35 °C")
        temp_range.setObjectName("MutedText")
        temp_value_row.addWidget(temp_range, alignment=Qt.AlignBottom)
        temp_layout.addLayout(temp_value_row)

        self.temp_slider = QSlider(Qt.Horizontal)
        self.temp_slider.setObjectName("TemperatureSlider")
        self.temp_slider.setRange(32, 70)
        self.temp_slider.setValue(56)
        self.temp_slider.setSingleStep(1)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setObjectName("ValueSpinBox")
        self.temp_spin.setRange(16.0, 35.0)
        self.temp_spin.setDecimals(1)
        self.temp_spin.setSingleStep(0.5)
        self.temp_spin.setSuffix(" °C")
        self.temp_spin.setValue(self.temperature)
        self.temp_spin.setKeyboardTracking(False)
        self.temp_spin.setLocale(QLocale(QLocale.Russian, QLocale.Russia))
        self.temp_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.temp_spin.setAlignment(Qt.AlignCenter)
        temp_controls = QHBoxLayout()
        temp_controls.addWidget(self.temp_slider, 1)
        temp_controls.addWidget(self.temp_spin)
        temp_layout.addLayout(temp_controls)
        input_row.addWidget(temp_card, 1)

        hum_card, hum_layout = make_card(
            "Относительная влажность", "Входная лингвистическая переменная H"
        )
        hum_value_row = QHBoxLayout()
        self.hum_value = QLabel("60 %")
        self.hum_value.setObjectName("MetricValue")
        self.hum_value.setStyleSheet("color: #8054B5;")
        hum_value_row.addWidget(self.hum_value)
        hum_value_row.addStretch(1)
        hum_range = QLabel("20–90 %")
        hum_range.setObjectName("MutedText")
        hum_value_row.addWidget(hum_range, alignment=Qt.AlignBottom)
        hum_layout.addLayout(hum_value_row)

        self.hum_slider = QSlider(Qt.Horizontal)
        self.hum_slider.setObjectName("HumiditySlider")
        self.hum_slider.setRange(20, 90)
        self.hum_slider.setValue(60)
        self.hum_spin = QSpinBox()
        self.hum_spin.setObjectName("ValueSpinBox")
        self.hum_spin.setRange(20, 90)
        self.hum_spin.setSingleStep(1)
        self.hum_spin.setSuffix(" %")
        self.hum_spin.setValue(self.humidity)
        self.hum_spin.setKeyboardTracking(False)
        self.hum_spin.setLocale(QLocale(QLocale.Russian, QLocale.Russia))
        self.hum_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.hum_spin.setAlignment(Qt.AlignCenter)
        hum_controls = QHBoxLayout()
        hum_controls.addWidget(self.hum_slider, 1)
        hum_controls.addWidget(self.hum_spin)
        hum_layout.addLayout(hum_controls)
        input_row.addWidget(hum_card, 1)

        result_card, result_layout = make_card(
            "Мощность охлаждения", "Результат нечеткого вывода Мамдани",
            object_name="ResultCard",
        )
        self.power_value = QLabel("— %")
        self.power_value.setObjectName("ResultValue")
        result_layout.addWidget(self.power_value)
        self.power_bar = QProgressBar()
        self.power_bar.setObjectName("PowerProgress")
        self.power_bar.setRange(0, 100)
        self.power_bar.setValue(0)
        self.power_bar.setTextVisible(False)
        result_layout.addWidget(self.power_bar)
        self.active_rules_value = QLabel("Активировано правил: 0")
        self.active_rules_value.setObjectName("ResultCaption")
        result_layout.addWidget(self.active_rules_value)
        input_row.addWidget(result_card, 1)
        layout.addLayout(input_row)

        rules_card, rules_layout = make_card(
            "Применённые правила",
            "Правила, активированные при выбранных температуре и влажности. Сила активации α находится в диапазоне от 0 до 1.",
        )
        self.controller_fired_table = QTableWidget(0, 2)
        self.controller_fired_table.setObjectName("DataTable")
        self.controller_fired_table.setHorizontalHeaderLabels(
            ["Нечёткое правило ЕСЛИ–ТО", "Активация α"]
        )
        self.controller_fired_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.controller_fired_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.controller_fired_table.verticalHeader().setVisible(False)
        self.controller_fired_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.controller_fired_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.controller_fired_table.setAlternatingRowColors(True)
        self.controller_fired_table.setMinimumHeight(220)
        rules_layout.addWidget(self.controller_fired_table)
        layout.addWidget(rules_card, 1)
        layout.addStretch(1)

        self.temp_slider.valueChanged.connect(self._on_temp_slider)
        self.temp_spin.valueChanged.connect(self._on_temp_spin)
        self.hum_slider.valueChanged.connect(self._on_hum_slider)
        self.hum_spin.valueChanged.connect(self._on_hum_spin)

    def _build_graphs_page(self) -> None:
        page, layout = self._wrap_page("graphs")

        grid = QGridLayout()
        grid.setSpacing(14)
        self.graph_temp_fig, self.graph_temp_canvas = make_figure_canvas((5.8, 3.2))
        self.graph_hum_fig, self.graph_hum_canvas = make_figure_canvas((5.8, 3.2))
        self.graph_inference_fig, self.graph_inference_canvas = make_figure_canvas((5.8, 3.4))
        self.graph_aggregated_fig, self.graph_aggregated_canvas = make_figure_canvas((5.8, 3.4))
        self.graph_output_fuzz_fig, self.graph_output_fuzz_canvas = make_figure_canvas((5.8, 3.4))

        for title, canvas, row, col in [
            ("Фаззификация температуры", self.graph_temp_canvas, 0, 0),
            ("Фаззификация влажности", self.graph_hum_canvas, 0, 1),
            ("Фаззи-вывод: функции заключений после импликации", self.graph_inference_canvas, 1, 0),
            ("Агрегированная выходная функция", self.graph_aggregated_canvas, 1, 1),
            ("Фаззификация мощности — функции принадлежности выходных термов", self.graph_output_fuzz_canvas, 2, 0),
        ]:
            card, card_layout = make_card(title)
            canvas.setMinimumHeight(310 if row == 2 else 300)
            card_layout.addWidget(canvas, 1)

            if row == 2:
                grid.addWidget(card, row, col, 1, 2)
            else:
                grid.addWidget(card, row, col)
        layout.addLayout(grid)

        surface_card, surface_layout = make_card("Поверхность управления")
        self.surface_point_label = QLabel("T = 28,0 °C     H = 60 %     P = — %")
        self.surface_point_label.setObjectName("SurfacePoint")
        surface_layout.addWidget(self.surface_point_label)
        self.surface_fig, self.surface_canvas = make_figure_canvas((12.0, 5.6))
        self.surface_canvas.setMinimumHeight(480)
        surface_layout.addWidget(self.surface_canvas, 1)
        layout.addWidget(surface_card)
        layout.addStretch(1)

    def _build_membership_page(self) -> None:
        page, layout = self._wrap_page("membership")

        table_card, table_layout = make_card("Параметры функций принадлежности")
        self.membership_table = QTableWidget(0, 4)
        self.membership_table.setObjectName("DataTable")
        self.membership_table.setHorizontalHeaderLabels(
            ["Переменная", "Лингвистический терм", "Тип функции", "Параметры"]
        )
        self.membership_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.membership_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.membership_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.membership_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.membership_table.verticalHeader().setVisible(False)
        self.membership_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.membership_table.setAlternatingRowColors(True)
        self.membership_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.membership_table.setMinimumHeight(560)
        table_layout.addWidget(self.membership_table)
        layout.addWidget(table_card)
        self._fill_membership_table()
        layout.addStretch(1)

    def _fill_membership_table(self) -> None:
        groups = [
            ("Температура, °C", self.controller.TEMPERATURE_TERMS),
            ("Влажность, %", self.controller.HUMIDITY_TERMS),
            ("Мощность охлаждения, %", self.controller.OUTPUT_TERMS),
        ]
        rows = []
        for variable, terms in groups:
            for term_name, function in terms.items():
                params = "; ".join(fmt(value, 1) for value in function.parameters)
                kind = "Треугольная" if function.kind == "triangle" else "Трапециевидная"
                rows.append((variable, term_name, kind, params))
        self.membership_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if col in (0, 1) else Qt.AlignCenter))
                self.membership_table.setItem(row, col, item)
            self.membership_table.setRowHeight(row, 30)


    def _build_rules_page(self) -> None:
        page, layout = self._wrap_page("rules")

        fired_card, fired_layout = make_card("Полная база правил ЕСЛИ–ТО", "Каждая строка — отдельное правило. Для текущих условий показана степень активации α; ноль означает, что правило сейчас не сработало.")
        self.fired_table = QTableWidget(0, 5)
        self.fired_table.setObjectName("DataTable")
        self.fired_table.setHorizontalHeaderLabels(["№", "ЕСЛИ температура", "И влажность", "ТО мощность", "Активация α"])
        self.fired_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.fired_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.fired_table.setAlternatingRowColors(True)
        self.fired_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.fired_table.setShowGrid(False)
        self.fired_table.setFixedHeight(840)
        self.fired_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.fired_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.fired_table.setItemDelegate(FiredRuleDelegate(self.fired_table))
        fired_layout.addWidget(self.fired_table)
        layout.addWidget(fired_card)
        layout.addStretch(1)


    def _build_experiments_page(self) -> None:
        page, layout = self._wrap_page("experiments")

        actions = QHBoxLayout()
        self.run_experiments_button = QPushButton("▶  Запустить эксперименты")
        self.run_experiments_button.setObjectName("PrimaryButton")
        self.export_button = QPushButton("⇩  Экспорт CSV")
        self.export_button.setObjectName("SecondaryButton")
        self.experiment_status = QLabel("Эксперименты еще не запускались")
        self.experiment_status.setObjectName("MutedText")
        actions.addWidget(self.run_experiments_button)
        actions.addWidget(self.export_button)
        actions.addStretch(1)
        actions.addWidget(self.experiment_status)
        layout.addLayout(actions)

        table_card, table_layout = make_card("Результаты тестовых сценариев")
        self.experiment_table = QTableWidget(0, 6)
        self.experiment_table.setObjectName("DataTable")
        self.experiment_table.setHorizontalHeaderLabels(["Сценарий", "T, °C", "H, %", "Мощность, %", "Выходной терм", "Ожидаемая оценка"])
        self.experiment_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.experiment_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        for col in range(1, 5):
            self.experiment_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.experiment_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.experiment_table.setAlternatingRowColors(True)
        self.experiment_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.experiment_table.setMinimumHeight(360)
        table_layout.addWidget(self.experiment_table)
        layout.addWidget(table_card)

        checks_card, checks_layout = make_card("Автоматические проверки модели")
        self.checks_summary = QLabel("Проверки появятся после запуска экспериментов.")
        self.checks_summary.setObjectName("ChecksSummary")
        checks_layout.addWidget(self.checks_summary)
        self.checks_list = QLabel("")
        self.checks_list.setObjectName("MutedText")
        self.checks_list.setWordWrap(True)
        checks_layout.addWidget(self.checks_list)
        layout.addWidget(checks_card)
        layout.addStretch(1)

        self.run_experiments_button.clicked.connect(self._load_experiments)
        self.export_button.clicked.connect(self._export_experiments)


    def _build_analysis_data_page(self) -> None:
        """Одна кнопка запускает анализ адекватности и локальной устойчивости."""
        page, layout = self._wrap_page("analysis_data")

        intro_card, intro_layout = make_card("Проверка модели")
        action_row = QHBoxLayout()
        self.run_analysis_button = QPushButton("▶  Выполнить анализ")
        self.run_analysis_button.setObjectName("PrimaryButton")
        self.analysis_status = QLabel("Анализ ещё не выполнялся")
        self.analysis_status.setObjectName("MutedText")
        action_row.addWidget(self.run_analysis_button)
        action_row.addStretch(1)
        action_row.addWidget(self.analysis_status)
        intro_layout.addLayout(action_row)
        layout.addWidget(intro_card)

        table_card, table_layout = make_card("Таблица результатов анализа")
        self.analysis_data_table = QTableWidget(0, 9)
        self.analysis_data_table.setObjectName("DataTable")
        self.analysis_data_table.setHorizontalHeaderLabels([
            "Сценарий", "Температура\n°C", "Влажность\n%", "Терм влажности\n/ μ(H)",
            "Исходная\nмощность P, %", "Среднее |ΔP| при\nΔT ±0,5 °C, п.п.",
            "Среднее |ΔP| при\nΔH ±1 п.п.", "Ожидаемое поведение", "Адекватность",
        ])
        header = self.analysis_data_table.horizontalHeader()
        # Таблица шире рабочей области окна, поэтому столбцы не сжимаются
        # друг в друга: пользователь прокручивает её по горизонтали.
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(78)
        header.setDefaultAlignment(Qt.AlignCenter)
        header.setSectionsMovable(False)
        for col, width in enumerate((105, 105, 95, 165, 115, 175, 175, 255, 120)):
            self.analysis_data_table.setColumnWidth(col, width)
        header.setMinimumHeight(66)
        header.setMaximumHeight(92)
        self.analysis_data_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.analysis_data_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.analysis_data_table.setWordWrap(True)
        self.analysis_data_table.setTextElideMode(Qt.ElideNone)
        self.analysis_data_table.verticalHeader().setVisible(False)
        self.analysis_data_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.analysis_data_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.analysis_data_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.analysis_data_table.setAlternatingRowColors(True)
        self.analysis_data_table.setShowGrid(False)
        self.analysis_data_table.setMinimumHeight(430)
        self.analysis_data_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        table_layout.addWidget(self.analysis_data_table)
        layout.addWidget(table_card, 1)

        metrics_card, metrics_layout = make_card(
            "Анализ устойчивости к возмущениям входов",
            "Среднее значение мощности, минимум и максимум рассчитываются по всей "
            "области входов на сетке 41 × 41. Среднее |ΔP| показывает среднее "
            "абсолютное изменение мощности при малых возмущениях каждого входа.",
        )
        self.analysis_metrics = QLabel(
            "Нажмите «Выполнить анализ», чтобы рассчитать показатели."
        )
        self.analysis_metrics.setObjectName("ChecksSummary")
        self.analysis_metrics.setWordWrap(True)
        metrics_layout.addWidget(self.analysis_metrics)
        self.analysis_details = QLabel("")
        self.analysis_details.setObjectName("MutedText")
        self.analysis_details.setWordWrap(True)
        metrics_layout.addWidget(self.analysis_details)
        layout.addWidget(metrics_card)

        self.run_analysis_button.clicked.connect(self._run_data_analysis)

    @staticmethod
    def _expected_terms_for_scenario(expected: str) -> set[str]:
        """Допустимые лингвистические термы для экспертной оценки сценария."""
        text = expected.lower()
        if "максимальн" in text:
            return {"Очень высокая", "Максимальная"}
        if "высокая" in text and "средняя" in text:
            return {"Средняя", "Высокая", "Очень высокая"}
        if "высокая" in text:
            return {"Высокая", "Очень высокая", "Максимальная"}
        if "слабое / умеренное" in text:
            return {"Очень низкая", "Низкая", "Средняя"}
        if "низкая мощность" in text:
            return {"Очень низкая", "Низкая"}
        if "минимальн" in text or "выключ" in text or "минимум" in text:
            return {"Выкл.", "Очень низкая"}
        return set(FuzzyACController.OUTPUT_TERMS)

    def _run_data_analysis(self) -> None:
        """Рассчитать адекватность и чувствительность к малым возмущениям."""
        model = self.controller
        scenario_rows = run_experiments(model)
        self.analysis_data_table.setRowCount(len(scenario_rows))

        passed = 0
        all_temp_changes: list[float] = []
        all_humidity_changes: list[float] = []
        max_temp_change = 0.0
        max_humidity_change = 0.0

        t_min, t_max = model.TEMPERATURE_RANGE
        h_min, h_max = model.HUMIDITY_RANGE
        delta_t = 0.5
        delta_h = 1.0

        for row_index, row in enumerate(scenario_rows):
            temperature = float(row["temperature"])
            humidity = float(row["humidity"])
            result = model.evaluate(temperature, humidity)
            dominant_humidity_term = max(
                result.humidity_memberships,
                key=result.humidity_memberships.get,
            )
            dominant_degree = float(result.humidity_memberships[dominant_humidity_term])
            expected_terms = self._expected_terms_for_scenario(str(row["expected"]))
            is_adequate = result.output_term in expected_terms
            passed += int(is_adequate)
            base_power = float(result.cooling_power)

            # Используются только допустимые возмущения: за границы диапазона
            # входы не выходят, а усечённые до нулевого шага значения не усредняются.
            temp_neighbors = []
            if temperature - delta_t >= t_min:
                temp_neighbors.append(temperature - delta_t)
            if temperature + delta_t <= t_max:
                temp_neighbors.append(temperature + delta_t)
            humidity_neighbors = []
            if humidity - delta_h >= h_min:
                humidity_neighbors.append(humidity - delta_h)
            if humidity + delta_h <= h_max:
                humidity_neighbors.append(humidity + delta_h)

            temp_changes = [
                abs(float(model.evaluate(value, humidity).cooling_power) - base_power)
                for value in temp_neighbors
            ]
            humidity_changes = [
                abs(float(model.evaluate(temperature, value).cooling_power) - base_power)
                for value in humidity_neighbors
            ]
            all_temp_changes.extend(temp_changes)
            all_humidity_changes.extend(humidity_changes)
            if temp_changes:
                max_temp_change = max(max_temp_change, max(temp_changes))
            if humidity_changes:
                max_humidity_change = max(max_humidity_change, max(humidity_changes))

            mean_temp_change = float(np.mean(temp_changes)) if temp_changes else 0.0
            mean_humidity_change = float(np.mean(humidity_changes)) if humidity_changes else 0.0
            values = [
                f"{row_index + 1}. {row['scenario']}",
                fmt(temperature, 1),
                fmt(humidity, 1),
                f"{dominant_humidity_term} ({fmt(dominant_degree, 2)})",
                fmt(base_power, 2),
                fmt(mean_temp_change, 2),
                fmt(mean_humidity_change, 2),
                str(row["expected"]),
                "Соответствует" if is_adequate else "Проверить",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(
                    Qt.AlignCenter if col in (1, 2, 3, 4, 5, 6, 8)
                    else Qt.AlignLeft | Qt.AlignVCenter
                )
                item.setToolTip(value)
                if col == 8:
                    item.setFont(QFont("Segoe UI", 9, QFont.Bold))
                    item.setForeground(QColor("#2A8A5B" if is_adequate else "#B75B3D"))
                self.analysis_data_table.setItem(row_index, col, item)
        # Высота строк подстраивается под переносы длинных текстов.
        self.analysis_data_table.resizeRowsToContents()
        for row_index in range(len(scenario_rows)):
            self.analysis_data_table.setRowHeight(
                row_index, max(48, self.analysis_data_table.rowHeight(row_index))
            )

        # Статистики поверхности управления по всей области входов.
        _, _, power_grid = model.calculate_surface(41, 41)
        all_bounded = bool(np.all((power_grid >= 0.0) & (power_grid <= 100.0)))
        min_power = float(np.min(power_grid))
        max_power = float(np.max(power_grid))
        mean_power = float(np.mean(power_grid))

        # Контроль монотонного отклика на двух репрезентативных срезах.
        temp_slice = [model.evaluate(t, 60).cooling_power for t in np.linspace(t_min, t_max, 30)]
        humidity_slice = [model.evaluate(30, h).cooling_power for h in np.linspace(h_min, h_max, 30)]
        temp_trend_ok = all(a <= b + 0.05 for a, b in zip(temp_slice, temp_slice[1:]))
        humidity_trend_ok = all(a <= b + 0.05 for a, b in zip(humidity_slice, humidity_slice[1:]))

        mean_temp_change = float(np.mean(all_temp_changes)) if all_temp_changes else 0.0
        mean_humidity_change = float(np.mean(all_humidity_changes)) if all_humidity_changes else 0.0
        self.analysis_status.setText("Анализ выполнен")
        self.analysis_metrics.setText(
            f"Адекватность: {passed} из {len(scenario_rows)} сценариев соответствуют "
            f"ожидаемым экспертным оценкам.\n"
            f"Мощность на всей области входов: минимум {fmt(min_power, 2)} %, "
            f"среднее {fmt(mean_power, 2)} %, максимум {fmt(max_power, 2)} %.\n"
            f"Проверка диапазона 0–100 %: "
            f"{'пройдена' if all_bounded else 'обнаружен выход за диапазон'}."
        )
        self.analysis_details.setText(
            f"Среднее абсолютное изменение мощности по допустимым возмущениям: "
            f"при T ± 0,5 °C — {fmt(mean_temp_change, 2)} п.п. "
            f"(максимум {fmt(max_temp_change, 2)} п.п.); "
            f"при H ± 1 п.п. — {fmt(mean_humidity_change, 2)} п.п. "
            f"(максимум {fmt(max_humidity_change, 2)} п.п.).\n"
            f"Рост мощности при повышении температуры (H = 60 %): "
            f"{'соблюдается' if temp_trend_ok else 'есть локальные отклонения'}; "
            f"при повышении влажности (T = 30 °C): "
            f"{'соблюдается' if humidity_trend_ok else 'есть локальные отклонения'}."
        )


    def _on_temp_slider(self, raw: int) -> None:
        value = raw / 2.0
        blocker = QSignalBlocker(self.temp_spin)
        self.temp_spin.setValue(value)
        del blocker
        self._set_inputs(temperature=value)

    def _on_temp_spin(self, value: float) -> None:
        slider_value = int(round(value * 2))
        snapped_value = slider_value / 2.0
        blocker = QSignalBlocker(self.temp_slider)
        self.temp_slider.setValue(slider_value)
        del blocker
        spin_blocker = QSignalBlocker(self.temp_spin)
        self.temp_spin.setValue(snapped_value)
        del spin_blocker
        self._set_inputs(temperature=snapped_value)

    def _on_hum_slider(self, value: int) -> None:
        blocker = QSignalBlocker(self.hum_spin)
        self.hum_spin.setValue(value)
        del blocker
        self._set_inputs(humidity=value)

    def _on_hum_spin(self, value: int) -> None:
        blocker = QSignalBlocker(self.hum_slider)
        self.hum_slider.setValue(value)
        del blocker
        self._set_inputs(humidity=value)

    def _set_inputs(self, *, temperature: float | None = None, humidity: int | None = None) -> None:
        if temperature is not None:
            self.temperature = float(temperature)
        if humidity is not None:
            self.humidity = int(humidity)
        self.current_result = self.controller.evaluate(self.temperature, self.humidity)
        self._update_all()

    def _update_all(self) -> None:
        result = self.current_result
        self.temp_value.setText(f"{fmt(self.temperature)} °C")
        self.hum_value.setText(f"{self.humidity} %")
        self.power_value.setText(f"{fmt(result.cooling_power)} %")
        self.power_bar.setValue(int(round(result.cooling_power)))
        self.active_rules_value.setText(f"Активировано правил: {len(result.fired_rules)}")
        self.sidebar_temp.setText(f"{fmt(self.temperature)} °C")
        self.sidebar_hum.setText(f"Влажность {self.humidity} %")
        self.sidebar_power.setText(f"Охлаждение  {fmt(result.cooling_power)} %")
        self._refresh_controller_fired_rules()

        if self.active_page == "graphs":
            self._draw_graphs_page()
        elif self.active_page == "rules":
            self._refresh_rules_page()


    @staticmethod
    def _style_axis(ax, *, y_label: str = "Степень принадлежности") -> None:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#EADDE9")
        ax.spines["bottom"].set_color("#EADDE9")
        ax.tick_params(axis="both", colors="#897B8E", labelsize=8, length=3)
        ax.grid(axis="y", color="#F2E8F0", linewidth=0.8)
        ax.set_ylim(-0.04, 1.08)
        ax.set_ylabel(y_label, fontsize=8, color="#748198")
        ax.set_axisbelow(True)

    def _draw_single_membership(
        self, ax, terms, limits, current, xlabel: str,
        current_memberships: dict[str, float] | None = None,
        term_colors: dict[str, str] | None = None,
    ) -> None:
        x = np.linspace(limits[0], limits[1], 500)
        for index, (name, membership) in enumerate(terms.items()):
            color = (term_colors or {}).get(name, TERM_COLORS[index % len(TERM_COLORS)])
            y = membership.evaluate(x)
            ax.plot(x, y, color=color, linewidth=2.1, label=name)
            if current_memberships is not None:
                degree = current_memberships.get(name, 0.0)
                if degree > 0:
                    ax.scatter(
                        [current], [degree], s=44, color=color,
                        edgecolors="white", linewidths=1.0, zorder=6,
                    )
        ax.axvline(
            current, color=COLORS["pink"], linewidth=1.6,
            linestyle=(0, (4, 3)), alpha=0.95,
            label=f"Текущее: {fmt(current)}",
        )
        ax.set_xlim(*limits)
        ax.set_xlabel(xlabel, fontsize=8, color="#748198")
        self._style_axis(ax)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
            frameon=False, fontsize=7.0, handlelength=1.4,
            columnspacing=1.0,
        )

    def _draw_graphs_page(self) -> None:
        result = self.current_result

        self.graph_temp_fig.clear()
        ax_t = self.graph_temp_fig.add_subplot(111)
        self._draw_single_membership(
            ax_t, self.controller.TEMPERATURE_TERMS,
            self.controller.TEMPERATURE_RANGE, self.temperature,
            "Температура, °C", result.temperature_memberships,
            TEMPERATURE_TERM_COLORS,
        )
        self.graph_temp_fig.tight_layout(pad=1.4, rect=(0, 0, 1, 0.84))
        self.graph_temp_canvas.draw_idle()

        self.graph_hum_fig.clear()
        ax_h = self.graph_hum_fig.add_subplot(111)
        self._draw_single_membership(
            ax_h, self.controller.HUMIDITY_TERMS,
            self.controller.HUMIDITY_RANGE, self.humidity,
            "Относительная влажность, %", result.humidity_memberships,
            HUMIDITY_TERM_COLORS,
        )
        self.graph_hum_fig.tight_layout(pad=1.4, rect=(0, 0, 1, 0.84))
        self.graph_hum_canvas.draw_idle()

        self.graph_inference_fig.clear()
        ax_i = self.graph_inference_fig.add_subplot(111)
        x = result.output_universe
        any_active = False
        for index, (name, strength) in enumerate(result.consequent_strengths.items()):
            if strength <= 0:
                continue
            any_active = True
            color = OUTPUT_TERM_COLORS.get(name, TERM_COLORS[index % len(TERM_COLORS)])
            membership = self.controller.OUTPUT_TERMS[name].evaluate(x)
            clipped = np.minimum(strength, membership)
            ax_i.plot(x, clipped, color=color, linewidth=2.0, label=f"{name}  α={fmt(strength, 2)}")
            ax_i.fill_between(x, 0, clipped, color=color, alpha=0.13)
            ax_i.axhline(strength, color=color, linewidth=0.7, linestyle=":", alpha=0.45)
        if not any_active:
            ax_i.text(0.5, 0.5, "Нет активированных заключений", transform=ax_i.transAxes,
                      ha="center", va="center", color=COLORS["muted"])
        ax_i.set_xlim(0, 100)
        ax_i.set_xlabel("Мощность охлаждения, %", fontsize=8, color=COLORS["muted"])
        self._style_axis(ax_i)
        if any_active:
            ax_i.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                        frameon=False, fontsize=7.2, handlelength=1.4)
        self.graph_inference_fig.tight_layout(pad=1.4, rect=(0, 0, 1, 0.86))
        self.graph_inference_canvas.draw_idle()

        self.graph_aggregated_fig.clear()
        ax_a = self.graph_aggregated_fig.add_subplot(111)
        for index, (name, membership) in enumerate(self.controller.OUTPUT_TERMS.items()):
            ax_a.plot(
                x, membership.evaluate(x),
                color=TERM_COLORS[index % len(TERM_COLORS)],
                linewidth=1.0, alpha=0.32, linestyle="--",
            )
        ax_a.fill_between(
            x, 0, result.aggregated_output,
            color=COLORS["purple"], alpha=0.23, label="Область агрегированного выхода",
        )
        ax_a.plot(
            x, result.aggregated_output, color=COLORS["purple"],
            linewidth=2.5, label="Агрегированная функция",
        )
        ax_a.axvline(
            result.cooling_power, color=COLORS["pink"],
            linestyle=(0, (4, 3)), linewidth=1.8,
            label=f"Центроид: {fmt(result.cooling_power)} %",
        )
        ax_a.scatter([result.cooling_power], [0], color=COLORS["pink"],
                     edgecolors="white", linewidths=1.0, s=48, zorder=8)
        ax_a.set_xlim(0, 100)
        ax_a.set_xlabel("Мощность охлаждения, %", fontsize=8, color=COLORS["muted"])
        self._style_axis(ax_a)
        ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                    frameon=False, fontsize=7.2, handlelength=1.4)
        self.graph_aggregated_fig.tight_layout(pad=1.4, rect=(0, 0, 1, 0.86))
        self.graph_aggregated_canvas.draw_idle()

        self.graph_output_fuzz_fig.clear()
        ax_o = self.graph_output_fuzz_fig.add_subplot(111)
        output_x = np.linspace(0.0, 100.0, 700)
        crisp_x = float(result.cooling_power)
        for index, (name, term) in enumerate(self.controller.OUTPUT_TERMS.items()):
            color = OUTPUT_TERM_COLORS.get(name, TERM_COLORS[index % len(TERM_COLORS)])
            curve = term.evaluate(output_x)
            ax_o.plot(
                output_x, curve, color=color, linewidth=2.6,
                label=name, solid_capstyle="round",
            )
            degree = float(term.evaluate(crisp_x))
            if degree > 0.001:
                ax_o.scatter(
                    [crisp_x], [degree], s=64, color=color,
                    edgecolors="#FFFFFF", linewidths=1.4, zorder=8,
                )
                ax_o.annotate(
                    fmt(degree, 2), (crisp_x, degree), xytext=(4, 7),
                    textcoords="offset points", fontsize=7.5,
                    color=COLORS["text"], fontweight="bold",
                )
        ax_o.axvline(
            crisp_x, color=COLORS["purple"], linewidth=1.8,
            linestyle=(0, (4, 3)),
            label=f"Расчётная мощность: {fmt(crisp_x)} %",
        )
        ax_o.set_xlim(0, 100)
        ax_o.set_xlabel("Мощность охлаждения, %", fontsize=8, color=COLORS["muted"])
        self._style_axis(ax_o)

        ax_o.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
            frameon=False, fontsize=7.5, handlelength=1.8,
        )
        self.graph_output_fuzz_fig.tight_layout(pad=1.6, rect=(0, 0, 1, 0.87))
        self.graph_output_fuzz_canvas.draw_idle()


        self._draw_surface_axes()

    def _draw_surface_axes(self) -> None:
        if self.surface_cache is None:
            self.surface_cache = self.controller.calculate_surface(35, 35)
        temp_grid, humidity_grid, power_grid = self.surface_cache
        result = self.current_result
        self.surface_point_label.setText(
            f"Текущая точка:  T = {fmt(self.temperature)} °C     "
            f"H = {self.humidity} %     P = {fmt(result.cooling_power)} %"
        )
        self.surface_fig.clear()
        ax3d = self.surface_fig.add_subplot(1, 2, 1, projection="3d")
        ax2d = self.surface_fig.add_subplot(1, 2, 2)

        ax3d.plot_surface(
            temp_grid, humidity_grid, power_grid, cmap="plasma",
            linewidth=0, antialiased=True, alpha=0.92, rstride=1, cstride=1,
        )
        ax3d.scatter(
            [self.temperature], [self.humidity], [result.cooling_power],
            marker="o", s=105, c="#FFE45C", edgecolors="#4B2678", linewidths=1.8,
            depthshade=False, zorder=20,
        )
        ax3d.plot(
            [self.temperature, self.temperature], [self.humidity, self.humidity],
            [0, result.cooling_power], color="#FFE45C",
            linestyle="--", linewidth=1.4,
        )
        ax3d.set_title("3D-поверхность управления", color=COLORS["text"], fontsize=11, fontweight="bold", pad=12)
        ax3d.set_xlabel("Температура, °C", labelpad=8, fontsize=8)
        ax3d.set_ylabel("Влажность, %", labelpad=8, fontsize=8)
        ax3d.set_zlabel("Мощность, %", labelpad=6, fontsize=8)
        ax3d.view_init(elev=27, azim=-132)
        ax3d.set_zlim(0, 105)
        ax3d.tick_params(labelsize=7, pad=1)

        contour = ax2d.contourf(temp_grid, humidity_grid, power_grid, levels=20, cmap="plasma", alpha=0.98)
        lines = ax2d.contour(temp_grid, humidity_grid, power_grid, levels=9, colors="#4B2678", linewidths=0.65, alpha=0.48)
        ax2d.clabel(lines, inline=True, fontsize=7, fmt="%.0f")
        ax2d.scatter(
            [self.temperature], [self.humidity], marker="o", s=105,
            c="#FFE45C", edgecolors="#4B2678", linewidths=1.8, zorder=10,
        )
        ax2d.set_title("Карта мощности и положение точки", color=COLORS["text"], fontsize=11, fontweight="bold", pad=10)
        ax2d.set_xlabel("Температура, °C", fontsize=8, color=COLORS["muted"])
        ax2d.set_ylabel("Относительная влажность, %", fontsize=8, color=COLORS["muted"])
        ax2d.tick_params(labelsize=8, colors=COLORS["muted"])
        ax2d.grid(alpha=0.13)
        self.surface_fig.colorbar(contour, ax=ax2d, shrink=0.82, pad=0.03, label="Мощность охлаждения, %")
        self.surface_fig.tight_layout(pad=2.0)
        self.surface_canvas.draw_idle()


    def _refresh_rules_page(self) -> None:
        result = self.current_result
        activation_by_rule = {
            (item.rule.temperature_term, item.rule.humidity_term): item.activation
            for item in result.fired_rules
        }
        self.fired_table.setRowCount(len(self.controller.rules))
        for row, rule in enumerate(self.controller.rules):
            alpha = activation_by_rule.get((rule.temperature_term, rule.humidity_term), 0.0)
            values = [
                str(row + 1), rule.temperature_term, rule.humidity_term,
                rule.cooling_term, fmt(alpha, 3),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                item.setData(Qt.UserRole, alpha)
                if alpha <= 0:
                    item.setForeground(QColor("#857887"))
                self.fired_table.setItem(row, col, item)
            self.fired_table.setRowHeight(row, 31)
        self._refresh_controller_fired_rules()

    def _refresh_controller_fired_rules(self) -> None:
        fired = self.current_result.fired_rules
        self.controller_fired_table.clearSpans()
        self.controller_fired_table.setRowCount(len(fired) if fired else 1)
        if not fired:
            empty = QTableWidgetItem("Для текущих значений активированных правил нет.")
            empty.setTextAlignment(Qt.AlignCenter)
            self.controller_fired_table.setItem(0, 0, empty)
            self.controller_fired_table.setSpan(0, 0, 1, 2)
            return
        for row, fired_rule in enumerate(fired):
            rule_item = QTableWidgetItem(fired_rule.rule.text)
            alpha_item = QTableWidgetItem(fmt(fired_rule.activation, 3))
            alpha_item.setTextAlignment(Qt.AlignCenter)
            alpha_item.setFont(QFont("Segoe UI", 9, QFont.Bold))
            self.controller_fired_table.setItem(row, 0, rule_item)
            self.controller_fired_table.setItem(row, 1, alpha_item)
            self.controller_fired_table.setRowHeight(row, 34)


    def _load_experiments(self) -> None:
        self.experiment_rows = run_experiments(self.controller)
        self.experiment_table.setRowCount(len(self.experiment_rows))
        for row_idx, row in enumerate(self.experiment_rows):
            values = [
                str(row["scenario"]),
                fmt(float(row["temperature"])),
                str(int(row["humidity"])),
                fmt(float(row["power"])),
                str(row["term"]),
                str(row["expected"]),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (1, 2, 3):
                    item.setTextAlignment(Qt.AlignCenter)
                self.experiment_table.setItem(row_idx, col, item)
        self.experiment_status.setText(f"Выполнено сценариев: {len(self.experiment_rows)}")
        self._run_sanity_checks()

    def _run_sanity_checks(self) -> None:
        rows = self.experiment_rows
        checks: list[tuple[str, bool]] = []
        values = [self.controller.evaluate(t, h).cooling_power for t, h in [(18, 40), (22, 50), (25, 55), (29, 60), (33, 70)]]
        checks.append(("Рост температуры увеличивает запрос на охлаждение", all(a <= b + 0.05 for a, b in zip(values, values[1:]))))
        checks.append(("Результаты находятся в диапазоне 0–100 %", all(0 <= float(row["power"]) <= 100 for row in rows)))
        humidity_values = [self.controller.evaluate(30, h).cooling_power for h in np.linspace(20, 90, 30)]
        checks.append(("Рост влажности не снижает запрос при 30 °C", all(a <= b + 0.05 for a, b in zip(humidity_values, humidity_values[1:]))))
        corners_ok = self.controller.evaluate(16, 20).cooling_power < 20 and self.controller.evaluate(35, 90).cooling_power > 80
        checks.append(("Граничные сценарии обрабатываются корректно", corners_ok))
        checks.append(("База знаний содержит 25 правил", len(self.controller.rules) == 25))
        passed = sum(ok for _, ok in checks)
        self.checks_summary.setText(f"{passed} из {len(checks)} проверок пройдено")
        self.checks_summary.setProperty("state", "success" if passed == len(checks) else "warning")
        self.checks_summary.style().unpolish(self.checks_summary)
        self.checks_summary.style().polish(self.checks_summary)
        lines = [f"{'✓' if ok else '!' }  {description}" for description, ok in checks]
        self.checks_list.setText("\n".join(lines))

    def _export_experiments(self) -> None:
        rows = self.experiment_rows or run_experiments(self.controller)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить результаты экспериментов",
            str(APP_DIR / "rezultaty_eksperimentov.csv"),
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()), delimiter=";")
                writer.writeheader()
                writer.writerows(rows)
            QMessageBox.information(self, "Экспорт завершен", f"Результаты сохранены:\n{path}")
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))


NAV_QSS = """
QPushButton#NavButton {
    border: 1px solid #D7CBE6;
    border-radius: 10px;
    background-color: #FAF7FD;
    color: #35204F;
    padding: 0px 14px;
    text-align: left;
    font-weight: 600;
}
QPushButton#NavButton:hover {
    border: 1px solid #7042A5;
    background-color: #F1EAFA;
    color: #4B2678;
}
QPushButton#NavButton:checked {
    border: 1px solid #5A3387;
    background-color: #7042A5;
    color: #FFFFFF;
}
"""


def load_qss(app: QApplication) -> None:
    qss_path = APP_DIR / "styles.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8") + NAV_QSS)
    else:
        app.setStyleSheet(
            "QWidget { font-family: 'Segoe UI'; color: #30263B; } "
            "QWidget#CentralRoot { background: #FFFFFF; }" + NAV_QSS
        )


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    load_qss(app)
    window = ClimaLogicApp()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())