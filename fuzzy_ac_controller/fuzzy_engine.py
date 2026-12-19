"""Модуль нечеткого контроллера кондиционера.

Реализация без scikit-fuzzy: все этапы нечеткого вывода доступны явно,
что удобно для учебного анализа и пошаговой визуализации.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class MembershipFunction:
    """Треугольная или трапециевидная функция принадлежности."""

    name: str
    kind: str
    parameters: Tuple[float, ...]

    def __post_init__(self) -> None:
        expected = {"triangle": 3, "trapezoid": 4}
        if self.kind not in expected:
            raise ValueError(f"Неизвестный тип функции: {self.kind}")
        if len(self.parameters) != expected[self.kind]:
            raise ValueError(
                f"Для {self.kind} требуется {expected[self.kind]} параметров"
            )
        if tuple(sorted(self.parameters)) != self.parameters:
            raise ValueError("Параметры функции должны быть неубывающими")

    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray:
        """Вычислить степень принадлежности в диапазоне [0, 1]."""
        values = np.asarray(x, dtype=float)
        if self.kind == "triangle":
            a, b, c = self.parameters
            result = np.zeros_like(values, dtype=float)
            if a == b:
                result = np.where(values == b, 1.0, result)
            else:
                rising = (values > a) & (values < b)
                result = np.where(rising, (values - a) / (b - a), result)
            result = np.where(values == b, 1.0, result)
            if b == c:
                result = np.where(values == c, 1.0, result)
            else:
                falling = (values > b) & (values < c)
                result = np.where(falling, (c - values) / (c - b), result)
            return self._return_scalar_if_needed(x, np.clip(result, 0.0, 1.0))

        a, b, c, d = self.parameters
        result = np.zeros_like(values, dtype=float)
        if a == b:
            result = np.where(values == a, 1.0, result)
        else:
            rising = (values > a) & (values < b)
            result = np.where(rising, (values - a) / (b - a), result)
        core = (values >= b) & (values <= c)
        result = np.where(core, 1.0, result)
        if c == d:
            result = np.where(values == d, 1.0, result)
        else:
            falling = (values > c) & (values < d)
            result = np.where(falling, (d - values) / (d - c), result)
        return self._return_scalar_if_needed(x, np.clip(result, 0.0, 1.0))

    @staticmethod
    def _return_scalar_if_needed(
        original: float | np.ndarray, result: np.ndarray
    ) -> float | np.ndarray:
        if np.isscalar(original):
            return float(result)
        return result


@dataclass(frozen=True)
class FuzzyRule:
    """Правило вида ЕСЛИ температура ... И влажность ... ТО охлаждение ..."""

    temperature_term: str
    humidity_term: str
    cooling_term: str

    @property
    def text(self) -> str:
        return (
            f"ЕСЛИ температура = «{self.temperature_term}» И "
            f"влажность = «{self.humidity_term}», "
            f"ТО мощность охлаждения = «{self.cooling_term}»"
        )


@dataclass(frozen=True)
class FiredRule:
    rule: FuzzyRule
    temperature_degree: float
    humidity_degree: float
    activation: float


@dataclass
class InferenceResult:
    temperature: float
    humidity: float
    temperature_memberships: Dict[str, float]
    humidity_memberships: Dict[str, float]
    fired_rules: Tuple[FiredRule, ...]
    consequent_strengths: Dict[str, float]
    output_universe: np.ndarray
    aggregated_output: np.ndarray
    cooling_power: float
    output_term: str


class FuzzyACController:
    """Система Мамдани с min/max-операциями и дискретным центроидом.

    Области определения:
      * температура воздуха: 16..35 °C;
      * относительная влажность: 20..90 %;
      * мощность охлаждения: 0..100 %.

    Вычислительная схема:
      1. фаззификация входов;
      2. активация правил через минимум (И);
      3. агрегация одинаковых заключений через максимум;
      4. импликация min и аккумуляция max;
      5. дефаззификация дискретным центроидом.
    """

    TEMPERATURE_RANGE = (16.0, 35.0)
    HUMIDITY_RANGE = (20.0, 90.0)
    OUTPUT_RANGE = (0.0, 100.0)

    TEMPERATURE_TERMS: Mapping[str, MembershipFunction] = {
        "Холодно": MembershipFunction("Холодно", "trapezoid", (16, 16, 18, 21)),
        "Прохладно": MembershipFunction("Прохладно", "triangle", (18, 21, 24)),
        "Комфортно": MembershipFunction("Комфортно", "triangle", (22, 25, 28)),
        "Тепло": MembershipFunction("Тепло", "triangle", (26, 29, 32)),
        "Жарко": MembershipFunction("Жарко", "trapezoid", (30, 33, 35, 35)),
    }

    HUMIDITY_TERMS: Mapping[str, MembershipFunction] = {
        "Сухо": MembershipFunction("Сухо", "trapezoid", (20, 20, 30, 42)),
        "Пониженная": MembershipFunction("Пониженная", "triangle", (32, 45, 58)),
        "Нормальная": MembershipFunction("Нормальная", "triangle", (48, 60, 72)),
        "Влажно": MembershipFunction("Влажно", "triangle", (62, 76, 88)),
        "Очень влажно": MembershipFunction(
            "Очень влажно", "trapezoid", (78, 86, 90, 90)
        ),
    }

    OUTPUT_TERMS: Mapping[str, MembershipFunction] = {
        "Выкл.": MembershipFunction("Выкл.", "trapezoid", (0, 0, 3, 12)),
        "Очень низкая": MembershipFunction("Очень низкая", "triangle", (6, 17, 28)),
        "Низкая": MembershipFunction("Низкая", "triangle", (20, 32, 45)),
        "Средняя": MembershipFunction("Средняя", "triangle", (38, 52, 66)),
        "Высокая": MembershipFunction("Высокая", "triangle", (58, 72, 85)),
        "Очень высокая": MembershipFunction(
            "Очень высокая", "triangle", (78, 90, 98)
        ),
        "Максимальная": MembershipFunction(
            "Максимальная", "trapezoid", (92, 97, 100, 100)
        ),
    }

    # Строки — термы температуры от «холодно» к «жарко»;
    # столбцы — термы влажности от «сухо» к «очень влажно».
    RULE_MATRIX: Tuple[Tuple[str, ...], ...] = (
        ("Выкл.", "Выкл.", "Выкл.", "Выкл.", "Выкл."),
        ("Выкл.", "Выкл.", "Очень низкая", "Очень низкая", "Низкая"),
        ("Выкл.", "Очень низкая", "Низкая", "Низкая", "Средняя"),
        ("Очень низкая", "Низкая", "Средняя", "Высокая", "Очень высокая"),
        ("Низкая", "Средняя", "Высокая", "Очень высокая", "Максимальная"),
    )

    def __init__(self, output_step: float = 0.1) -> None:
        if output_step <= 0 or output_step > 5:
            raise ValueError("Шаг выходной дискретизации должен быть в диапазоне (0; 5]")
        self.output_step = float(output_step)
        self.output_universe = np.arange(
            self.OUTPUT_RANGE[0], self.OUTPUT_RANGE[1] + self.output_step / 2,
            self.output_step,
            dtype=float,
        )
        self._output_curves = {
            name: np.asarray(term.evaluate(self.output_universe), dtype=float)
            for name, term in self.OUTPUT_TERMS.items()
        }
        temp_names = tuple(self.TEMPERATURE_TERMS)
        humidity_names = tuple(self.HUMIDITY_TERMS)
        self.rules: Tuple[FuzzyRule, ...] = tuple(
            FuzzyRule(temp_name, humidity_name, self.RULE_MATRIX[i][j])
            for i, temp_name in enumerate(temp_names)
            for j, humidity_name in enumerate(humidity_names)
        )

    @staticmethod
    def _validate_input(value: float, bounds: Tuple[float, float], name: str) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: необходимо указать число") from exc
        if not np.isfinite(result):
            raise ValueError(f"{name}: значение должно быть конечным числом")
        if not bounds[0] <= result <= bounds[1]:
            raise ValueError(
                f"{name}: допустимый диапазон {bounds[0]:g}..{bounds[1]:g}"
            )
        return result

    def evaluate(self, temperature: float, humidity: float) -> InferenceResult:
        """Выполнить полный цикл нечеткого вывода."""
        temperature = self._validate_input(
            temperature, self.TEMPERATURE_RANGE, "Температура"
        )
        humidity = self._validate_input(humidity, self.HUMIDITY_RANGE, "Влажность")

        # 1. Фаззификация: степени принадлежности двух измерений всем термам.
        temp_memberships = {
            name: float(term.evaluate(temperature))
            for name, term in self.TEMPERATURE_TERMS.items()
        }
        humidity_memberships = {
            name: float(term.evaluate(humidity))
            for name, term in self.HUMIDITY_TERMS.items()
        }

        # 2. Активация: AND = min для антецедентов каждого правила.
        fired: list[FiredRule] = []
        for rule in self.rules:
            temp_degree = temp_memberships[rule.temperature_term]
            humidity_degree = humidity_memberships[rule.humidity_term]
            strength = min(temp_degree, humidity_degree)
            if strength > 0.0:
                fired.append(
                    FiredRule(rule, temp_degree, humidity_degree, float(strength))
                )

        # 3. Агрегация правил с одинаковым заключением: OR = max.
        consequent_strengths = {name: 0.0 for name in self.OUTPUT_TERMS}
        for item in fired:
            consequent = item.rule.cooling_term
            consequent_strengths[consequent] = max(
                consequent_strengths[consequent], item.activation
            )

        # 4. Импликация min (усечение функции заключения), аккумуляция max.
        aggregated = np.zeros_like(self.output_universe, dtype=float)
        for consequent, strength in consequent_strengths.items():
            if strength <= 0.0:
                continue
            clipped = np.minimum(strength, self._output_curves[consequent])
            aggregated = np.maximum(aggregated, clipped)

        # 5. Дефаззификация. На равномерной сетке дискретный центроид —
        # взвешенное среднее точек выходного интервала.
        denominator = float(np.sum(aggregated))
        if denominator <= np.finfo(float).eps:
            # При заданных функциях входы всегда покрыты; это страховка от
            # случайного изменения базы знаний или функций принадлежности.
            crisp = 0.0
        else:
            crisp = float(np.sum(self.output_universe * aggregated) / denominator)
        crisp = float(np.clip(crisp, *self.OUTPUT_RANGE))
        output_term = max(
            self.OUTPUT_TERMS,
            key=lambda name: float(self.OUTPUT_TERMS[name].evaluate(crisp)),
        )

        return InferenceResult(
            temperature=temperature,
            humidity=humidity,
            temperature_memberships=temp_memberships,
            humidity_memberships=humidity_memberships,
            fired_rules=tuple(sorted(fired, key=lambda item: item.activation, reverse=True)),
            consequent_strengths=consequent_strengths,
            output_universe=self.output_universe.copy(),
            aggregated_output=aggregated,
            cooling_power=crisp,
            output_term=output_term,
        )

    def calculate_surface(
        self,
        temperature_points: int = 41,
        humidity_points: int = 41,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Построить сетку поверхности управления (температура, влажность, выход)."""
        if temperature_points < 2 or humidity_points < 2:
            raise ValueError("Для поверхности требуется минимум две точки по каждой оси")
        temperatures = np.linspace(*self.TEMPERATURE_RANGE, temperature_points)
        humidities = np.linspace(*self.HUMIDITY_RANGE, humidity_points)
        temp_grid, humidity_grid = np.meshgrid(temperatures, humidities)
        power_grid = np.empty_like(temp_grid, dtype=float)
        for row in range(humidity_points):
            for col in range(temperature_points):
                power_grid[row, col] = self.evaluate(
                    temp_grid[row, col], humidity_grid[row, col]
                ).cooling_power
        return temp_grid, humidity_grid, power_grid

    @staticmethod
    def output_recommendation(power: float) -> str:
        """Текстовая интерпретация рассчитанной мощности."""
        if power < 8:
            return "Охлаждение практически не требуется; кондиционер выключен или в режиме ожидания."
        if power < 25:
            return "Слабое охлаждение: поддерживать комфорт без резкого понижения температуры."
        if power < 45:
            return "Низкая/умеренная мощность охлаждения."
        if power < 65:
            return "Средняя мощность охлаждения."
        if power < 85:
            return "Высокая мощность охлаждения."
        return "Интенсивное охлаждение; проверить отсутствие сквозняков и переохлаждения."


EXPERIMENTS: Tuple[tuple[str, float, float, str], ...] = (
    ("Холодное помещение, сухой воздух", 18.0, 35.0, "Выключено / минимально"),
    ("Прохладно, нормальная влажность", 21.0, 55.0, "Минимальное охлаждение"),
    ("Комфортные условия", 25.0, 50.0, "Выключено / слабое"),
    ("Комфортная температура, высокая влажность", 25.0, 85.0, "Слабое / умеренное"),
    ("Тепло и сухо", 28.0, 35.0, "Низкая мощность"),
    ("Тепло и влажно", 29.0, 80.0, "Средняя / высокая"),
    ("Жарко, нормальная влажность", 32.0, 60.0, "Высокая мощность"),
    ("Жарко и очень влажно", 34.0, 88.0, "Максимальная мощность"),
    ("Нижняя граница диапазонов", 16.0, 20.0, "Минимум / выключено"),
    ("Верхняя граница диапазонов", 35.0, 90.0, "Максимальная мощность"),
)


def run_experiments(controller: FuzzyACController | None = None) -> list[dict[str, float | str]]:
    """Выполнить встроенный набор характерных экспериментов."""
    controller = controller or FuzzyACController()
    rows: list[dict[str, float | str]] = []
    for name, temperature, humidity, expected in EXPERIMENTS:
        result = controller.evaluate(temperature, humidity)
        rows.append(
            {
                "scenario": name,
                "temperature": temperature,
                "humidity": humidity,
                "power": result.cooling_power,
                "term": result.output_term,
                "expected": expected,
            }
        )
    return rows
