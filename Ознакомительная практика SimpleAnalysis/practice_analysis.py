import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Чтобы графики сохранялись без окна
matplotlib.use("Agg")


OUTPUT_DIR = Path(__file__).resolve().parent


def create_series() -> pd.Series:
    np.random.seed(42)
    random_data = np.random.randint(-10000, 10001, size=1000)
    return pd.Series(random_data, name="Случайные_числа")


def print_series_preview(series_data: pd.Series) -> None:
    print(f"Создан объект Series с именем '{series_data.name}'")
    print(f"Количество элементов: {len(series_data)}")
    print(f"Тип данных: {series_data.dtype}")
    print(f"\nПервые 10 элементов:\n{series_data.head(10).to_string()}")
    print(f"\nПоследние 10 элементов:\n{series_data.tail(10).to_string()}")


def print_basic_statistics(series_data: pd.Series) -> None:
    min_value = series_data.min()
    max_value = series_data.max()
    sum_value = series_data.sum()
    std_value = series_data.std()

    print(f"\nМинимальное значение: {min_value}")
    print(f"Максимальное значение: {max_value}")
    print(f"Сумма всех чисел: {sum_value}")
    print(f"Среднеквадратическое отклонение: {std_value:.4f}")
    print(f"Среднее арифметическое: {series_data.mean():.4f}")
    print(f"Медиана: {series_data.median():.4f}")
    print(f"Дисперсия: {series_data.var():.4f}")


def print_duplicates_analysis(series_data: pd.Series) -> None:
    value_counts = series_data.value_counts()
    duplicates_count = (value_counts > 1).sum()
    duplicate_values = value_counts[value_counts > 1]
    total_duplicates = duplicate_values.sum()

    print("\nАнализ повторяющихся значений:")
    print(f"Количество уникальных значений, имеющих дубликаты: {duplicates_count}")
    print(
        "Общее количество повторяющихся элементов (включая все повторы): "
        f"{total_duplicates - duplicates_count}"
    )
    print("Детализация (первые 10 значений с дубликатами):")
    print(duplicate_values.head(10).to_string())


def print_descriptive_statistics(series_data: pd.Series) -> None:
    description = series_data.describe()
    q1 = description["25%"]
    q3 = description["75%"]
    iqr = q3 - q1

    print("\n--- Полная описательная статистика ---")
    print(description.to_string())
    print(f"\nIQR = Q3 - Q1 = {q3:.2f} - ({q1:.2f}) = {iqr:.2f}")


def build_dataframe(series_data: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(series_data)
    df.columns = ["Исходные_значения"]
    df["Сортировка_по_возрастанию"] = df["Исходные_значения"].sort_values().values
    df["Сортировка_по_убыванию"] = (
        df["Исходные_значения"].sort_values(ascending=False).values
    )
    return df


def print_dataframe_info(df: pd.DataFrame) -> None:
    print("\nСоздан DataFrame со следующими столбцами:")
    print(f" - {df.columns[0]}")
    print(f" - {df.columns[1]}")
    print(f" - {df.columns[2]}")
    print(f"\nРазмер DataFrame: {df.shape[0]} строк x {df.shape[1]} столбца")
    print(f"\nПервые 15 строк DataFrame:\n{df.head(15).to_string()}")
    print(f"\nПоследние 15 строк DataFrame:\n{df.tail(15).to_string()}")

    print("\n--- Проверка сортировок ---")
    print(
        "Минимум (возрастание, первые 5): "
        f"{df['Сортировка_по_возрастанию'].head(5).tolist()}"
    )
    print(
        "Максимум (убывание, первые 5): "
        f"{df['Сортировка_по_убыванию'].head(5).tolist()}"
    )


def save_initial_plots(series_data: pd.Series) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.plot(
        range(len(series_data)),
        series_data.values,
        color="steelblue",
        linewidth=0.8,
        alpha=0.8,
    )
    ax1.axhline(y=0, color="red", linestyle="--", linewidth=0.5, alpha=0.5)
    ax1.set_title(
        "Линейный график случайных чисел\n"
        "(1000 значений, диапазон [-10000, 10000])",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("Индекс элемента")
    ax1.set_ylabel("Значение")
    ax1.grid(True, alpha=0.3)

    rounded_to_hundreds = (series_data / 100).round(0) * 100
    rounded_to_hundreds = rounded_to_hundreds.astype(int)
    n_bins = int(1 + math.log2(len(rounded_to_hundreds)))

    ax2.hist(
        rounded_to_hundreds,
        bins=n_bins,
        color="coral",
        edgecolor="darkred",
        alpha=0.7,
    )
    ax2.set_title(
        "Гистограмма распределения значений\n(округление до сотен)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xlabel("Значение (округлено до сотен)")
    ax2.set_ylabel("Частота")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    output_path = OUTPUT_DIR / "initial_plots.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_sorted_comparison_plot(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(
        range(len(df)),
        df["Сортировка_по_возрастанию"],
        color="green",
        linewidth=1.2,
        alpha=0.8,
        label="По возрастанию (от min к max)",
    )
    ax.plot(
        range(len(df)),
        df["Сортировка_по_убыванию"],
        color="red",
        linewidth=1.2,
        alpha=0.8,
        label="По убыванию (от max к min)",
    )
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)

    ax.set_title(
        "Сравнение отсортированных данных\n(по возрастанию и убыванию)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Порядковый номер после сортировки")
    ax.set_ylabel("Значение")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.annotate(
        f"Min: {df['Сортировка_по_возрастанию'].iloc[0]}",
        xy=(0, df["Сортировка_по_возрастанию"].iloc[0]),
        xytext=(50, df["Сортировка_по_возрастанию"].iloc[0] - 1500),
        arrowprops=dict(arrowstyle="->", color="green"),
        fontsize=9,
        color="green",
    )
    ax.annotate(
        f"Max: {df['Сортировка_по_возрастанию'].iloc[-1]}",
        xy=(len(df) - 1, df["Сортировка_по_возрастанию"].iloc[-1]),
        xytext=(len(df) - 200, df["Сортировка_по_возрастанию"].iloc[-1] + 1500),
        arrowprops=dict(arrowstyle="->", color="green"),
        fontsize=9,
        color="green",
    )

    plt.tight_layout()
    output_path = OUTPUT_DIR / "sorted_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    # 1. Данные
    series_data = create_series()
    print_series_preview(series_data)

    # 2. Статистики Series
    print_basic_statistics(series_data)
    print_duplicates_analysis(series_data)
    print_descriptive_statistics(series_data)

    # 3. Графики исходных данных
    initial_plots_path = save_initial_plots(series_data)

    # 4. DataFrame + сортировки
    df = build_dataframe(series_data)
    print_dataframe_info(df)

    # 5. Графики после сортировки
    sorted_plot_path = save_sorted_comparison_plot(df)

    print(f"\nСохранены графики: {initial_plots_path.name}, {sorted_plot_path.name}")


if __name__ == "__main__":
    main()
