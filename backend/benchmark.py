import argparse
import time
from functools import partial
from pathlib import Path
from statistics import median
from textwrap import fill
from timeit import repeat

import matplotlib.pyplot as plt
import numpy as np

from BusinessLogicLayer.ensemble import HIDDEN_SIZES
from BusinessLogicLayer.ensemble_executor import EnsembleExecutor
from BusinessLogicLayer.neural_network import (
    EPOCH_COUNT,
    LEARNING_RATE,
    NeuralNetwork,
    output_amount,
    prepare_training_data,
)
from DataAccessLayer.data_parser import DATE_COLUMN, DEFAULT_DATASET_PATH, WEEK, DataParser

PREDICTION_REPEATS = 50

# Класс с методами для замера параметров обучения и работы нейросети.
class Benchmark:
    def __init__(self, data_parser=None):
        self.data_parser = data_parser if data_parser is not None else DataParser()

    # Позволяет замерить характеристики самой нейронной сети
    def benchmark_neural_network(self):
        train_x, train_y = prepare_training_data(self.data_parser.get_dataframe())
        print(f"\nОбучение одной сети на {len(train_x)} примерах", flush=True)
        training_times = []

        for seed, hidden_size in enumerate(HIDDEN_SIZES, start=1):
            np.random.seed(seed)
            model = NeuralNetwork(train_x.shape[1], hidden_size, output_amount)
            start = time.perf_counter()
            model.train(train_x, train_y)
            elapsed = time.perf_counter() - start
            training_times.append(elapsed)
            print(f"Нейронов в скрытом слое: {hidden_size:2d} | Обучение: {elapsed:.4f} с", flush=True)

        return training_times

    # Позволяет замерить характеристики ансамблевых моделей
    def benchmark_ensemble_algorithms(self, region, product_type):
        history = self.data_parser.get_history(region, product_type)
        forecast_date = history[DATE_COLUMN].iloc[-1] + WEEK
        print(f"\nПрогноз для {region} / {product_type} на {forecast_date:%Y-%m-%d}", flush=True)
        print("Подготовка обучающей выборки входит во время первого вызова ансамбля.", flush=True)

        models_trained = 0

        def on_model_trained():
            nonlocal models_trained
            models_trained += 1

        executor = EnsembleExecutor(self.data_parser, on_model_trained)
        first_call_times = {}
        prediction_times = {}

        for _, name, method in executor.get_ensemble_methods():
            predict = partial(method, history, region, product_type, forecast_date)
            models_before = models_trained
            start = time.perf_counter()
            demand_level, _ = predict()
            elapsed = time.perf_counter() - start
            new_models = models_trained - models_before
            if new_models:
                first_call_times[name] = elapsed

            durations = repeat(predict, repeat=PREDICTION_REPEATS, number=1)
            prediction_ms = median(durations) * 1000
            prediction_times[name] = prediction_ms
            print(
                f"{name} | Первый вызов: {elapsed:.4f} с | Обучено моделей: {new_models} | "
                f"Прогноз: {prediction_ms:.3f} мс | Спрос: {demand_level}",
                flush=True,
            )

        return first_call_times, prediction_times

    def run_benchmarks(self, output_dir=None):
        pairs = self.data_parser.get_available_series()
        if not pairs:
            raise ValueError("В датасете нет рядов для выбранного региона и типа авокадо.")

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.switch_backend("Agg")

        print(f"Датасет: {self.data_parser.dataset_path}", flush=True)
        print(f"Эпох на модель: {EPOCH_COUNT} | Скорость обучения: {LEARNING_RATE}", flush=True)
        training_times = self.benchmark_neural_network()
        first_call_times, prediction_times = self.benchmark_ensemble_algorithms(*pairs[0])
        figures = {
            "neural_network.png": self.plot_neural_network(training_times),
            "ensembles.png": self.plot_ensembles(first_call_times, prediction_times),
        }

        if output_dir is None:
            plt.show()
        else:
            for filename, figure in figures.items():
                path = output_dir / filename
                figure.savefig(path, dpi=150)
                plt.close(figure)
                print(f"График сохранён в {path}")

    # Отображает результат замеров нейронной сети
    @staticmethod
    def plot_neural_network(training_times):
        figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        axis.plot(HIDDEN_SIZES, training_times, marker="o")
        axis.set(
            title="Время обучения одной нейросети",
            xlabel="Число нейронов в скрытом слое",
            ylabel="Время обучения, с",
            xticks=HIDDEN_SIZES,
            ylim=(0, None),
        )
        axis.grid(True, alpha=0.3)
        return figure

    # Отображает результат замеров ансамблевых методов
    @staticmethod
    def plot_ensembles(first_call_times, prediction_times):
        figure, (training_axis, prediction_axis) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        plots = (
            (training_axis, first_call_times, "Первый вызов с обучением", "Время, с"),
            (prediction_axis, prediction_times, "Прогноз на обученных моделях", "Медианное время, мс"),
        )
        for axis, times, title, xlabel in plots:
            bars = axis.barh([fill(name, width=25) for name in times], list(times.values()))
            axis.bar_label(bars, fmt="%.3f", padding=4)
            axis.set(title=title, xlabel=xlabel)
            axis.invert_yaxis()
            axis.margins(x=0.2)
        return figure


def main():
    parser = argparse.ArgumentParser(description="Замер времени обучения и прогнозирования спроса на авокадо.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Путь к CSV с историей продаж.")
    parser.add_argument("--region", help="Регион для обучения и прогноза.")
    parser.add_argument("--product-type", help="Тип авокадо для обучения и прогноза.")
    parser.add_argument("--output-dir", type=Path, help="Папка для сохранения графиков в PNG.")
    args = parser.parse_args()

    data_parser = DataParser(args.dataset, region=args.region, product_type=args.product_type)
    try:
        Benchmark(data_parser).run_benchmarks(args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка замера: {error}\n")


if __name__ == "__main__":
    main()
