from DataAccessLayer.data_parser import DATE_COLUMN, TARGET_COLUMN, WEEK, DataParser
from BusinessLogicLayer.ensemble import Ensemble
from BusinessLogicLayer.neural_network import DEMAND_LEVELS


class EnsembleExecutor:
    # Передает ансамблю тот же парсер, из которого берется история для прогноза.
    def __init__(self, data_parser=None, on_model_trained=None):
        self.data_parser = data_parser if data_parser is not None else DataParser()
        self.ensemble = Ensemble(self.data_parser, on_model_trained)

    # Выполняет расчет ансамблевых методов.
    def execute(self, region, product_type, weeks=None):
        history = self.data_parser.get_history(region, product_type, weeks=weeks)
        forecast_date = history[DATE_COLUMN].iloc[-1] + WEEK
        predictions = self._predict(history, region, product_type, forecast_date)

        return {
            "region": region,
            "product_type": product_type,
            "forecast_date": forecast_date.date().isoformat(),
            "last_week_volume": float(history[TARGET_COLUMN].iloc[-1]),
            "predictions": predictions,
        }

    def get_ensemble_methods(self):
        return (
            ("average", "Среднее", self.ensemble.average_ensemble),
            ("weighted_average", "Взвешенное среднее", self.ensemble.weighted_average_ensemble),
            ("bagging", "Бэггинг", self.ensemble.bagging_ensemble),
            ("median", "Медиана", self.ensemble.median_ensemble),
            ("majority_vote", "Голосование большинства", self.ensemble.majority_vote_ensemble),
            ("confidence_vote", "Голосование с учётом уверенности", self.ensemble.confidence_vote_ensemble),
            ("boosting", "Бустинг", self.ensemble.boosting_ensemble),
        )

    # Выполняет все ансамблевые методы и отображает их результат.
    def _predict(self, history, region, product_type, forecast_date):
        predictions = {}

        for key, method_name, method in self.get_ensemble_methods():
            demand_level, values = method(history, region, product_type, forecast_date)
            probabilities = dict(zip(DEMAND_LEVELS, map(float, values)))
            predictions[key] = {
                "demand_level": demand_level,
                "probabilities": probabilities,
            }

            print(f"\n{method_name}")
            print(f"Предсказанный уровень спроса: {demand_level}")
            for level, probability in probabilities.items():
                print(f"{level}: {probability:.3f}")

        return predictions
