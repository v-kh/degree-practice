from DataAccessLayer.data_parser import DATE_COLUMN, HISTORY_COLUMNS, TARGET_COLUMN, WEEK, DataParser
from data_parser import DataParser
from ensemble import Ensemble
from neural_network import topics

class EnsembleExecutor:
    def __init__(self):
        self.data_parser = DataParser()

    def execute(self, region, product_type, weeks=12):
        """Прогнозирует объём продаж на неделю вперёд обученной моделью."""
        history = self.data_parser.get_history(region, product_type, weeks)
        forecast_date = history[DATE_COLUMN].iloc[-1] + WEEK
        predicted_volume = float(_predict(
            history=history[HISTORY_COLUMNS],
            region=region,
            product_type=product_type,
            forecast_date=forecast_date,
        ))

        return {
            "region": region,
            "product_type": product_type,
            "forecast_date": forecast_date.date().isoformat(),
            "predicted_volume": predicted_volume,
            "last_week_volume": float(history[TARGET_COLUMN].iloc[-1]),
        }

    # Выполняет все ансамблевые методы и отображает их результат.
    def _predict(self, region, product_type, forecast_date):
        history = self.data_parser.get_history()

        ensemble = Ensemble()

        ensemble_methods = [
            ("Average ensemble", ensemble.average_ensemble),
            ("Weighted average ensemble", ensemble.weighted_average_ensemble),
            ("Bagging ensemble", ensemble.bagging_ensemble),
            ("Median ensemble", ensemble.median_ensemble),
            ("Majority vote ensemble", ensemble.majority_vote_ensemble),
            ("Confidence vote ensemble", ensemble.confidence_vote_ensemble),
            ("Boosting ensemble", ensemble.boosting_ensemble)
        ]

        for method_name, method in ensemble_methods:
            demand_level, probabilities = method(history, region, product_type, forecast_date)

            print(f"\n{method_name}")
            print(f"Предсказанный уровень спроса: {demand_level}")

            for topic_name, probability in zip(topics, probabilities):
                print(f"{topic_name}: {probability:.3f}")