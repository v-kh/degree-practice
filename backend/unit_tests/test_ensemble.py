from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from BusinessLogicLayer.ensemble import Ensemble
from BusinessLogicLayer.neural_network import DEMAND_LEVELS, NeuralNetwork
from DataAccessLayer.data_parser import HISTORY_COLUMNS, DataParser


class EnsembleTests(TestCase):
    def setUp(self):
        self.history = pd.DataFrame({
            "region": ["North", "North"],
            "type": ["conventional", "conventional"],
            "Date": pd.to_datetime(["2024-01-07", "2024-01-14"]),
            **{column: [0, 3] for column in HISTORY_COLUMNS},
        })
        self.parser = Mock(spec=DataParser)
        self.parser.get_dataframe.return_value = self.history
        self.on_model_trained = Mock()
        self.ensemble = Ensemble(self.parser, on_model_trained=self.on_model_trained)
        predictions = [
            [0.7, 0.2, 0.1],
            [0.6, 0.1, 0.3],
            [0.4, 0.5, 0.1],
            [0.1, 0.8, 0.1],
            [0.3, 0.6, 0.1],
            [0.2, 0.2, 0.6],
            [0.1, 0.3, 0.6],
        ]
        self.models = [Mock(spec=NeuralNetwork) for _ in predictions]
        for model, prediction in zip(self.models, predictions, strict=True):
            model.forward.return_value = np.array([prediction])

    def test_combines_model_predictions_using_each_strategy(self):
        cases = (
            (self.ensemble.average_ensemble, None, np.array([24, 27, 19]) / 70, 1),
            (self.ensemble.weighted_average_ensemble, None, [0.301, 0.392, 0.307], 1),
            (self.ensemble.bagging_ensemble, None, np.array([24, 27, 19]) / 70, 1),
            (self.ensemble.median_ensemble, None, np.array([3, 3, 1]) / 7, 0),
            (self.ensemble.majority_vote_ensemble, None, np.array([2, 3, 2]) / 7, 1),
            (self.ensemble.confidence_vote_ensemble, None, np.array([13, 19, 12]) / 44, 1),
            (self.ensemble.boosting_ensemble, [2, -1, 0, 1, -2, 0, 0], [0.5, 0.4, 0.1], 0),
        )
        for forecast, weights, expected_probabilities, level_index in cases:
            with self.subTest(strategy=forecast.__name__):
                with patch.object(self.ensemble, "_get_trained_models", return_value=(self.models, weights)):
                    level, probabilities = forecast(
                        self.history, region="North", product_type="conventional", forecast_date="2024-01-21",
                    )

                self.assertEqual(level, DEMAND_LEVELS[level_index])
                np.testing.assert_allclose(probabilities, expected_probabilities)
                self.assertAlmostEqual(probabilities.sum(), 1.0)

    def test_boosting_uses_average_when_there_are_no_positive_weights(self):
        weights = [0, -1, 0, 0, -2, 0, 0]
        with patch.object(self.ensemble, "_get_trained_models", return_value=(self.models, weights)):
            level, probabilities = self.ensemble.boosting_ensemble(self.history)

        self.assertEqual(level, DEMAND_LEVELS[1])
        np.testing.assert_allclose(probabilities, np.array([24, 27, 19]) / 70)

    def test_forecast_uses_features_from_the_sales_history(self):
        with patch.object(self.ensemble, "_get_trained_models", return_value=(self.models, None)):
            self.ensemble.average_ensemble(self.history)

        expected = np.repeat(np.log([2, 2, 4]), len(HISTORY_COLUMNS)).reshape(1, -1)
        for model in self.models:
            model.forward.assert_called_once()
            np.testing.assert_allclose(model.forward.call_args.args[0], expected)

    def test_forecast_rejects_inconsistent_history_and_date(self):
        with patch.object(self.ensemble, "_get_trained_models", return_value=(self.models, None)):
            for options, message in (
                ({"region": "South"}, "другого региона"),
                ({"product_type": "organic"}, "другого типа"),
                ({"forecast_date": "2024-01-28"}, "на неделю позже"),
            ):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(ValueError, message):
                        self.ensemble.average_ensemble(self.history, **options)

        for model in self.models:
            model.forward.assert_not_called()

    def test_forecasts_reuse_training_data_and_train_each_model_group_once(self):
        bagging_models = [Mock(spec=NeuralNetwork) for _ in self.models]
        for model in bagging_models:
            model.forward.return_value = np.array([[0.1, 0.2, 0.7]])

        with patch.object(self.ensemble, "_create_models", side_effect=[self.models, bagging_models]) as create_models:
            self.parser.get_dataframe.assert_not_called()
            self.ensemble.average_ensemble(self.history)
            self.ensemble.weighted_average_ensemble(self.history)
            self.ensemble.bagging_ensemble(self.history)
            self.ensemble.bagging_ensemble(self.history)

        self.parser.get_dataframe.assert_called_once_with()
        self.assertEqual(create_models.call_count, 2)
        self.assertEqual(self.on_model_trained.call_count, len(self.models) + len(bagging_models))
        for model in self.models + bagging_models:
            model.train.assert_called_once()
