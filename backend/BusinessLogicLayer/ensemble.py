from threading import Lock

import numpy as np
from pandas import Timestamp

from DataAccessLayer.data_parser import DATE_COLUMN, WEEK, DataParser
from BusinessLogicLayer.neural_network import (
    DEMAND_LEVELS,
    NeuralNetwork,
    convert_history_to_vector,
    output_amount,
    prepare_training_data,
)

HIDDEN_SIZES = (4, 5, 6, 7, 8, 9, 10)
TRAINING_MODEL_COUNT = len(HIDDEN_SIZES) * 3


class Ensemble:
    # Создает отдельный кэш обучающих данных и моделей для этого ансамбля.
    def __init__(self, data_parser=None, on_model_trained=None):
        self.data_parser = data_parser if data_parser is not None else DataParser()
        self.on_model_trained = on_model_trained
        self._training_data = None
        self._trained_models = {}
        self._model_lock = Lock()

    # Обучает нужную группу моделей при первом обращении и сохраняет ее для следующих прогнозов.
    def _get_trained_models(self, train_models, seed_offset=0):
        with self._model_lock:
            if seed_offset not in self._trained_models:
                if self._training_data is None:
                    self._training_data = prepare_training_data(self.data_parser.get_dataframe())

                train_x, train_y = self._training_data
                models = self._create_models(train_x.shape[1], seed_offset)
                weights = train_models(models, train_x, train_y)
                self._trained_models[seed_offset] = models, weights

            return self._trained_models[seed_offset]

    # Создает сети с разным размером скрытого слоя и задает начальное значение генератора для каждой.
    def _create_models(self, input_size, seed_offset=0):
        models = []

        for index, hidden_size in enumerate(HIDDEN_SIZES):
            np.random.seed(seed_offset + index + 1)
            models.append(NeuralNetwork(input_size=input_size, hidden_size=hidden_size, output_size=output_amount))

        return models

    def _train_models(self, models, train_x, train_y):
        for model in models:
            self._train_model(model, train_x, train_y)

    # Выполняет прямой и обратный проходы на каждой эпохе, затем сообщает о готовности модели.
    def _train_model(self, model, train_x, train_y, learning_rate=0.001, epoch_amount=1200):
        for _ in range(epoch_amount):
            model.forward(train_x)
            model.backward(train_y, learning_rate)
        if self.on_model_trained is not None:
            self.on_model_trained()

    # Для каждой сети собирает случайную выборку с возвращением и обучает сеть на ней.
    def _train_bagging_models(self, models, train_x, train_y):
        row_amount = len(train_x)

        for index, model in enumerate(models):
            rng = np.random.default_rng(index + 1)
            sample_indexes = rng.choice(row_amount, size=row_amount, replace=True)
            self._train_model(model, train_x[sample_indexes], train_y[sample_indexes])

    # Обучает модели по очереди. По ошибке каждой модели рассчитывает ее вес и меняет веса примеров.
    def _train_boosting_models(self, models, train_x, train_y):
        row_amount = len(train_x)
        sample_weights = np.ones(row_amount) / row_amount
        model_weights = []

        for index, model in enumerate(models):
            rng = np.random.default_rng(index + 100)
            sample_indexes = rng.choice(row_amount, size=row_amount, replace=True, p=sample_weights)

            self._train_model(model, train_x[sample_indexes], train_y[sample_indexes])

            predictions = model.forward(train_x)
            predicted_indexes = np.argmax(predictions, axis=1)
            true_indexes = np.argmax(train_y, axis=1)
            mistakes = predicted_indexes != true_indexes
            weighted_error = np.sum(sample_weights[mistakes])
            weighted_error = np.clip(weighted_error, 1e-8, 1 - 1e-8)
            model_weight = 0.5 * np.log((1 - weighted_error) / weighted_error)

            model_weights.append(model_weight)
            sample_weights[mistakes] *= np.exp(model_weight)
            sample_weights[~mistakes] *= np.exp(-model_weight)
            sample_weights /= np.sum(sample_weights)

        return model_weights

    # Проверяет параметры прогноза и получает вероятности уровней спроса от каждой сети.
    def _get_model_predictions(self, history, models, region, product_type, forecast_date):
        if region is not None and not history["region"].eq(region).all():
            raise ValueError("История продаж содержит записи другого региона.")
        if product_type is not None and not history["type"].eq(product_type).all():
            raise ValueError("История продаж содержит записи другого типа авокадо.")

        vector = convert_history_to_vector(history).reshape(1, -1)
        if forecast_date is not None:
            next_week = history[DATE_COLUMN].iloc[-1] + WEEK
            if Timestamp(forecast_date) != next_week:
                raise ValueError("Дата прогноза должна быть на неделю позже последней записи.")

        predictions = []
        with self._model_lock:
            for model in models:
                predictions.append(model.forward(vector)[0])

        return np.array(predictions)

    def _get_demand_level(self, probabilities):
        level_index = int(np.argmax(probabilities))

        return DEMAND_LEVELS[level_index], probabilities

    # Усредняет вероятности всех моделей с одинаковым весом.
    def average_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_models)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        probabilities = np.mean(predictions, axis=0)

        return self._get_demand_level(probabilities)

    # Усредняет прогнозы моделей с заранее заданными весами.
    def weighted_average_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_models)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        weights = np.array([0.10, 0.11, 0.12, 0.14, 0.16, 0.18, 0.19])
        probabilities = np.average(predictions, axis=0, weights=weights)

        return self._get_demand_level(probabilities)

    # Усредняет прогнозы моделей, которые обучались на разных случайных выборках.
    def bagging_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_bagging_models, seed_offset=100)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        probabilities = np.mean(predictions, axis=0)

        return self._get_demand_level(probabilities)

    # Берет медиану по каждому уровню спроса и нормирует результат до суммы в единицу.
    def median_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_models)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        probabilities = np.median(predictions, axis=0)
        probabilities = probabilities / np.sum(probabilities)

        return self._get_demand_level(probabilities)

    # Каждая модель голосует за наиболее вероятный уровень. Доля голосов определяет итоговую вероятность.
    def majority_vote_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_models)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        predicted_indexes = np.argmax(predictions, axis=1)
        votes = np.zeros(output_amount)

        for predicted_index in predicted_indexes:
            votes[predicted_index] += 1

        probabilities = votes / np.sum(votes)

        return self._get_demand_level(probabilities)

    # Взвешивает голос каждой сети по ее уверенности в выбранном уровне спроса.
    def confidence_vote_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, _ = self._get_trained_models(self._train_models)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        votes = np.zeros(output_amount)

        for prediction in predictions:
            predicted_index = int(np.argmax(prediction))
            votes[predicted_index] += prediction[predicted_index]

        probabilities = votes / np.sum(votes)

        return self._get_demand_level(probabilities)

    # Учитывает положительные веса моделей бустинга. Если таких весов нет, берет обычное среднее.
    def boosting_ensemble(self, history, region=None, product_type=None, forecast_date=None):
        models, model_weights = self._get_trained_models(self._train_boosting_models, seed_offset=200)
        predictions = self._get_model_predictions(history, models, region, product_type, forecast_date)
        weights = np.maximum(model_weights, 0)
        if not np.any(weights):
            weights = None
        probabilities = np.average(predictions, axis=0, weights=weights)

        return self._get_demand_level(probabilities)
