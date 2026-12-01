import numpy as np
from neural_network import NeuralNetwork, X, convert_text_to_vector, output_amount, topics, y


class Ensemble:
    def __init__(self):
        pass

    def _create_models(self, seed_offset=0):
        hidden_sizes = [4, 5, 6, 7, 8, 9, 10]
        models = []

        for index, hidden_size in enumerate(hidden_sizes):
            np.random.seed(seed_offset + index + 1)
            models.append(NeuralNetwork(input_size=X.shape[1], hidden_size=hidden_size, output_size=output_amount))

        return models

    def _train_models(self, models):
        for model in models:
            self._train_model(model, X, y)

    def _train_model(self, model, train_x, train_y, learning_rate=0.2, epoch_amount=1200):
        for _ in range(epoch_amount):
            model.forward(train_x)
            model.backward(train_y, learning_rate)

    def _train_bagging_models(self, models):
        row_amount = len(X)

        for index, model in enumerate(models):
            rng = np.random.default_rng(index + 1)
            sample_indexes = rng.choice(row_amount, size=row_amount, replace=True)
            self._train_model(model, X[sample_indexes], y[sample_indexes])

    def _train_boosting_models(self, models):
        row_amount = len(X)
        sample_weights = np.ones(row_amount) / row_amount
        model_weights = []

        for index, model in enumerate(models):
            rng = np.random.default_rng(index + 100)
            sample_indexes = rng.choice(row_amount, size=row_amount, replace=True, p=sample_weights)

            self._train_model(model, X[sample_indexes], y[sample_indexes])

            predictions = model.forward(X)
            predicted_indexes = np.argmax(predictions, axis=1)
            true_indexes = np.argmax(y, axis=1)
            mistakes = predicted_indexes != true_indexes
            weighted_error = np.sum(sample_weights[mistakes])
            weighted_error = np.clip(weighted_error, 1e-8, 1 - 1e-8)
            model_weight = 0.5 * np.log((1 - weighted_error) / weighted_error)

            model_weights.append(model_weight)
            sample_weights[mistakes] *= np.exp(model_weight)
            sample_weights[~mistakes] *= np.exp(-model_weight)
            sample_weights /= np.sum(sample_weights)

        return model_weights

    def _get_model_predictions(self, text, models):
        test_vector = self._convert_text_to_vector(text).reshape(1, -1)
        predictions = []

        for model in models:
            predictions.append(model.forward(test_vector)[0])

        return np.array(predictions)

    def _convert_text_to_vector(self, text):
        words = text.split()
        expanded_words = []

        for word in words:
            expanded_words.append(word)

        expanded_text = " ".join(expanded_words)

        return convert_text_to_vector(expanded_text)

    def _get_topic_by_probabilities(self, probabilities):
        topic_index = int(np.argmax(probabilities))

        return topics[topic_index], probabilities

    def average_ensemble(self, text):
        models = self._create_models()
        self._train_models(models)
        predictions = self._get_model_predictions(text, models)
        probabilities = np.mean(predictions, axis=0)

        return self._get_topic_by_probabilities(probabilities)

    def weighted_average_ensemble(self, text):
        models = self._create_models()
        self._train_models(models)
        predictions = self._get_model_predictions(text, models)
        weights = np.array([0.10, 0.11, 0.12, 0.14, 0.16, 0.18, 0.19])
        probabilities = np.average(predictions, axis=0, weights=weights)

        return self._get_topic_by_probabilities(probabilities)

    def bagging_ensemble(self, text):
        models = self._create_models(seed_offset=100)
        self._train_bagging_models(models)
        predictions = self._get_model_predictions(text, models)
        probabilities = np.mean(predictions, axis=0)

        return self._get_topic_by_probabilities(probabilities)

    def median_ensemble(self, text):
        models = self._create_models()
        self._train_models(models)
        predictions = self._get_model_predictions(text, models)
        probabilities = np.median(predictions, axis=0)
        probabilities = probabilities / np.sum(probabilities)

        return self._get_topic_by_probabilities(probabilities)

    def majority_vote_ensemble(self, text):
        models = self._create_models()
        self._train_models(models)
        predictions = self._get_model_predictions(text, models)
        predicted_indexes = np.argmax(predictions, axis=1)
        votes = np.zeros(output_amount)

        for predicted_index in predicted_indexes:
            votes[predicted_index] += 1

        probabilities = votes / np.sum(votes)

        return self._get_topic_by_probabilities(probabilities)

    def confidence_vote_ensemble(self, text):
        models = self._create_models()
        self._train_models(models)
        predictions = self._get_model_predictions(text, models)
        votes = np.zeros(output_amount)

        for prediction in predictions:
            predicted_index = int(np.argmax(prediction))
            votes[predicted_index] += prediction[predicted_index]

        probabilities = votes / np.sum(votes)

        return self._get_topic_by_probabilities(probabilities)

    def boosting_ensemble(self, text):
        models = self._create_models(seed_offset=200)
        model_weights = self._train_boosting_models(models)
        predictions = self._get_model_predictions(text, models)
        weights = np.array(model_weights)
        probabilities = np.average(predictions, axis=0, weights=weights)

        return self._get_topic_by_probabilities(probabilities)
