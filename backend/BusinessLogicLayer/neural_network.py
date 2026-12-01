import numpy as np

from DataAccessLayer.data_parser import DATE_COLUMN, HISTORY_COLUMNS, SERIES_COLUMNS, TARGET_COLUMN, WEEK


DEMAND_LEVELS = ("низкий", "средний", "высокий")
topics = DEMAND_LEVELS
output_amount = len(DEMAND_LEVELS)


def convert_history_to_vector(history):
    """Преобразует историю, упорядоченную по дате, в числовой вектор."""
    values = history[HISTORY_COLUMNS].to_numpy(dtype=float)
    return np.log1p(values).ravel()


def prepare_training_data(data_frame, validation_start, weeks=12):
    """Возвращает признаки и метки только для недель до начала валидации."""
    if weeks < 1:
        raise ValueError("Количество недель должно быть положительным.")

    training_data = data_frame.loc[data_frame[DATE_COLUMN] < validation_start]
    vectors, labels = [], []

    for _, series in training_data.groupby(SERIES_COLUMNS):
        series = series.sort_values(DATE_COLUMN)
        thresholds = np.quantile(series[TARGET_COLUMN], [1 / 3, 2 / 3])
        runs = series[DATE_COLUMN].diff().ne(WEEK).cumsum()

        for _, run in series.groupby(runs):
            target_volumes = run[TARGET_COLUMN].to_numpy()
            for index in range(weeks, len(run)):
                vectors.append(convert_history_to_vector(run.iloc[index - weeks:index]))
                labels.append(np.searchsorted(thresholds, target_volumes[index]))

    if not vectors:
        raise ValueError("Недостаточно последовательных недель для подготовки примеров.")

    return np.stack(vectors), np.eye(output_amount)[labels]


def apply_softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

class Layer:
    def __init__(self, input_size, output_size):
        self.weight = np.random.randn(input_size, output_size) * 0.1
        self.bias = np.zeros((1, output_size))

    def forward(self, x):
        self.x = x

        return x @ self.weight + self.bias

    def backward(self, gradient, lr):
        self.weight -= lr * self.x.T @ gradient
        self.bias -= lr * np.sum(gradient, axis=0, keepdims=True)

        return gradient @ self.weight.T

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.hidden_layer = Layer(input_size, hidden_size)
        self.output_layer = Layer(hidden_size, output_size)

    def forward(self, x):
        self.h = self.hidden_layer.forward(x)
        self.o = self.output_layer.forward(self.h)
        self.softmax_result = apply_softmax(self.o)

        return self.softmax_result

    def backward(self, y, lr):
        grad = (self.softmax_result - y) / len(y)
        grad = self.output_layer.backward(grad, lr)

        self.hidden_layer.backward(grad, lr)
