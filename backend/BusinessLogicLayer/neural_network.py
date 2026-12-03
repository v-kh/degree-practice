import numpy as np

from DataAccessLayer.data_parser import DATE_COLUMN, HISTORY_COLUMNS, SERIES_COLUMNS, TARGET_COLUMN, WEEK


DEMAND_LEVELS = ("низкий", "средний", "высокий")
topics = DEMAND_LEVELS
output_amount = len(DEMAND_LEVELS)
LEARNING_RATE = 0.001
EPOCH_COUNT = 1200


# Собирает признаки из среднего, разброса и последней записи после логарифмирования значений.
def convert_history_to_vector(history):
    """Кодирует всю историю фиксированным числом признаков."""
    if history.empty:
        raise ValueError("История продаж пуста.")

    values = np.log1p(history[HISTORY_COLUMNS].to_numpy(dtype=float))
    return np.concatenate((values.mean(axis=0), values.std(axis=0), values[-1]))


# Задает границы трех уровней спроса по квантилям каждой серии и собирает обучающие примеры.
def prepare_training_data(data_frame):
    """Для каждой целевой недели использует всю предшествующую историю пары."""
    vectors, labels = [], []

    for _, series in data_frame.groupby(SERIES_COLUMNS):
        series = series.sort_values(DATE_COLUMN)
        targets = series[TARGET_COLUMN].to_numpy()
        thresholds = np.quantile(targets, [1 / 3, 2 / 3])
        follows_previous_week = series[DATE_COLUMN].diff().eq(WEEK).to_numpy()

        for index in np.flatnonzero(follows_previous_week):
            vectors.append(convert_history_to_vector(series.iloc[:index]))
            labels.append(np.searchsorted(thresholds, targets[index]))

    if not vectors:
        raise ValueError("Недостаточно последовательных недель для подготовки примеров.")

    return np.stack(vectors), np.eye(output_amount)[labels]


# Перед вычислением экспонент вычитает максимум из каждой строки, чтобы избежать переполнения.
def apply_softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

class Layer:
    # Задает небольшие случайные веса и нулевые смещения.
    def __init__(self, input_size, output_size):
        self.weight = np.random.randn(input_size, output_size) * 0.1
        self.bias = np.zeros((1, output_size))

    # Сохраняет вход для обратного прохода и вычисляет выход слоя с учетом весов и смещений.
    def forward(self, x):
        self.x = x

        return x @ self.weight + self.bias

    # Обновляет веса и смещения слоя и возвращает градиент для предыдущего слоя.
    def backward(self, gradient, lr):
        self.weight -= lr * self.x.T @ gradient
        self.bias -= lr * np.sum(gradient, axis=0, keepdims=True)

        return gradient @ self.weight.T

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.hidden_layer = Layer(input_size, hidden_size)
        self.output_layer = Layer(hidden_size, output_size)

    # Пропускает данные через оба слоя и применяет softmax к выходным значениям.
    def forward(self, x):
        self.h = self.hidden_layer.forward(x)
        self.o = self.output_layer.forward(self.h)
        self.softmax_result = apply_softmax(self.o)

        return self.softmax_result

    # Вычисляет градиент по прогнозу и целевым меткам, затем передает его через оба слоя.
    def backward(self, y, lr):
        grad = (self.softmax_result - y) / len(y)
        grad = self.output_layer.backward(grad, lr)

        self.hidden_layer.backward(grad, lr)

    def train(self, x, y, learning_rate=LEARNING_RATE, epoch_amount=EPOCH_COUNT):
        for _ in range(epoch_amount):
            self.forward(x)
            self.backward(y, learning_rate)
