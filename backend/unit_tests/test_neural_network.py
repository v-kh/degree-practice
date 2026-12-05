from unittest import TestCase

import numpy as np

from BusinessLogicLayer.neural_network import NeuralNetwork


class NeuralNetworkTests(TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.network = NeuralNetwork(input_size=2, hidden_size=2, output_size=3)
        self.network.hidden_layer.weight[:] = np.eye(2)
        self.network.hidden_layer.bias[:] = [[1, -1]]
        self.network.output_layer.weight[:] = [[1, 0, -1], [0, 1, 1]]
        self.network.output_layer.bias[:] = [[0, 1, 0]]

    def test_forward_returns_softmax_probabilities_for_each_row(self):
        probabilities = self.network.forward(np.array([[1, 2], [0, 0]]))

        exp_logits = np.exp([[2, 2, -1], [1, 0, -2]])
        expected = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(probabilities, expected)
        np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1])

    def test_forward_stays_finite_for_large_logits(self):
        probabilities = self.network.forward(np.array([[1000, 0], [-1000, 0]]))

        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities, [[1, 0, 0], [0, 0, 1]])

    def test_backward_updates_both_layers(self):
        self.network.hidden_layer.weight.fill(0)
        self.network.hidden_layer.bias.fill(0)
        self.network.output_layer.weight[:] = [[1, 0, -1], [0, 1, -1]]
        self.network.output_layer.bias.fill(0)
        self.network.forward(np.array([[1, 2]]))

        self.network.backward(np.array([[1, 0, 0]]), lr=0.3)

        np.testing.assert_allclose(self.network.hidden_layer.weight, [[0.3, 0], [0.6, 0]], atol=1e-12)
        np.testing.assert_allclose(self.network.hidden_layer.bias, [[0.3, 0]], atol=1e-12)
        np.testing.assert_allclose(self.network.output_layer.weight, [[1, 0, -1], [0, 1, -1]])
        np.testing.assert_allclose(self.network.output_layer.bias, [[0.2, -0.1, -0.1]])

    def test_train_improves_predictions_on_separable_examples(self):
        inputs = np.array([[-2, 0], [2, 0]])
        labels = np.array([0, 2])
        targets = np.eye(3)[labels]
        rows = np.arange(len(labels))
        before = self.network.forward(inputs)[rows, labels]

        self.network.train(inputs, targets, learning_rate=0.05, epoch_amount=100)

        after = self.network.forward(inputs)
        np.testing.assert_array_equal(after.argmax(axis=1), labels)
        self.assertTrue((after[rows, labels] > before).all())
