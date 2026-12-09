import unittest
from distillkit import objective, run, softmax


class DistillationTests(unittest.TestCase):
    def test_stable_softmax(self):
        self.assertAlmostEqual(sum(softmax([10000, 10001])), 1)
        self.assertGreater(softmax([0, 2], 10)[0], softmax([0, 2])[0])

    def test_mixed_loss_gradients(self):
        logits = [0.9, -0.3, 1.2]
        teacher = [-0.1, 0.7, 0.4]
        _, grad = objective(logits, 1, teacher)
        for i, value in enumerate(grad):
            h = 1e-5
            plus, minus = logits.copy(), logits.copy()
            plus[i] += h
            minus[i] -= h
            numerical = (objective(plus, 1, teacher)[0] - objective(minus, 1, teacher)[0]) / (2 * h)
            self.assertAlmostEqual(value, numerical, places=7)

    def test_seeded_experiment(self):
        result = run()
        self.assertLess(result["student"]["parameters"], result["teacher"]["parameters"])
        self.assertGreater(result["student"]["test_accuracy"], 0.85)
