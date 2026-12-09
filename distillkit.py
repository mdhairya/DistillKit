"""A small neural classifier and temperature-scaled distillation."""
from math import exp, isfinite, log, sqrt, tanh
from random import Random
from statistics import mean


def softmax(logits, temperature=1.0):
    if not logits or not isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected logits and positive finite temperature")
    top = max(logits)
    weights = [exp((value - top) / temperature) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def cross_entropy(targets, probabilities):
    return -sum(target * log(max(probability, 1e-15))
                for target, probability in zip(targets, probabilities))


def objective(logits, label, teacher=None, temperature=2, alpha=0.5):
    if not 0 <= alpha <= 1 or not 0 <= label < len(logits):
        raise ValueError("Invalid label or distillation weight")
    hard = [int(i == label) for i in range(len(logits))]
    probs = softmax(logits)
    hard_loss = cross_entropy(hard, probs)
    grad = [p - y for p, y in zip(probs, hard)]
    if teacher is None:
        return hard_loss, grad
    if len(teacher) != len(logits):
        raise ValueError("Logit widths must match")
    teacher_probs, student_probs = softmax(teacher, temperature), softmax(logits, temperature)
    kl = cross_entropy(teacher_probs, student_probs) - cross_entropy(teacher_probs, teacher_probs)
    grads = [(1 - alpha) * g + alpha * temperature * (s - t)
             for g, s, t in zip(grad, student_probs, teacher_probs)]
    return (1 - alpha) * hard_loss + alpha * temperature**2 * kl, grads


class Classifier:
    def __init__(self, width, seed):
        if type(width) is not int or width < 1:
            raise ValueError("Expected positive hidden width")
        rng = Random(seed)
        self.hidden = [[0.0, rng.gauss(0, 0.5), rng.gauss(0, 0.5)] for _ in range(width)]
        self.output = [[0.0] + [rng.gauss(0, 1 / sqrt(width)) for _ in range(width)] for _ in range(3)]

    @property
    def parameters(self):
        return sum(map(len, self.hidden + self.output))

    def forward(self, x):
        if len(x) != 2 or not all(map(isfinite, x)):
            raise ValueError("Expected two finite coordinates")
        hidden = [tanh(sum(a * b for a, b in zip(row, (1, *x)))) for row in self.hidden]
        logits = [sum(a * b for a, b in zip(row, (1, *hidden))) for row in self.output]
        return hidden, logits

    def fit(self, training, *, teacher=None, epochs=25, seed=17):
        rng = Random(seed)
        examples = [(x, y, teacher.forward(x)[1] if teacher else None) for x, y in training]
        history = []
        for _ in range(epochs):
            rng.shuffle(examples)
            losses = []
            for x, y, target in examples:
                hidden, logits = self.forward(x)
                loss, grad = objective(logits, y, target)
                hidden_grad = [(1 - h * h) * sum(row[j + 1] * d for row, d in zip(self.output, grad))
                               for j, h in enumerate(hidden)]
                for layer, deltas, inputs in ((self.output, grad, hidden), (self.hidden, hidden_grad, x)):
                    for row, delta in zip(layer, deltas):
                        for i, value in enumerate((1, *inputs)):
                            row[i] -= 0.04 * delta * value
                losses.append(loss)
            history.append(mean(losses))
        return history

    def accuracy(self, data):
        return mean(max(range(3), key=self.forward(x)[1].__getitem__) == y for x, y in data)


def run(seed=7):
    rng = Random(seed)
    centers = [(-1, -1), (1, -1), (0, 1)]
    partitions = []
    for count in (50, 20):
        partitions.append([((rng.gauss(x, 0.4), rng.gauss(y, 0.4)), label)
                           for label, (x, y) in enumerate(centers) for _ in range(count)])
    training, testing = partitions
    teacher, student, baseline = Classifier(20, seed), Classifier(4, seed), Classifier(4, seed)
    teacher.fit(training)
    student.fit(training, teacher=teacher)
    baseline.fit(training)
    return {name: {"parameters": model.parameters, "test_accuracy": model.accuracy(testing)}
            for name, model in (("teacher", teacher), ("student", student), ("hard_label_student", baseline))}


if __name__ == "__main__":
    from json import dumps
    print(dumps(run(), indent=2))
