import numpy as np


class Loss:
    """Base class for loss functions."""

    def forward(self, predicted, target):
        raise NotImplementedError

    def backward(self, predicted, target):
        raise NotImplementedError

    def __call__(self, predicted, target):
        return self.forward(predicted, target)


class CrossEntropyLoss(Loss):
    """Categorical cross-entropy loss for multi-class classification."""

    def forward(self, predicted, target):
        eps = 1e-12
        predicted = np.clip(predicted, eps, 1 - eps)
        n = predicted.shape[0]

        if target.ndim == 1:
            # Sparse labels
            log_likelihood = -np.log(predicted[np.arange(n), target])
        else:
            # One-hot labels
            log_likelihood = -np.sum(target * np.log(predicted), axis=1)

        return np.mean(log_likelihood)

    def backward(self, predicted, target):
        eps = 1e-12
        predicted = np.clip(predicted, eps, 1 - eps)
        n = predicted.shape[0]

        if target.ndim == 1:
            grad = predicted.copy()
            grad[np.arange(n), target] -= 1
        else:
            grad = predicted - target

        return grad / n


class MSELoss(Loss):
    """Mean squared error loss for regression."""

    def forward(self, predicted, target):
        return np.mean((predicted - target) ** 2)

    def backward(self, predicted, target):
        n = predicted.shape[0]
        return 2 * (predicted - target) / n
