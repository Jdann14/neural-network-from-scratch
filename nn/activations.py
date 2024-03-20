import numpy as np


class Activation:
    """Base class for activation functions."""

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)


class ReLU(Activation):
    """Rectified Linear Unit: max(0, x)"""

    def forward(self, x):
        self.input = x
        return np.maximum(0, x)

    def backward(self, grad):
        return grad * (self.input > 0).astype(float)


class Sigmoid(Activation):
    """Sigmoid: 1 / (1 + exp(-x))"""

    def forward(self, x):
        self.output = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return self.output

    def backward(self, grad):
        return grad * self.output * (1 - self.output)


class Tanh(Activation):
    """Hyperbolic tangent activation."""

    def forward(self, x):
        self.output = np.tanh(x)
        return self.output

    def backward(self, grad):
        return grad * (1 - self.output ** 2)


class Softmax(Activation):
    """Softmax for multi-class classification output."""

    def forward(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        self.output = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self.output

    def backward(self, grad):
        # When used with cross-entropy, gradient is simplified
        return grad
