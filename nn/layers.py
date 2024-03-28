import numpy as np


class Layer:
    """Base class for all layers."""

    def __init__(self):
        self.params = {}
        self.grads = {}
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)


class Dense(Layer):
    """Fully connected layer: y = xW + b"""

    def __init__(self, in_features, out_features):
        super().__init__()
        # He initialization for ReLU networks
        scale = np.sqrt(2.0 / in_features)
        self.params["W"] = np.random.randn(in_features, out_features) * scale
        self.params["b"] = np.zeros((1, out_features))

    def forward(self, x):
        self.input = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        self.grads["W"] = self.input.T @ grad
        self.grads["b"] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.params["W"].T


class Dropout(Layer):
    """Dropout regularization layer."""

    def __init__(self, rate=0.5):
        super().__init__()
        self.rate = rate
        self.mask = None

    def forward(self, x):
        if self.training:
            self.mask = (np.random.rand(*x.shape) > self.rate).astype(float)
            return x * self.mask / (1 - self.rate)  # inverted dropout
        return x

    def backward(self, grad):
        if self.training:
            return grad * self.mask / (1 - self.rate)
        return grad


class BatchNorm(Layer):
    """Batch normalization layer."""

    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.params["gamma"] = np.ones((1, num_features))
        self.params["beta"] = np.zeros((1, num_features))
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))

    def forward(self, x):
        if self.training:
            self.mean = np.mean(x, axis=0, keepdims=True)
            self.var = np.var(x, axis=0, keepdims=True)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.var
        else:
            self.mean = self.running_mean
            self.var = self.running_var

        self.x_norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        self.input = x
        return self.params["gamma"] * self.x_norm + self.params["beta"]

    def backward(self, grad):
        n = grad.shape[0]
        self.grads["gamma"] = np.sum(grad * self.x_norm, axis=0, keepdims=True)
        self.grads["beta"] = np.sum(grad, axis=0, keepdims=True)

        dx_norm = grad * self.params["gamma"]
        dvar = np.sum(dx_norm * (self.input - self.mean) * -0.5 * (self.var + self.eps) ** (-1.5), axis=0, keepdims=True)
        dmean = np.sum(dx_norm * -1 / np.sqrt(self.var + self.eps), axis=0, keepdims=True)

        dx = dx_norm / np.sqrt(self.var + self.eps) + dvar * 2 * (self.input - self.mean) / n + dmean / n
        return dx
