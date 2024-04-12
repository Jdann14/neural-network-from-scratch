import numpy as np


class Optimizer:
    """Base class for optimizers."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, layers):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum."""

    def __init__(self, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = {}

    def step(self, layers):
        for i, layer in enumerate(layers):
            if not hasattr(layer, 'params'):
                continue
            for name, param in layer.params.items():
                if name not in layer.grads:
                    continue

                key = (i, name)
                grad = layer.grads[name]

                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param

                if self.momentum > 0:
                    if key not in self.velocities:
                        self.velocities[key] = np.zeros_like(param)
                    self.velocities[key] = self.momentum * self.velocities[key] - self.lr * grad
                    layer.params[name] += self.velocities[key]
                else:
                    layer.params[name] -= self.lr * grad


class Adam(Optimizer):
    """Adam optimizer with bias correction."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, layers):
        self.t += 1

        for i, layer in enumerate(layers):
            if not hasattr(layer, 'params'):
                continue
            for name, param in layer.params.items():
                if name not in layer.grads:
                    continue

                key = (i, name)
                grad = layer.grads[name]

                if self.weight_decay > 0:
                    grad = grad + self.weight_decay * param

                if key not in self.m:
                    self.m[key] = np.zeros_like(param)
                    self.v[key] = np.zeros_like(param)

                self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
                self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad ** 2

                m_hat = self.m[key] / (1 - self.beta1 ** self.t)
                v_hat = self.v[key] / (1 - self.beta2 ** self.t)

                layer.params[name] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
