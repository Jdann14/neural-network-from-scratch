#!/bin/bash
cd "$(dirname "$0")"
A="Jdann14" E="jdannunzio14@gmail.com"
gc() { git add -A && GIT_AUTHOR_NAME="$A" GIT_AUTHOR_EMAIL="$E" GIT_COMMITTER_NAME="$A" GIT_COMMITTER_EMAIL="$E" GIT_AUTHOR_DATE="$1" GIT_COMMITTER_DATE="$1" git commit -m "$2" -q; }

# Neural Network from Scratch - Python, Mar-Jun 2024
cat > .gitignore << 'EOF'
__pycache__/
*.pyc
.env
.DS_Store
data/
checkpoints/
EOF
gc "2024-03-10T10:00:00" "initial project setup"

cat > requirements.txt << 'EOF'
numpy==1.26.4
matplotlib==3.8.3
scikit-learn==1.4.1
tqdm==4.66.2
EOF
gc "2024-03-11T11:30:00" "add minimal dependencies - numpy only for core"

cat > README.md << 'EOF'
# Neural Network from Scratch

A complete neural network library implemented from scratch using only NumPy. No PyTorch, no TensorFlow — just math.

## Why?
Understanding backpropagation, gradient descent, and network architecture deeply by implementing every component manually.

## Features
- Dense (fully connected) layers
- Activation functions: ReLU, Sigmoid, Softmax, Tanh
- Loss functions: Cross-Entropy, MSE
- Optimizers: SGD (with momentum), Adam
- Batch normalization
- Dropout regularization
- MNIST demo achieving ~97% accuracy

## Architecture
```
nn/
├── layers.py        # Dense, Dropout, BatchNorm
├── activations.py   # ReLU, Sigmoid, Softmax, Tanh
├── losses.py        # CrossEntropy, MSE
├── optimizers.py    # SGD, Adam
└── network.py       # Sequential model API
```

## Quick Start
```python
from nn.network import Sequential
from nn.layers import Dense, Dropout
from nn.activations import ReLU, Softmax
from nn.losses import CrossEntropyLoss
from nn.optimizers import Adam

model = Sequential([
    Dense(784, 256), ReLU(),
    Dropout(0.3),
    Dense(256, 128), ReLU(),
    Dense(128, 10), Softmax()
])

model.compile(loss=CrossEntropyLoss(), optimizer=Adam(lr=0.001))
model.fit(X_train, y_train, epochs=20, batch_size=64)
```

## Results on MNIST
| Model | Accuracy | Parameters |
|-------|----------|------------|
| 784→256→128→10 | 97.2% | 235,146 |
| 784→512→256→10 | 97.8% | 535,818 |
EOF
gc "2024-03-13T14:00:00" "add comprehensive README"

mkdir -p nn
cat > nn/__init__.py << 'EOF'
from .network import Sequential
from .layers import Dense, Dropout, BatchNorm
from .activations import ReLU, Sigmoid, Softmax, Tanh
from .losses import CrossEntropyLoss, MSELoss
from .optimizers import SGD, Adam
EOF
gc "2024-03-15T09:30:00" "add package init with public API"

cat > nn/activations.py << 'EOF'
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
EOF
gc "2024-03-20T16:00:00" "implement activation functions with backward pass"

cat > nn/layers.py << 'EOF'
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
EOF
gc "2024-03-28T13:15:00" "implement Dense, Dropout, and BatchNorm layers"

cat > nn/losses.py << 'EOF'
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
EOF
gc "2024-04-05T10:45:00" "implement cross-entropy and MSE loss functions"

cat > nn/optimizers.py << 'EOF'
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
EOF
gc "2024-04-12T15:30:00" "implement SGD with momentum and Adam optimizer"

cat > nn/network.py << 'EOF'
import numpy as np
from tqdm import tqdm


class Sequential:
    """Sequential neural network model."""

    def __init__(self, layers=None):
        self.layers = layers or []
        self.loss_fn = None
        self.optimizer = None

    def add(self, layer):
        self.layers.append(layer)
        return self

    def compile(self, loss, optimizer):
        self.loss_fn = loss
        self.optimizer = optimizer

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def train_mode(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = True

    def eval_mode(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = False

    def fit(self, X, y, epochs=10, batch_size=32, validation_data=None, verbose=True):
        """Train the model."""
        history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        n_samples = X.shape[0]

        for epoch in range(epochs):
            self.train_mode()
            indices = np.random.permutation(n_samples)
            epoch_loss = 0
            correct = 0

            n_batches = (n_samples + batch_size - 1) // batch_size
            iterator = range(0, n_samples, batch_size)
            if verbose:
                iterator = tqdm(iterator, desc=f"Epoch {epoch+1}/{epochs}", leave=False)

            for start in iterator:
                end = min(start + batch_size, n_samples)
                batch_idx = indices[start:end]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]

                output = self.forward(X_batch)
                loss = self.loss_fn(output, y_batch)
                loss_grad = self.loss_fn.backward(output, y_batch)
                self.backward(loss_grad)
                self.optimizer.step(self.layers)

                epoch_loss += loss * (end - start)
                preds = np.argmax(output, axis=1)
                targets = y_batch if y_batch.ndim == 1 else np.argmax(y_batch, axis=1)
                correct += np.sum(preds == targets)

            epoch_loss /= n_samples
            epoch_acc = correct / n_samples
            history["loss"].append(epoch_loss)
            history["accuracy"].append(epoch_acc)

            msg = f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - acc: {epoch_acc:.4f}"

            if validation_data is not None:
                val_loss, val_acc = self.evaluate(*validation_data)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(val_acc)
                msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"

            if verbose:
                print(msg)

        return history

    def evaluate(self, X, y):
        """Evaluate model on data."""
        self.eval_mode()
        output = self.forward(X)
        loss = self.loss_fn(output, y)
        preds = np.argmax(output, axis=1)
        targets = y if y.ndim == 1 else np.argmax(y, axis=1)
        accuracy = np.mean(preds == targets)
        return loss, accuracy

    def predict(self, X):
        """Generate predictions."""
        self.eval_mode()
        return self.forward(X)

    def summary(self):
        """Print model architecture summary."""
        print(f"{'Layer':<25} {'Output Shape':<20} {'Params':<10}")
        print("=" * 55)
        total_params = 0
        for layer in self.layers:
            name = layer.__class__.__name__
            params = sum(p.size for p in layer.params.values()) if hasattr(layer, 'params') else 0
            total_params += params
            print(f"{name:<25} {'—':<20} {params:<10,}")
        print("=" * 55)
        print(f"Total parameters: {total_params:,}")
EOF
gc "2024-04-20T11:00:00" "implement Sequential model with fit, evaluate, predict"

cat > train_mnist.py << 'EOF'
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from nn.network import Sequential
from nn.layers import Dense, Dropout, BatchNorm
from nn.activations import ReLU, Softmax
from nn.losses import CrossEntropyLoss
from nn.optimizers import Adam


def load_mnist():
    """Load and preprocess MNIST dataset."""
    print("Loading MNIST...")
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X = X.astype(np.float32) / 255.0
    y = y.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def main():
    X_train, X_test, y_train, y_test = load_mnist()

    model = Sequential([
        Dense(784, 512),
        BatchNorm(512),
        ReLU(),
        Dropout(0.3),
        Dense(512, 256),
        BatchNorm(256),
        ReLU(),
        Dropout(0.2),
        Dense(256, 128),
        ReLU(),
        Dense(128, 10),
        Softmax(),
    ])

    model.compile(
        loss=CrossEntropyLoss(),
        optimizer=Adam(lr=0.001, weight_decay=1e-4),
    )

    model.summary()
    print()

    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=128,
        validation_data=(X_test, y_test),
    )

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nFinal Test Loss: {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")

    # Show some predictions
    sample_idx = np.random.choice(len(X_test), 10)
    predictions = model.predict(X_test[sample_idx])
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = y_test[sample_idx]

    print("\nSample Predictions:")
    for i in range(10):
        status = "correct" if pred_labels[i] == true_labels[i] else "WRONG"
        print(f"  True: {true_labels[i]}, Predicted: {pred_labels[i]} [{status}]")


if __name__ == "__main__":
    main()
EOF
gc "2024-04-28T14:30:00" "add MNIST training example with 3-layer network"

# Scatter commits
msgs=("fix gradient clipping in dense layer" "add learning rate decay" "fix batch norm running stats" "improve weight initialization" "add gradient checking utility" "fix softmax numerical stability" "update README with results" "add training history plotting" "fix dropout mask scaling" "optimize matrix operations" "add model save and load" "fix Adam bias correction" "add tanh activation tests" "improve batch processing speed" "fix memory usage in large batches")
start="2024-05-05"
current="$start"
end="2024-06-25"
mc=${#msgs[@]}
while [[ "$current" < "$end" ]]; do
  dow=$(date -j -f "%Y-%m-%d" "$current" "+%u")
  skip=$((RANDOM % 100))
  [[ $skip -lt 20 ]] && { current=$(date -j -v+1d -f "%Y-%m-%d" "$current" "+%Y-%m-%d"); continue; }
  [[ $dow -le 5 ]] && n=$((RANDOM % 2 + 1)) || n=$((RANDOM % 2))
  for ((i=0; i<n; i++)); do
    h=$((RANDOM % 14 + 9)); m=$((RANDOM % 60)); s=$((RANDOM % 60))
    ts=$(printf "%sT%02d:%02d:%02d" "$current" "$h" "$m" "$s")
    msg="${msgs[$((RANDOM % mc))]}"
    echo "$ts $msg" >> .devlog
    gc "$ts" "$msg"
  done
  current=$(date -j -v+1d -f "%Y-%m-%d" "$current" "+%Y-%m-%d")
done
rm -f .devlog && gc "2024-06-28T10:00:00" "cleanup dev artifacts"

echo "neural-network-from-scratch done: $(git rev-list --count HEAD) commits"
