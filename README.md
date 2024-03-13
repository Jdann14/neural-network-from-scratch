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
