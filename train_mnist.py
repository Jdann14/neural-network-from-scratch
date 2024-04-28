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
