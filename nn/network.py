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
