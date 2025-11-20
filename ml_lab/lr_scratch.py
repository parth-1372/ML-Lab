import numpy as np

class LinearRegressionScratch:
    def __init__(self, method="normal", lr=0.01, epochs=1000):
        """
        Linear Regression from scratch.
        method : "normal" or "gd"
        lr     : learning rate (for GD)
        epochs : number of iterations (for GD)
        """
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.w = None

    def add_bias(self, X):
        """Adds a column of 1s for the bias term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        """
        Train Linear Regression using selected method.
        """
        y = y.reshape(-1, 1)    # ensure column vector
        X_b = self.add_bias(X)

        if self.method == "normal":
            # Normal Equation: w = (X^T X)^(-1) X^T y
            self.w = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

        elif self.method == "gd":
            # Gradient Descent
            m, n = X_b.shape
            self.w = np.zeros((n, 1))   # initialize weights

            for _ in range(self.epochs):
                y_pred = X_b @ self.w
                gradient = (1/m) * (X_b.T @ (y_pred - y))
                self.w -= self.lr * gradient

        else:
            raise ValueError("method must be 'normal' or 'gd'")

    def predict(self, X):
        X_b = self.add_bias(X)
        return X_b @ self.w

    def mse(self, y_true, y_pred):
        """Mean Squared Error."""
        return np.mean((y_true - y_pred)**2)


# ---------------------------------------------------------
# Example usage
# ---------------------------------------------------------
if __name__ == "__main__":
    # Simple dataset: y = 2x
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    # --------------------- Normal Equation ---------------------
    model_ne = LinearRegressionScratch(method="normal")
    model_ne.fit(X, y)
    pred_ne = model_ne.predict(np.array([[6]]))

    print("Normal Equation Weights:\n", model_ne.w)
    print("Prediction for x=6:", pred_ne[0][0])

    # --------------------- Gradient Descent ---------------------
    model_gd = LinearRegressionScratch(method="gd", lr=0.1, epochs=1000)
    model_gd.fit(X, y)
    pred_gd = model_gd.predict(np.array([[6]]))

    print("\nGradient Descent Weights:\n", model_gd.w)
    print("Prediction for x=6:", pred_gd[0][0])
