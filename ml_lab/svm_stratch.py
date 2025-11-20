import numpy as np
from cvxopt import matrix, solvers

class HardMarginSVM:
    def __init__(self):
        self.w = None
        self.b = None
        self.alpha = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Convert y to float type with values in {-1, +1}
        y = y.astype(float)
        y[y == 0] = -1

        # Gram matrix K = Xi·Xj
        K = np.dot(X, X.T)

        # QP parameters for:  (1/2)x^T P x + q^T x
        P = matrix(np.outer(y, y) * K)
        # min Summatation alpha[i]
        q = matrix(-np.ones(n_samples))

        G = matrix(-np.eye(n_samples))
        # α >= 0 → -α ≤ 0
        h = matrix(np.zeros(n_samples))
        
        A = matrix(y.reshape(1, -1))
        b = matrix(np.zeros(1))

        solvers.options['show_progress'] = False
        solution = solvers.qp(P, q, G, h, A, b)
        print("solution", solution)
        alphas = np.ravel(solution['x'])
        print("alphas", alphas)
        self.alpha = alphas
    
        # Compute weight vector
        self.w = np.sum((alphas * y)[:, None] * X, axis=0)
        print("weights", self.w)

        # Compute bias using any support vector (alpha > 1e-6)
        idx = np.where(alphas > 1e-6)[0][0]
        self.b = y[idx] - np.dot(self.w, X[idx])

    def predict(self, X):
        return np.sign(np.dot(X, self.w) + self.b)


if __name__ == "__main__":
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [8, 8],
        [9, 8],
        [9, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])  # Convert to 0/1
    y = np.where(y == 0, -1, 1)

    svm = HardMarginSVM()
    svm.fit(X, y)

    print("Weights:", svm.w)
    print("Bias:", svm.b)

    preds = svm.predict(X)
    print("Predictions:", preds)
