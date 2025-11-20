import numpy as np
from cvxopt import matrix, solvers

class SoftMarginSVM:
    def __init__(self, C=1.0):
        self.C = C
        self.w = None
        self.b = None
        self.alpha = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Labels must be {-1, +1}
        y = y.astype(float)
        y[y == 0] = -1

        # Gram matrix K = Xi · Xj
        K = np.dot(X, X.T)

        # P = y_i y_j (x_i · x_j)
        P = matrix(np.outer(y, y) * K)
        q = matrix(-np.ones(n_samples))

        # Soft-margin constraints: 0 ≤ α_i ≤ C
        G = matrix(np.vstack((-np.eye(n_samples), np.eye(n_samples))))
        h = matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)))

        # Equality constraint: sum(alpha_i y_i) = 0
        A = matrix(y.reshape(1, -1))
        b = matrix(np.zeros(1))

        solvers.options['show_progress'] = False
        solution = solvers.qp(P, q, G, h, A, b)

        # Extract alphas
        alphas = np.ravel(solution['x'])
        self.alpha = alphas

        # Compute weight vector
        self.w = np.sum((alphas * y)[:, None] * X, axis=0)

        # Compute bias using support vectors: 0 < alpha_i < C
        sv_mask = (alphas > 1e-6) & (alphas < self.C - 1e-6)
        idx = np.where(sv_mask)[0][0]    # pick any margin support vector

        self.b = y[idx] - np.dot(self.w, X[idx])

    def predict(self, X):
        return np.sign(np.dot(X, self.w) + self.b)


if __name__ == "__main__":
    # Sample dataset (same as hard-margin)
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [8, 8],
        [9, 8],
        [9, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])
    y = np.where(y == 0, -1, 1)

    svm = SoftMarginSVM(C=1.0)
    svm.fit(X, y)

    print("Weights:", svm.w)
    print("Bias:", svm.b)
    print("Predictions:", svm.predict(X))
