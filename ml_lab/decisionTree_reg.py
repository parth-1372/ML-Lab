import numpy as np

class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def mse(self, y):
        return np.mean((y - np.mean(y)) ** 2)

    def best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_loss = float("inf")

        n_samples, n_features = X.shape

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])

            for t in thresholds:
                left_idx = X[:, feature] <= t
                right_idx = X[:, feature] > t

                if left_idx.sum() == 0 or right_idx.sum() == 0:
                    continue

                y_left = y[left_idx]
                y_right = y[right_idx]

                mse_left = self.mse(y_left)
                mse_right = self.mse(y_right)

                total_mse = (
                    (len(y_left) / len(y)) * mse_left +
                    (len(y_right) / len(y)) * mse_right
                )

                if total_mse < best_loss:
                    best_loss = total_mse
                    best_feature = feature
                    best_threshold = t

        return best_feature, best_threshold, best_loss

    def build_tree(self, X, y, depth=0):
        if (
            len(y) < self.min_samples_split or
            (self.max_depth is not None and depth >= self.max_depth)
        ):
            return float(np.mean(y))

        feature, threshold, loss = self.best_split(X, y)

        if feature is None:
            return float(np.mean(y))

        left_idx = X[:, feature] <= threshold
        right_idx = X[:, feature] > threshold

        return {
            "feature": feature,
            "threshold": threshold,
            "left": self.build_tree(X[left_idx], y[left_idx], depth + 1),
            "right": self.build_tree(X[right_idx], y[right_idx], depth + 1),
        }

    def fit(self, X, y):
        self.tree = self.build_tree(np.array(X), np.array(y))

    def predict_one(self, x, tree):
        if not isinstance(tree, dict):
            return tree
        if x[tree["feature"]] <= tree["threshold"]:
            return self.predict_one(x, tree["left"])
        else:
            return self.predict_one(x, tree["right"])

    def predict(self, X):
        return np.array([self.predict_one(x, self.tree) for x in X])
X = np.array([[1],[2],[3],[4],[5]])
y = np.array([1,2,1.3,3.5,3])

reg = DecisionTreeRegressorScratch(max_depth=3)
reg.fit(X, y)

print(reg.predict([[2],[4]]))
