import numpy as np

class DecisionTreeClassifierScratch:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return 1 - np.sum(p ** 2)

    def best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_gain = 0

        current_gini = self.gini(y)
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

                # Weighted Gini
                g_left = self.gini(y_left)
                g_right = self.gini(y_right)

                gain = current_gini - (
                    (len(y_left) / len(y)) * g_left +
                    (len(y_right) / len(y)) * g_right
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = t

        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        # Stopping conditions
        if (
            len(np.unique(y)) == 1 or
            len(y) < self.min_samples_split or
            (self.max_depth is not None and depth >= self.max_depth)
        ):
            return np.bincount(y).argmax()

        feature, threshold, gain = self.best_split(X, y)

        if gain == 0:
            return np.bincount(y).argmax()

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
X = np.array([[2,3],[1,1],[3,2],[2,1]])
y = np.array([1,0,1,0])

tree = DecisionTreeClassifierScratch(max_depth=3)
tree.fit(X, y)

print(tree.predict([[2,2],[1,1]]))
