class Perceptron:
    def __init__(self, w1, w2, bias, lr=0.5, threshold=1):
        self.w1 = w1
        self.w2 = w2
        self.bias = bias
        self.lr = lr
        self.threshold = threshold

    def activation(self, x):
        return 1 if x >= self.threshold else 0

    def predict(self, x1, x2):
        net = x1 * self.w1 + x2 * self.w2 + self.bias
        return self.activation(net)

    def train(self, X, Y):
        epoch = 1
        while True:
            print(f"\nEpoch {epoch}")
            error_count = 0

            for i in range(len(X)):
                x1, x2 = X[i]
                target = Y[i]
                output = self.predict(x1, x2)
                error = target - output

                print(f"Input: {X[i]}, Target: {target}, Predicted: {output}, Error: {error}")

                # Weight update rule
                self.w1 += self.lr * error * x1
                self.w2 += self.lr * error * x2
                self.bias += self.lr * error

                if error != 0:
                    error_count += 1

                print(f"Updated weights: w1={self.w1:.3f}, w2={self.w2:.3f}, bias={self.bias:.3f}")

            # Stop when converged
            if error_count == 0:
                print("\nConverged!")
                break

            epoch += 1


# -------------------------
# Task 1: AND Gate
# -------------------------

print("==== AND GATE TRAINING ====\n")

X_and = [(0,0), (0,1), (1,0), (1,1)]
Y_and = [0, 0, 0, 1]

and_gate = Perceptron(w1=1.2, w2=0.6, bias=1, lr=0.5, threshold=1)
and_gate.train(X_and, Y_and)


# -------------------------
# Task 2: OR Gate
# -------------------------

print("\n\n==== OR GATE TRAINING ====\n")

X_or = [(0,0), (0,1), (1,0), (1,1)]
Y_or = [0, 1, 1, 1]

or_gate = Perceptron(w1=0.7, w2=1.3, bias=0.5, lr=0.5, threshold=1)
or_gate.train(X_or, Y_or)
