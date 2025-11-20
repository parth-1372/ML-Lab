import numpy as np

class SimplexMax:
    def __init__(self, c, A, b):
        """
        Maximize: Z = c^T x
        Subject to: A x <= b, x >= 0
        c: objective coefficients
        A: constraint matrix
        b: RHS vector
        """
        self.c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.b = np.array(b, dtype=float)
        self.m, self.n = self.A.shape

        # Create initial tableau
        self.tableau = self._create_tableau()

    def _create_tableau(self):
        # Add slack variables (identity matrix)
        slack = np.eye(self.m)

        # Tableau size: (m+1) rows, (n+m+1) columns
        tableau = np.zeros((self.m + 1, self.n + self.m + 1))

        # Fill constraints
        tableau[:-1, :self.n] = self.A
        tableau[:-1, self.n:self.n + self.m] = slack
        tableau[:-1, -1] = self.b

        # Objective function row
        tableau[-1, :self.n] = -self.c  # maximize → negative coefficients

        return tableau

    def _pivot_position(self):
        """Find pivot column and row."""
        last_row = self.tableau[-1, :-1]
        pivot_col = np.argmin(last_row)

        if last_row[pivot_col] >= 0:
            return None, None  # Optimal reached

        ratios = []
        for i in range(self.m):
            if self.tableau[i, pivot_col] > 0:
                ratios.append(self.tableau[i, -1] / self.tableau[i, pivot_col])
            else:
                ratios.append(np.inf)

        pivot_row = np.argmin(ratios)
        if ratios[pivot_row] == np.inf:
            raise Exception("Unbounded solution!")

        return pivot_row, pivot_col

    def _pivot(self, row, col):
        """Perform pivot operation."""
        self.tableau[row] /= self.tableau[row][col]
        for r in range(self.m + 1):
            if r != row:
                self.tableau[r] -= self.tableau[r][col] * self.tableau[row]

    def solve(self):
        """Run simplex iterations."""
        while True:
            row, col = self._pivot_position()
            if row is None:
                break  # optimal solution found
            self._pivot(row, col)

        # Extract solution
        solution = np.zeros(self.n)
        for i in range(self.m):
            pivot_vars = np.where(np.isclose(self.tableau[i, :self.n], 1))[0]
            if len(pivot_vars) == 1 and np.isclose(self.tableau[:, pivot_vars[0]].sum(), 1):
                solution[pivot_vars[0]] = self.tableau[i, -1]

        optimum = self.tableau[-1, -1] * -1  # convert back from -c to +c

        return solution, optimum


# ------------------------------
# Example Use Case
# ------------------------------

# Maximize: 3x1 + 5x2
# Subject to:
#   2x1 + 3x2 ≤ 8
#   4x1 + 1x2 ≤ 7
#   x1, x2 ≥ 0

c = [3, 5]
A = [
    [2, 3],
    [4, 1]
]
b = [8, 7]

lp = SimplexMax(c, A, b)
solution, optimal_value = lp.solve()

print("Optimal Solution (x1, x2):", solution)
print("Maximum Z:", optimal_value)
