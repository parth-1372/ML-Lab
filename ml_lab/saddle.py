import sympy as sp

def find_saddle_points(expr, vars):
    """
    Finds saddle points of a multivariate function.

    Parameters:
        expr : SymPy expression (your function f)
        vars : list of SymPy variables [x, y, ...]
    """

    # -----------------------------
    # 1. Compute gradient components
    # -----------------------------
    grad = [sp.diff(expr, v) for v in vars]

    # Solve ∇f = 0 (critical points)
    critical_pts = sp.solve(grad, vars, dict=True)

    if not critical_pts:
        print("No critical points found.")
        return

    # -----------------------------
    # 2. Compute Hessian matrix
    # -----------------------------
    H = sp.hessian(expr, vars)

    saddle_points = []

    print("\nHessian Matrix:")
    sp.pprint(H)

    # -----------------------------
    # 3. Classify each critical point
    # -----------------------------
    for cp in critical_pts:
        print("\nCritical Point:", cp)

        # Substitute CP into Hessian
        H_eval = H.subs(cp)

        # Convert to numeric matrix
        H_num = sp.Matrix(H_eval).evalf()

        # Compute eigenvalues
        eigenvals = H_num.eigenvals()

        print("Eigenvalues:", eigenvals)

        # Classification using eigenvalues
        signs = [ev for ev in eigenvals]

        has_pos = any(ev > 0 for ev in signs)
        has_neg = any(ev < 0 for ev in signs)

        if has_pos and has_neg:
            print("👉 Saddle point found!")
            saddle_points.append(cp)
        elif all(ev > 0 for ev in signs):
            print("Local minimum")
        elif all(ev < 0 for ev in signs):
            print("Local maximum")
        else:
            print("Indefinite / inconclusive")

    print("\nAll Saddle Points:", saddle_points)
    return saddle_points


# ---------------------------
# EXAMPLE USE CASE
# ---------------------------
# f(x, y) = x^3 - 3xy^2 (a classical saddle surface)
x, y = sp.symbols('x y')

# f = x**3 - 3*x*y**2   # any n-degree function allowed
f = -x**2 + y**2 
find_saddle_points(f, [x, y])
