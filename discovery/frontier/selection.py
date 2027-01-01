"""Variable selection for a weighted ridge fit with an unpenalized intercept."""
import numpy as np
from scipy.linalg import solve_triangular


def centered(x, y, weights):
    mass = weights.sum()
    sums = x.T @ weights
    # Center implicitly so the design matrix remains sparse.
    cross = x.T @ (weights[:, None] * (y - weights @ y / mass))
    return sums, mass, cross


def refit(x, y, weights, alpha):
    """Exact weighted ridge on an already selected small set of columns."""
    sums, mass, cross = centered(x, y, weights)
    gram = (x.T @ x.multiply(weights[:, None])).toarray() - np.outer(sums, sums) / mass
    gram.flat[::len(sums)+1] += alpha
    return np.linalg.solve(gram, cross)


def forward(x, y, weights, alpha, sizes, gain):
    """Yield sorted feature indices and refitted coefficients for nested supports.

    A pivoted Cholesky factor of the centered, regularized Gram matrix
    needs only one new column per selected feature, never a full p by p
    matrix. At each step the Schur complement gives the exact marginal
    reduction in the two ridge losses for every remaining feature.
    """
    if alpha <= 0 or gain < 0 or y.shape != (x.shape[0], 2):
        raise ValueError("Expected positive regularization and two fitting targets")
    p = x.shape[1]
    if not p or not sizes or min(sizes) < 1 or list(sizes) != sorted(set(sizes)):
        raise ValueError("Expected features and strictly increasing positive table sizes")
    stops = {min(size, p) for size in sizes}
    limit = max(stops)
    sums, mass, cross = centered(x, y, weights)
    diagonal = x.power(2).T @ weights - sums**2 / mass + alpha
    columns = x.tocsc()
    basis = np.empty((p, limit))
    response = np.empty((limit, 2))
    chosen = []
    for step in range(limit):
        gains = (cross[:, 0]**2 + (gain*cross[:, 1])**2) / diagonal
        gains[chosen] = -1
        pivot = int(gains.argmax())
        column = x.T @ (weights * columns[:, pivot].toarray().ravel())
        column -= sums * (sums[pivot] / mass)
        column[pivot] += alpha
        if step:
            column -= basis[:, :step] @ basis[pivot, :step]
        root = np.sqrt(diagonal[pivot])
        column /= root
        response[step] = cross[pivot] / root
        basis[:, step] = column
        cross -= column[:, None] * response[step]
        diagonal -= column**2
        diagonal[pivot] = np.inf
        chosen.append(pivot)
        if step+1 in stops:
            # Solve in pivot order, then restore the stable ID order for
            # clustering and serialization.
            beta = solve_triangular(basis[chosen, :step+1].T, response[:step+1])
            order = np.argsort(chosen)
            yield np.asarray(chosen)[order], beta[order]
