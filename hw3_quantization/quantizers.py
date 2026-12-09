"""Product, additive and tree quantizers with an identical code budget."""

from itertools import combinations

import numpy as np
from sklearn.cluster import KMeans

Edge = tuple[int, int]


def reconstruct(books: np.ndarray, codes: np.ndarray) -> np.ndarray:
    return books[np.arange(len(books))[None, :], codes].sum(axis=1)


def product_codes(x: np.ndarray, books: np.ndarray) -> np.ndarray:
    parts = np.array_split(np.arange(x.shape[1]), len(books))
    return np.column_stack(
        [
            ((x[:, None, dims] - book[:, dims]) ** 2).sum(axis=-1).argmin(axis=1)
            for dims, book in zip(parts, books, strict=True)
        ]
    )


def fit_product(x: np.ndarray, n_books: int, k: int, seed: int) -> np.ndarray:
    books = np.zeros((n_books, k, x.shape[1]))
    for index, dims in enumerate(np.array_split(np.arange(x.shape[1]), n_books)):
        model = KMeans(n_clusters=k, n_init=5, random_state=seed)
        books[index][:, dims] = model.fit(x[:, dims]).cluster_centers_
    return books


def beam_codes(x: np.ndarray, books: np.ndarray, width: int = 16) -> np.ndarray:
    n, d = x.shape
    k = books.shape[1]
    codes = np.empty((n, 1, 0), dtype=int)
    sums = np.zeros((n, 1, d))
    rows = np.arange(n)[:, None]
    for book in books:
        hypotheses = (sums[:, :, None, :] + book[None, None, :, :]).reshape(n, -1, d)
        losses = ((x[:, None, :] - hypotheses) ** 2).sum(axis=-1)
        n_keep = min(width, losses.shape[1])
        selected = np.argsort(losses, axis=1, kind="stable")[:, :n_keep]
        codes = np.concatenate((codes[rows, selected // k], (selected % k)[..., None]), axis=2)
        sums = hypotheses[rows, selected]
    return codes[:, 0]


def fit_additive(x: np.ndarray, product: np.ndarray, iterations: int) -> np.ndarray:
    books = product.copy()
    codes = product_codes(x, product)
    n_books, k, d = books.shape
    for _ in range(iterations):
        proposals = beam_codes(x, books)
        old_loss = ((x - reconstruct(books, codes)) ** 2).sum(axis=1)
        new_loss = ((x - reconstruct(books, proposals)) ** 2).sum(axis=1)
        codes = np.where((new_loss < old_loss)[:, None], proposals, codes)
        design = np.eye(k)[codes].reshape(len(x), n_books * k)
        books = np.linalg.lstsq(design, x, rcond=None)[0].reshape(n_books, k, d)
    return books


def tree_order(n_books: int, edges: tuple[Edge, ...]) -> tuple[list[int], dict[int, int]]:
    order = [0]
    parent = {0: -1}
    neighbors = [[] for _ in range(n_books)]
    for left, right in edges:
        neighbors[left].append(right)
        neighbors[right].append(left)
    for vertex in order:
        for neighbor in neighbors[vertex]:
            if neighbor not in parent:
                parent[neighbor] = vertex
                order.append(neighbor)
    return order, parent


def tree_codes(x: np.ndarray, books: np.ndarray, edges: tuple[Edge, ...]) -> np.ndarray:
    """Minimize unary and pairwise reconstruction terms by exact tree DP."""
    scores = [np.sum(book**2, axis=1) - 2 * x @ book.T for book in books]
    order, parent = tree_order(len(books), edges)
    backtrack = {}
    for vertex in reversed(order[1:]):
        ancestor = parent[vertex]
        cross = 2 * books[ancestor] @ books[vertex].T
        costs = cross[None, :, :] + scores[vertex][:, None, :]
        backtrack[vertex] = costs.argmin(axis=2)
        scores[ancestor] += costs.min(axis=2)

    codes = np.empty((len(x), len(books)), dtype=int)
    codes[:, 0] = scores[0].argmin(axis=1)
    for vertex in order[1:]:
        codes[:, vertex] = backtrack[vertex][np.arange(len(x)), codes[:, parent[vertex]]]
    return codes


def fit_tree(x: np.ndarray, product: np.ndarray, iterations: int) -> tuple[np.ndarray, tuple[Edge, ...]]:
    """Alternate exact encoding and exhaustive tree search for four books."""
    books = product.copy()
    n_books, k, d = books.shape
    pairs = tuple(combinations(range(n_books), 2))
    trees = [
        tree for tree in combinations(pairs, n_books - 1) if len(tree_order(n_books, tree)[0]) == n_books
    ]
    edges = trees[0]
    supports = [(vertex,) for vertex in range(n_books)] + list(pairs)
    tree_options = [list(range(n_books)) + [supports.index(edge) for edge in tree] for tree in trees]

    for _ in range(iterations):
        codes = tree_codes(x, books, edges)
        indicators = np.eye(k)[codes]
        coefficients = []
        residuals = []
        for support in supports:
            design = indicators[:, support, :].reshape(len(x), -1)
            fit = np.linalg.lstsq(design, x, rcond=None)[0]
            coefficients.append(fit.reshape(len(support), k, d))
            residuals.append(((x - design @ fit) ** 2).sum(axis=0))
        errors = np.asarray(residuals)
        best = min(range(len(trees)), key=lambda index: errors[tree_options[index]].min(axis=0).sum())
        edges = trees[best]
        allowed = tree_options[best]
        choice = np.asarray(allowed)[errors[allowed].argmin(axis=0)]
        books = np.zeros_like(books)
        for index, support in enumerate(supports):
            dims = np.flatnonzero(choice == index)
            for vertex, values in zip(support, coefficients[index], strict=True):
                books[vertex][:, dims] = values[:, dims]
    return books, edges
