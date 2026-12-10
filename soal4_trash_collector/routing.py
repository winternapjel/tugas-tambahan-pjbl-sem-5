"""
Soal 4: Trash Visit Order Optimization (Nearest-Neighbor vs 2-Opt Local Search).
"""
from typing import List, Tuple
import numpy as np


def tour_length(start: np.ndarray, points: np.ndarray, order: List[int]) -> float:
    if not order:
        return 0.0
    total = float(np.linalg.norm(points[order[0]] - start))
    for i in range(len(order) - 1):
        total += float(np.linalg.norm(points[order[i + 1]] - points[order[i]]))
    return total


def nearest_neighbor_route(start: np.ndarray, points: np.ndarray) -> Tuple[List[int], float]:
    """Greedy Nearest-Neighbor visiting order."""
    n = len(points)
    unvisited = set(range(n))
    order: List[int] = []
    curr = np.asarray(start, dtype=float)
    while unvisited:
        nxt = min(unvisited, key=lambda idx: float(np.linalg.norm(points[idx] - curr)))
        order.append(nxt)
        unvisited.remove(nxt)
        curr = points[nxt]
    return order, tour_length(start, points, order)


def two_opt_route(start: np.ndarray, points: np.ndarray) -> Tuple[List[int], float]:
    """2-Opt local search refinement initialized from Nearest-Neighbor."""
    order, best_len = nearest_neighbor_route(start, points)
    n = len(order)
    if n < 3:
        return order, best_len

    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                candidate = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                cand_len = tour_length(start, points, candidate)
                if cand_len + 1e-9 < best_len:
                    order = candidate
                    best_len = cand_len
                    improved = True
                    break
            if improved:
                break
    return order, best_len
