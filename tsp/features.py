import numpy as np

FEATURES = ("D_cn", "D_in", "D_c")


def feature_arrays(
    coordinates: np.ndarray,
    distances: np.ndarray,
    current_city: int,
    start_city: int,
    candidates: np.ndarray,
) -> dict[str, np.ndarray]:
    """Each feature as an array with one value per candidate (in `candidates` order).

    ``D_c`` measures from the current city to the centroid of all remaining
    unvisited cities after the candidate is removed.
    """
    d_cn = distances[current_city, candidates]
    d_in = distances[start_city, candidates]
    if len(candidates) == 1:
        d_c = np.zeros(1, dtype=float)
    else:
        candidate_points = coordinates[candidates]
        remaining_sums = candidate_points.sum(axis=0) - candidate_points
        centroids = remaining_sums / (len(candidates) - 1)
        d_c = np.linalg.norm(centroids - coordinates[current_city], axis=1)
    return {"D_cn": d_cn, "D_in": d_in, "D_c": d_c}

