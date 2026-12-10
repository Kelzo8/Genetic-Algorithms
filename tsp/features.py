import numpy as np

FEATURES = ("D_cn", "D_in", "D_c")
#D_cn: current city → candidate
#D_in: start city → candidate
#D_c: current city → centroid of unvisited cities excluding the candidate



# Computes the rule's three inputs for every candidate at once, as NumPy arrays,
# so the tree is evaluated once per step rather than once per city.
def feature_arrays(
    coordinates: np.ndarray,
    distances: np.ndarray,
    current_city: int,
    start_city: int,
    candidates: np.ndarray,
) -> dict[str, np.ndarray]:
    """D_cn, D_in and D_c per candidate; D_c uses the centroid of the other unvisited cities."""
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

