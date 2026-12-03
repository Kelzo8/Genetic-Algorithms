import numpy as np

from .instance import TSPInstance


def nearest_neighbour_tour(instance: TSPInstance) -> list[int]:
    """Return a closed nearest-neighbour tour starting at city zero."""
    if instance.n_cities == 0:
        raise ValueError("cannot construct a tour for an instance with no cities")

    distances = instance.distance_matrix()
    unvisited = set(range(1, instance.n_cities))
    tour = [0]
    current = 0
    while unvisited:
        next_city = min(unvisited, key=lambda city: (distances[current, city], city))
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city
    tour.append(0)
    return tour


def nearest_insertion_tour(instance: TSPInstance) -> list[int]:
    """Return a closed nearest-insertion tour starting at city zero.

    Starting from city zero, repeatedly take the unvisited city closest to
    any city already in the tour, and insert it where it adds the least
    length. Ties go to the lowest city index and the earliest position.
    """
    if instance.n_cities == 0:
        raise ValueError("cannot construct a tour for an instance with no cities")

    distances = instance.distance_matrix()
    tour = [0]
    # Distance from each city to its closest city in the tour (inf once added).
    closest = distances[0].copy()
    closest[0] = np.inf

    for _ in range(instance.n_cities - 1):
        city = int(np.argmin(closest))
        here = np.array(tour)
        after = np.roll(here, -1)
        added = distances[here, city] + distances[city, after] - distances[here, after]
        tour.insert(int(np.argmin(added)) + 1, city)
        closest = np.minimum(closest, distances[city])
        closest[tour] = np.inf

    tour.append(0)
    return tour
