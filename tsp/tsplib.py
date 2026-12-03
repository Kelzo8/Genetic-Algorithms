"""TSPLIB instances: reading files, TSPLIB tour lengths and known optima.

The instances in data/tsplib/ (*.tsp, and *.opt.tour optimal tours) are from
TSPLIB95: https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
Only EUC_2D problems are supported. TSPLIB measures a tour by rounding each
edge's Euclidean length to the nearest integer and summing; OPTIMA use that rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .instance import TSPInstance

DATA_DIR = Path(__file__).parent / "data" / "tsplib"

# Optimal tour lengths from TSPLIB's list of best known solutions
# (tsp/TSP-BEST.html on the site above), checked 3 December 2026.
OPTIMA = {
    "eil51": 426,
    "berlin52": 7542,
    "st70": 675,
    "eil76": 538,
    "pr76": 108159,
    "kroA100": 21282,
    "rd100": 7910,
    "eil101": 629,
    "ch130": 6110,
    "ch150": 6528,
    "tsp225": 3916,
    "a280": 2579,
}


@dataclass(frozen=True)
class TSPLIBProblem:
    name: str
    instance: TSPInstance  # original TSPLIB coordinates
    optimum: int


def _header_and_body(path: Path, section: str) -> tuple[dict[str, str], list[str]]:
    """Split a TSPLIB file into its "KEY : value" header and the lines after `section`."""
    header: dict[str, str] = {}
    lines = Path(path).read_text().splitlines()
    for index, line in enumerate(lines):
        if line.strip() == section:
            return header, lines[index + 1:]
        key, _, value = line.partition(":")
        header[key.strip()] = value.strip()
    raise ValueError(f"{path}: no {section}")


def read_tsp(path: Path) -> tuple[str, TSPInstance]:
    """Read a EUC_2D .tsp file; return its name and cities (in file order)."""
    header, body = _header_and_body(path, "NODE_COORD_SECTION")
    if header.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError(f"{path}: only EUC_2D problems are supported, "
                         f"not {header.get('EDGE_WEIGHT_TYPE')}")
    coordinates = []
    for line in body:
        if line.strip() == "EOF":
            break
        if line.strip():
            _, x, y = line.split()[:3]
            coordinates.append((float(x), float(y)))
    if len(coordinates) != int(header["DIMENSION"]):
        raise ValueError(f"{path}: DIMENSION is {header['DIMENSION']} "
                         f"but {len(coordinates)} cities were read")
    return header["NAME"], TSPInstance(np.array(coordinates))


def read_tour(path: Path) -> list[int]:
    """Read a .tour file as zero-based city indices (TSPLIB numbers from 1)."""
    _, body = _header_and_body(path, "TOUR_SECTION")
    tour = []
    for token in " ".join(body).split():
        if token in ("-1", "EOF"):
            break
        tour.append(int(token) - 1)
    return tour


def tsplib_length(instance: TSPInstance, tour: list[int]) -> int:
    """Closed-tour length with each edge rounded to the nearest integer (TSPLIB nint)."""
    points = instance.coordinates[np.asarray(tour, dtype=int)]
    edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    return int(np.floor(edges + 0.5).sum())


def fit_to_square(instance: TSPInstance, map_size: float = 100.0) -> TSPInstance:
    """Shift and scale the map, keeping its shape, so its longer side spans
    [0, map_size]: the same frame as the generated training maps."""
    coordinates = instance.coordinates - instance.coordinates.min(axis=0)
    return TSPInstance(coordinates * (map_size / coordinates.max()))


def load_problems(data_dir: Path = DATA_DIR) -> list[TSPLIBProblem]:
    """Every problem in OPTIMA, smallest first."""
    problems = []
    for name, optimum in OPTIMA.items():
        file_name, instance = read_tsp(Path(data_dir) / f"{name}.tsp")
        problems.append(TSPLIBProblem(file_name, instance, optimum))
    return sorted(problems, key=lambda p: p.instance.n_cities)
