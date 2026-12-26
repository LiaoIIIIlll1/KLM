"""Stage 3 MVP: 3D External Semantic Star-Map (Octree) Routing Demo.

Demonstrates decoupling cold facts from KLM weights: external knowledge entries live
in an Octree3DStarMap, and KLM only predicts a 3D trajectory coordinate to fly to
the target octant and retrieve exact facts.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from klm.octree_starmap import Octree3DStarMap


def build_demo_starmap() -> Octree3DStarMap:
    starmap = Octree3DStarMap(center=(0.0, 0.0, 0.0), half_size=10.0, capacity=4)

    # Semantically organized 3D clusters:
    # (+x, +y, +z): Physics & Astronomy
    # (-x, +y, +z): Computing & AI
    # (+x, -y, -z): Geography & Earth constants
    facts = [
        ((3.1, 2.8, 4.0), "earth_gravity", "Earth standard gravity g = 9.80665 m/s^2"),
        ((3.4, 3.0, 4.2), "speed_of_light", "Speed of light c = 299,792,458 m/s"),
        ((3.0, 2.5, 3.8), "earth_radius", "Mean Earth radius R = 6,371 km"),
        ((-3.2, 2.9, 3.5), "householder", "Householder reflection: v' = v - 2(v·n)n preserves ||v||"),
        ((-3.0, 3.1, 3.2), "symplectic", "Symplectic Euler updates velocity before position for energy stability"),
        ((2.5, -3.5, -2.0), "mt_fuji", "Mount Fuji elevation = 3,776 m"),
        ((2.8, -3.2, -2.1), "tokyo_coords", "Tokyo approximate coordinates = 35.6762° N, 139.6503° E"),
    ]
    for coord, key, fact in facts:
        starmap.insert(coord, key, fact)
    return starmap


def main() -> None:
    starmap = build_demo_starmap()
    print(f"[Stage 3: 3D Octree Semantic Star-Map] Indexed {len(starmap)} external facts (0 model parameters used).")

    # Simulated 3D trajectory landing coordinates predicted by KLM
    queries = [
        ("Physics query landing", (3.05, 2.60, 3.85)),
        ("AI/Math query landing", (-3.15, 3.00, 3.40)),
        ("Geography query landing", (2.60, -3.40, -2.05)),
    ]
    for label, q_coord in queries:
        results = starmap.query_nearest(q_coord, k=2)
        print(f"\n  {label} at {q_coord}:")
        for dist, entry in results:
            print(f"    -> dist={dist:.3f} | [{entry.key}] {entry.payload}")


if __name__ == "__main__":
    main()
