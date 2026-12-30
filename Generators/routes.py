"""Routes: which way around the obstacles does the expert drive, depending on where it starts (dependency file, not meant to be run).

Without this the shortest paths from the whole start region use one or two routes only. Here the start region is cut into ROUTE_COUNT
strips, and every strip gets its own route. The strips are ordered like the routes (starts at the upper left take the route at the upper
left), so routes never cross and the route is a clear function of the start state. A network can learn that; it cannot learn routes that
are picked at random, because the average of two routes drives into the obstacle between them.

    route          one digit per obstacle: 1 = pass it on its upper-left side, 0 = pass it on its lower-right side
    find_routes    all routes from the start to the goal region with the length of their shortest path (grid search)
    choose_routes  the shortest route plus the ones that differ most from it, none longer than ROUTE_DETOUR times the shortest
    border_distance  how far a start position is from the next strip
    plan_route     start position -> for every obstacle (side, margin), the form used by common.add_obstacle_avoidance

Only the experts use this file. The networks see the finished trajectories and nothing else.
Assumes that the goal region lies above and to the right of the start region, as on this board.
"""
import math
from functools import lru_cache

from config import START_REGION, GOAL_REGION, OBSTACLES, MARGIN, ROUTE_COUNT, ROUTE_DETOUR, ROUTE_LANE

GRID = 2.5  # cell size of the grid search, in board units


def find_routes():
    """{route: length} of the shortest grid path (steps right, up and diagonal) of every route, centre of start to centre of goal region."""
    centre = lambda box: ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    (sx, sy), (gx, gy) = centre(START_REGION), centre(GOAL_REGION)
    nx, ny = int(round((gx - sx) / GRID)), int(round((gy - sy) / GRID))
    hx, hy = (gx - sx) / nx, (gy - sy) / ny
    blocks = [(a - MARGIN, b - MARGIN, c + MARGIN, d + MARGIN) for a, b, c, d in OBSTACLES]
    # best[i, j] = {sides taken so far: length}; '?' = the obstacle has not been passed yet.
    best = {(0, 0): {"?" * len(blocks): 0.0}}
    for i in range(nx + 1):
        for j in range(ny + 1):
            x, y = sx + i * hx, sy + j * hy
            if (i, j) == (0, 0):
                continue
            here = best.setdefault((i, j), {})
            if any(a < x < c and b < y < d for a, b, c, d in blocks):
                continue
            for di, dj in ((1, 0), (0, 1), (1, 1)):
                for sides, length in best.get((i - di, j - dj), {}).items():
                    sides = list(sides)
                    for k, (a, b, c, d) in enumerate(blocks):
                        # Above the obstacle but not yet right of it: passed on the upper left; the mirror case: on the lower right.
                        if sides[k] == "?" and y >= d and x < c:
                            sides[k] = "1"
                        elif sides[k] == "?" and x >= c and y < d:
                            sides[k] = "0"
                    key, total = "".join(sides), length + math.hypot(di * hx, dj * hy)
                    if total < here.get(key, math.inf):
                        here[key] = total
    return {r: l for r, l in best[nx, ny].items() if "?" not in r}


def _margins(route, chosen):
    """Margin per obstacle. Two routes that pass an obstacle on the same side and part LATER get separate lanes next to it, ROUTE_LANE
    apart; otherwise both would touch the same corner and a network could not tell there which route it is on."""
    progress = [(a + b + c + d) / 2.0 for a, b, c, d in OBSTACLES]
    split = lambda r, q, k: any(r[m] != q[m] and progress[m] > progress[k] for m in range(len(r)))
    i, margins = chosen.index(route), []
    for k, side in enumerate(route):
        inner = chosen[i + 1:] if side == "1" else chosen[:i]          # the routes between this one and the obstacle
        margins.append(MARGIN + ROUTE_LANE * sum(q[k] == side and split(route, q, k) for q in inner))
    return margins


def _usable(route, margins):
    """The solver keeps the path left of / above (1) or below / right of (0) an obstacle at ALL steps, so also at every start."""
    return all(START_REGION[2] <= a - m if side == "1" else START_REGION[3] <= b - m
               for side, m, (a, b, c, d) in zip(route, margins, OBSTACLES))


@lru_cache(maxsize=1)
def choose_routes():
    """The routes in use, ordered from the upper left to the lower right."""
    found = find_routes()
    found = {r: l for r, l in found.items() if _usable(r, [MARGIN] * len(r))}
    if not found:
        raise ValueError("No route from the start to the goal region; set ROUTE_COUNT = 0 in config.py")
    shortest = min(found.values())
    pool = sorted((r for r in found if found[r] <= ROUTE_DETOUR * shortest + 1e-9), key=lambda r: (found[r], r))
    differ = lambda r, q: sum(a != b for a, b in zip(r, q))
    ordered = lambda r, q: all(a >= b for a, b in zip(r, q)) or all(a <= b for a, b in zip(r, q))   # they do not cross
    chosen = pool[:1]
    while len(chosen) < ROUTE_COUNT:
        fits = [r for r in pool if r not in chosen and all(ordered(r, q) for q in chosen)]
        if not fits:
            break
        chosen.append(max(fits, key=lambda r: (min(differ(r, q) for q in chosen), -found[r])))
    return sorted(chosen, key=lambda r: r.count("1"), reverse=True)


@lru_cache(maxsize=1)
def _strips():
    """Borders between the strips, as values of y - x, so that every route gets the same share of the start region."""
    x1, y1, x2, y2 = START_REGION
    n = 200
    offsets = sorted((y1 + (j + 0.5) * (y2 - y1) / n) - (x1 + (i + 0.5) * (x2 - x1) / n) for i in range(n) for j in range(n))
    count = len(choose_routes())
    return [offsets[len(offsets) * k // count] for k in range(count - 1, 0, -1)]


def border_distance(x, y):
    """Distance (in y - x) from a start position to the nearest border between two strips; infinite if there is only one route."""
    return min((abs(y - x - border) for border in _strips()), default=math.inf)


def plan_route(x, y):
    """[(side, margin), ...] for the expert that starts at (x, y), or None if ROUTE_COUNT = 0 (the expert is free to choose)."""
    if ROUTE_COUNT <= 0:
        return None
    chosen = choose_routes()
    route = chosen[sum(y - x < border for border in _strips())]
    return list(zip(route, _margins(route, chosen)))


if __name__ == "__main__":
    lengths = find_routes()
    print("Routes in use (upper left to lower right), length of the shortest path from the centre of the start region:")
    for r in choose_routes():
        print(f"  {r}  {lengths[r]:6.1f}   margins {_margins(r, choose_routes())}")
    print("Borders between the strips (y - x of the start):", [round(b, 2) for b in _strips()])
