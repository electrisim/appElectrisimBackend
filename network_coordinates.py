"""Map-like coordinates for the busbars of a large network whose file has none.

Up to a few hundred busbars the editor draws rows from the grid downwards (networkLayout.js). A large meshed network
would become a band many times wider than high; here every busbar gets a place such that the distances in the drawing
follow the distances in the network (pivot multidimensional scaling), then neighbours are pulled together and
others pushed apart until nothing overlaps.
"""
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

LARGE = 250
_BRANCHES = (('line', ('from_bus', 'to_bus')), ('trafo', ('hv_bus', 'lv_bus')), ('impedance', ('from_bus', 'to_bus')), ('tcsc', ('from_bus', 'to_bus')),
             ('trafo3w', ('hv_bus', 'mv_bus')), ('trafo3w', ('hv_bus', 'lv_bus')))


def _links(net):
    position = {b: i for i, b in enumerate(net.bus.index)}
    pairs = []
    for table, (a, b) in _BRANCHES:
        frame = net.get(table)
        if frame is not None and len(frame):
            pairs += zip(frame[a].tolist(), frame[b].tolist())
    switches = net.get('switch')
    if switches is not None and len(switches):
        between = switches[switches.et == 'b']
        pairs += zip(between.bus.tolist(), between.element.tolist())
    pairs = {(min(position[a], position[b]), max(position[a], position[b])) for a, b in pairs if a in position and b in position and a != b}
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def _graph(n, links):
    ones = np.ones(len(links))
    graph = coo_matrix((ones, (links[:, 0], links[:, 1])), shape=(n, n)).tocsr()
    return graph + graph.T


def _scaled(graph, n, pivots=50):
    """Pivot MDS: coordinates from the distances to a few far-apart busbars."""
    chosen, distances = [0], []
    nearest = np.full(n, np.inf)
    for _ in range(min(pivots, n)):
        d = dijkstra(graph, directed=False, indices=chosen[-1], unweighted=True)
        distances.append(d)
        nearest = np.minimum(nearest, d)
        chosen.append(int(np.argmax(nearest)))
    d2 = np.array(distances).T ** 2
    centred = -0.5 * (d2 - d2.mean(axis=0) - d2.mean(axis=1, keepdims=True) + d2.mean())
    values, vectors = np.linalg.eigh(centred.T @ centred)
    xy = centred @ vectors[:, ::-1][:, :2]
    span = np.ptp(xy, axis=0)
    span[span < 1e-9] = 1.0
    ratio = np.clip(span[1] / span[0], 0.5, 1.0)       # a long feeder still fills a page
    return (xy - xy.min(axis=0)) / span * np.array([1.0, ratio])


def _spread(xy, links, rounds=120):
    """Neighbours one unit apart, everything else pushed away; the overall shape stays."""
    n = len(xy)
    xy = xy * np.sqrt(n) * 1.6 + np.random.default_rng(1).normal(0, 0.05, (n, 2))
    for i in range(rounds):
        step = 0.35 * (1 - i / rounds) + 0.05
        move = np.zeros_like(xy)
        along = xy[links[:, 1]] - xy[links[:, 0]]
        length = np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
        pull = along / length * np.clip(length - 1.0, -1.0, 3.0) * 0.5
        np.add.at(move, links[:, 0], pull)
        np.add.at(move, links[:, 1], -pull)
        degree = np.bincount(links.ravel(), minlength=n).reshape(-1, 1)
        move /= np.maximum(degree, 1)
        close = cKDTree(xy).query_pairs(1.6, output_type='ndarray')
        if len(close):
            apart = xy[close[:, 1]] - xy[close[:, 0]]
            gap = np.linalg.norm(apart, axis=1, keepdims=True) + 1e-9
            push = apart / gap * (1.6 - gap) * 0.5
            np.add.at(move, close[:, 0], -push)
            np.add.at(move, close[:, 1], push)
        size = np.linalg.norm(move, axis=1, keepdims=True) + 1e-9
        xy = xy + move / size * np.minimum(size, 1.0) * step * 2
    return xy


def coordinates(net):
    """``[(x, y)]`` in the order of ``net.bus``; separate parts side by side, the largest first."""
    n = len(net.bus)
    links = _links(net)
    count, part = connected_components(_graph(n, links), directed=False)
    result = np.zeros((n, 2))
    x = y = height = 0.0
    page = 1.6 * np.sqrt(n) * 1.8
    for number in np.argsort(-np.bincount(part, minlength=count), kind='stable'):
        mine = np.flatnonzero(part == number)
        if len(mine) > 2:
            local = np.full(n, -1)
            local[mine] = np.arange(len(mine))
            inner = local[links[local[links[:, 0]] >= 0]]
            xy = _spread(_scaled(_graph(len(mine), inner), len(mine)), inner)
            xy -= xy.min(axis=0)
        else:
            xy = np.array([[0.0, 0.0], [1.2, 0.0]])[:len(mine)]
        size = np.ptp(xy, axis=0) if len(mine) > 1 else np.zeros(2)
        if x and x + size[0] > page:
            x, y, height = 0.0, y + height + 2.0, 0.0
        result[mine] = xy + (x, y)
        x, height = x + size[0] + 2.0, max(height, size[1])
    return result


def fill_large(net):
    """Give the busbars of a large network coordinates when the file has none for some of them."""
    if len(net.bus) <= LARGE or ('geo' in net.bus.columns and net.bus.geo.notna().all()):
        return False
    net.bus['geo'] = [json.dumps({'type': 'Point', 'coordinates': [round(float(x), 4), round(float(y), 4)]}) for x, y in coordinates(net)]
    return True
