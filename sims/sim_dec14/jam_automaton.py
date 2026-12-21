"""Test 2, classical side: deadlocks and jams of definite packets under two readings of "blocking".

strict   the literal reading: cells are handled one at a time in a fixed oververse order.  A cell that holds a packet
         whose last hop was refused is "waiting" and accepts nothing.  capacity_one adds "a cell holds one packet".
lenient  a hop is refused only if a chain of refusals leads to a stopped cell; everything else moves at once
         (the least fixed point used in blocking_engine.py).
Packets: dict name -> (cell, direction), cells and directions are tuples of ints.  stops: list of (cell, t0, t1).
"""


def _stopped(stops, cell, t):
    return any(cell == c and t0 <= t < t1 for c, t0, t1 in stops)


def step(packets, stops, t, rule, order=None, capacity_one=True, waiting=None):
    """one tick, in place.  waiting: set of cells (strict rule), carried between ticks."""
    tgt = lambda n: tuple(a + b for a, b in zip(*packets[n]))
    if rule == 'lenient':
        refused = set()
        while True:
            wait = {packets[n][0] for n in refused}
            new = {n for n in packets if n not in refused and not _stopped(stops, packets[n][0], t)
                   and (_stopped(stops, tgt(n), t) or tgt(n) in wait)}
            if not new:
                break
            refused |= new
        for n in list(packets):
            if n not in refused and not _stopped(stops, packets[n][0], t):
                packets[n] = (tgt(n), packets[n][1])
        return
    moved = set()
    for n in sorted(packets, key=lambda n: order(packets[n][0])):
        cell, d = packets[n]
        if n in moved or _stopped(stops, cell, t):
            continue
        to = tgt(n)
        occupied = any(c == to for m, (c, _d) in packets.items() if m != n)
        if _stopped(stops, to, t) or to in waiting or (capacity_one and occupied):
            waiting.add(cell)
            continue
        packets[n] = (to, d)
        moved.add(n)
        if not any(c == cell for (c, _d) in packets.values()):
            waiting.discard(cell)


def run(packets, stops, ticks, rule, order=None, capacity_one=True, inject=None):
    """returns (final packets, history of positions).  inject: {tick: (name, cell, direction)}"""
    packets = dict(packets)
    waiting = set()
    hist = []
    for t in range(ticks):
        if inject and t in inject:
            n, c, d = inject[t]
            packets[n] = (c, d)
        step(packets, stops, t, rule, order, capacity_one, waiting)
        hist.append({n: c for n, (c, _d) in packets.items()})
    return packets, hist
