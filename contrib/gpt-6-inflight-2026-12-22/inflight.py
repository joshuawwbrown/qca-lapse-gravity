"""A corrected return for the in-flight Hadamard test in contribution #2."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gpt-6-precision-2026-12-22'))
import exchange as original  # noqa: E402


def frame(encoded, split):
    """Accept the complete sparse state and yield one snapshot per link hop.

    Preserve the phase on B and path change on A at hop 8. At hop 12 the
    returning word and A are co-located. H is its own inverse, so H on each
    side of the inverse write clears the original label in the current basis.
    """
    for tick, state in enumerate(original.frame(encoded, split, 'both', change='during')):
        yield state
        if tick == 11:
            break
    state = original.swap(state, 1, 0)
    state = original.hadamard(state)
    state = original.gate(state, 'A', split, 'both', False)
    state = original.hadamard(state)
    yield state
    for edge in range(4):
        state = original.swap(state, edge, edge + 1)
        if edge == 3:
            state = original.gate(state, 'B', split, 'both', False)
        yield state


def execute(psi, splits):
    """Compare every boundary to the analytic phase followed by a local H."""
    hadamard = np.kron(np.eye(3), np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    encoded = original.state(psi)
    expected = psi
    for split in splits:
        snapshots = list(frame(encoded, split))
        assert len(snapshots) == 17
        for state in snapshots:
            assert abs(sum(abs(c)**2 for c in state.values()) - 1) < 1e-12
        # Carry every wire and both endpoints into the next frame unchanged.
        encoded = snapshots[-1]
        phase = np.array([[original.ref(i, j, split, 'both') for j in range(6)]
                          for i in range(6)])
        expected = hadamard @ (expected * np.exp(1j * phase))
        ideal = original.state(expected)
        error = np.sqrt(sum(abs(encoded.get(k, 0) - ideal.get(k, 0))**2
                            for k in encoded.keys() | ideal.keys()))
        assert error < 1e-12
        assert original.leftover(encoded) < 1e-12


def history(psi, split):
    return list(frame(original.state(psi), split))


def controls():
    psi = original.fixed(1, 1)
    start = original.state(psi)
    stale = list(original.frame(start, 10, 'both', change='during'))
    corrected = history(psi, 10)
    assert abs(original.leftover(stale[-1]) - 0.5) < 1e-12
    assert original.leftover(corrected[-1]) < 1e-12
    assert abs(original.dist(start, corrected[6], 'A') - 0.5) < 1e-12
    # An injected word on the middle link must not be silently discarded.
    dirty = {(0, 0, 0, 0, 1, 0, 0): 1.0}
    assert abs(original.leftover(list(frame(dirty, 0))[-1]) - 1) < 1e-12
    print('Split 10 micrometres, balanced labels, both-resolve, A mixes at hop 8')
    print('P(nonempty) original 0.5, corrected < 1e-12, injected word at split 0 survives with P=1')
    print('A plus terminal at hop 6 vs unmarked input, trace distance 0.5')
    print('16 hops, 2 additional on-site H gates at hop 12')


def timing():
    def basis(i, j):
        return np.outer(original.basis[i], original.basis[j])

    for side, arrival, other in [('A', 4, (2, 4)), ('B', 8, (3, 2))]:
        base = history(basis(2, 2), 10)
        alt = history(basis(*other), 10)
        d = [original.dist(a, b, side) for a, b in zip(base, alt)]
        assert max(d[:arrival]) < 1e-14 and abs(d[arrival] - 1) < 1e-14
        for split in original.splits:
            for psi in (basis(0, 0), np.eye(6) / np.sqrt(6)):
                for perm in ([1, 0, 3, 2, 5, 4], [4, 5, 2, 3, 0, 1]):
                    changed = np.take(psi, perm, axis=1 if side == 'A' else 0)
                    a, b = history(psi, split), history(changed, split)
                    for t in range(arrival):
                        assert original.dist(a[t], b[t], side) < 1e-14
        print(f'{side} plus terminal, prearrival < 1e-14, positive control 1 at hop {arrival}')


def main():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    controls()
    timing()
    inputs = [np.outer(original.basis[i], original.basis[j]) for i, j in original.pairs]
    inputs.append(np.eye(6) / np.sqrt(6))
    isolated = inputs + [original.fixed(1, 1), np.exp(1j * np.arange(36).reshape(6, 6)**2) / 6]
    for psi in isolated:
        for split in original.splits:
            execute(psi, [split])
    for psi in inputs:
        execute(psi, original.splits)
    print('Splits in micrometres', original.splits)
    print('Isolated inputs per split', len(isolated), 'total', len(isolated) * len(original.splits))
    print('Serial inputs', len(inputs), 'boundaries', len(inputs) * len(original.splits))
    print('All squared norm errors, full state errors and wire probabilities < 1e-12')


if __name__ == '__main__':
    main()
