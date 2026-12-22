"""Delayed two-path gate with reversible communication. See BUS_PLAN.md.

All links and endpoint settings are fixed before any choice of input. NumPy
stores whole states, including unoccupied cells. No sampling or postselection.
Run OPENBLAS_NUM_THREADS=1 python3 bus.py from this contribution directory.
"""
import math

import numpy as np

X = np.array([[0, 1], [1, 0]])
I = np.eye(2)
H = np.array([[1., 1.], [1., -1.]]) / math.sqrt(2)
zero = I[0]
plus = H[0]
ZVAL = np.array([1., -1.])
P = .23


def preparations():
    """Axis order of AB is 00,01,10,11. Keep triples of I,X,H choices."""
    states = list(np.eye(4))
    states.append(np.kron(plus, plus))
    states.append(np.kron([math.sqrt(P), 1j*math.sqrt(1-P)], plus))
    groups = {}
    for origin in ('A', 'B'):
        product = np.kron(zero, plus) if origin == 'A' else np.kron(plus, zero)
        cases = [product] + [np.array([math.sqrt(p), 0, 0, math.sqrt(1-p)])
                             for p in (.5, P)]
        groups[origin] = []
        for ket in cases:
            groups[origin].append(len(states))
            for g in (I, X, H):
                op = np.kron(g, I) if origin == 'A' else np.kron(I, g)
                states.append(op @ ket)
    return np.array(states, complex), groups


KETS, GROUPS = preparations()
BALANCED, COMPLEX = 4, 5


def marginal(v, bits):
    """Reduced density matrix per input. Bit 0 is the least significant bit."""
    k = v.shape[1].bit_length()-1
    chosen = [k-i for i in bits]
    rest = [a for a in range(1, k+1) if a not in chosen]
    a = v.reshape((-1,) + (2,)*k).transpose([0]+chosen+rest)
    a = a.reshape(len(v), 2**len(bits), -1)
    # Remove all-zero columns only to accelerate the exact partial trace.
    a = a[:, :, np.any(a != 0, axis=(0, 1))]
    return a @ a.conj().swapaxes(-1, -2)


def distance(a, b):
    return np.sum(np.abs(np.linalg.eigvalsh(a-b)), axis=-1)*.5


def negativity(ab):
    partial = ab.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    return float(-np.minimum(np.linalg.eigvalsh(partial), 0).sum())


def entropy(ab):
    # Total state is pure, so AB and the wire have equal entropies.
    p = np.linalg.eigvalsh(ab)
    p = p[p > 0.]
    return -np.dot(p, np.log2(p))


def response(rho, origin):
    """Distances, rows product/Bell/unequal, columns X/H against I."""
    base = np.array(GROUPS[origin])[:, None]
    return distance(rho[base], rho[base+np.array([1, 2])])


def snapshot(v, wire, start, end):
    """For each direction keep both the matter and the entire endpoint."""
    A, B = wire+1, wire
    out = {}
    for origin, label, side, ports in [('A', 'B', B, end), ('B', 'A', A, start)]:
        joint = marginal(v, [side, *ports])
        single = np.trace(joint.reshape(-1, 2, 4, 2, 4), axis1=2, axis2=4)
        out[label+'port'] = response(joint, origin)
        out[label] = response(single, origin)
    return out


def ideal(phi, resolved, prior):
    """Independent diagonal pair gate or an imposed common phase on B."""
    z = np.kron(ZVAL, ZVAL) if resolved else (2*prior-1)*np.tile(ZVAL, 2)
    return KETS * np.exp(1j * phi * z / 4)


def target_probe(phi, p):
    b = plus*np.exp(1j * phi * (2*p-1)*ZVAL/4)
    return np.outer(b, b.conj())


def run(lengths, phi, ratio, prior):
    """Batch all inputs for a circuit. No gates depend on input amplitudes."""
    resolved = ratio >= 1.
    L = max(lengths)
    wire = sum(lengths)+2
    start, end = (0, lengths[0]+1), (lengths[0], wire-1)
    address = np.arange(2**(wire+2))
    bit = lambda j: (address >> j) & 1
    a, b = bit(wire+1), bit(wire)
    # The write toggles exactly one register at A. The same XOR clears it.
    flip = np.where(a == 0, 1 << start[0], 1 << start[1]) if resolved else 1 << start[0]
    write = address ^ flip
    # The only phase gate sees B and its two terminal registers.
    f = bit(end[0])-bit(end[1]) if resolved else (2*prior-1)*bit(end[0])
    phase = np.exp(.25j * phi * f * (1-2*b))
    steps = []
    for t in range(L):
        delta = np.zeros_like(address)
        for s, size in zip(start, lengths):
            if t < size:
                j = s+t
                # SWAP between adjacent cells, one disjoint pair per active rail.
                delta ^= (bit(j) ^ bit(j+1)) << j
                delta ^= (bit(j) ^ bit(j+1)) << (j+1)
        steps.append(address ^ delta)
    v = np.zeros((len(KETS), len(address)), complex)
    v[:, ::2**wire] = KETS
    norms = []

    def record_norm():
        norms.append(np.max(abs(np.sum(np.abs(v)**2, axis=1)-1)))

    v = v[:, write]
    record_norm()
    history = [snapshot(v, wire, start, end)]
    for t, swaps in enumerate(steps, 1):
        v = v[:, swaps]
        record_norm()
        if t == L:
            v *= phase
            record_norm()
        history.append(snapshot(v, wire, start, end))
    for t, swaps in enumerate(reversed(steps), 1):
        v = v[:, swaps]
        record_norm()
        if t == L:
            # Stopping before the inverse write is the retained-record control.
            dirty = marginal(v[BALANCED:BALANCED+1], [wire+1, wire])[0]
            v = v[:, write]
            record_norm()
        history.append(snapshot(v, wire, start, end))
    d = {side: np.array([h[side] for h in history]) for side in history[0]}
    clean = marginal(v[BALANCED:BALANCED+1], [wire+1, wire])[0]
    answer = marginal(v[COMPLEX:COMPLEX+1], [wire])[0]
    residuals = dict(
        norm=max(norms),
        vacuum_amplitudes=np.max(abs(v[:, ::2**wire]-ideal(phi, resolved, prior))),
        nonempty_probability=np.max(np.sum(abs(v.reshape(len(KETS), 4, -1)[:, :, 1:])**2,
                                            axis=(1, 2))),
        final_entropy=abs(entropy(clean)),
        final_negativity=abs(negativity(clean) - (abs(math.sin(phi/2))/2 if resolved else 0)),
    )
    if resolved:
        residuals.update(omitted_clear_entropy=abs(entropy(dirty)-1),
                         omitted_clear_negativity=abs(negativity(dirty)))
    pre = dict(Bport=d['Bport'][:min(lengths)].max(),
               Aport=d['Aport'][:min(lengths)].max(),
               B=d['B'][:L].max(), A=d['A'][:2*L].max())
    late = abs(math.sin(phi/2)) if resolved else 0.
    residuals.update(forward_response=np.max(abs(d['B'][L:, 0, 0]-late)),
                     reverse_response=abs(d['A'][-1, 0, 0]-late))
    first = np.flatnonzero(d['Bport'][:, 0, 0] > 1.e-14)
    arrival = int(first[0]) if len(first) else None
    return dict(history=d, pre=pre, err=residuals, arrival=arrival,
                before_L=d['Bport'][:L].max(),
                dirty_entropy=entropy(dirty), dirty_neg=negativity(dirty),
                final_entropy=entropy(clean), final_neg=negativity(clean),
                mismatch=distance(answer, target_probe(phi, P)))


def main():
    tests = []
    counts = {'circuits': 0, 'unequal_resolved': 0, 'long_fail': 0,
              'unmatched_prior': 0, 'mean_fail': 0}
    err, pre, pre_class = {}, {}, {}
    arrival_ok = True
    min_mismatch, acausal = float('inf'), []
    print('Reversible two-path bus. Rotation in radians. Distances are trace distances.')
    print('Inputs per circuit', len(KETS), 'including I/X/H triples on each side for three input classes.')
    print('Pre-existing parameters shared at both ends. One link per tick.')
    settings = [(.5, .5), (.5, P), (1., .5), (2., .5)]
    for lengths in ((2, 4), (3, 3), (5, 3)):
        wire = 2+sum(lengths)
        L = max(lengths)
        print(f'\nlinks={lengths}, wire qubits={wire}, total dimension={2**(wire+2)}, '
              f'link swaps={2*sum(lengths)}, phase tick={L}, clear tick={2*L}')
        print('Phi | contrast/eps | p0 | first B port | max B port before L | D_B at L | D_A at 2L | '
              'S(no clear) | N(no clear) | S(end) | N(end) | D_B from actual mean p=.23 if merged')
        for phi in (.04, math.pi/2, math.pi):
            for ratio, prior in settings:
                r = run(lengths, phi, ratio, prior)
                counts['circuits'] += 1
                d = r['history']
                resolved = ratio >= 1
                arrival_ok &= r['arrival'] == (min(lengths) if resolved else None)
                if resolved and min(lengths) < L:
                    counts['unequal_resolved'] += 1
                    counts['long_fail'] += int(r['before_L'] > 1.e-14)
                if not resolved:
                    pred = abs(math.sin((P-prior)*phi/2))
                    r['err']['weighted_mean_error_formula'] = abs(r['mismatch']-pred)
                    if prior == .5:
                        counts['unmatched_prior'] += 1
                        counts['mean_fail'] += int(r['mismatch'] > 1.e-12)
                        min_mismatch = min(min_mismatch, r['mismatch'])
                    else:
                        r['err']['preset_correct_prior'] = r['mismatch']
                for name, val in r['err'].items():
                    err[name] = max(err.get(name, 0.), val)
                for name, val in r['pre'].items():
                    pre[name] = max(pre.get(name, 0.), val)
                    cutoff = min(lengths) if name.endswith('port') else (L if name=='B' else 2*L)
                    for i, group in enumerate(('product','Bell','unequal')):
                        key = name+'_'+group
                        pre_class[key] = max(pre_class.get(key, 0.), d[name][:cutoff, i, :].max())
                mismatch = f"{r['mismatch']:.9g}" if not resolved else 'n/a'
                print(f"{phi:.8g} {ratio:.1f} {prior:.2f} {r['arrival']} {r['before_L']:.8g} "
                      f"{d['B'][L,0,0]:.9g} {d['A'][-1,0,0]:.9g} "
                      f"{r['dirty_entropy']:.8g} {r['dirty_neg']:.8g} "
                      f"{r['final_entropy']:.8g} {r['final_neg']:.9g} {mismatch}")
                if phi == .04 and ratio == 2:
                    print('  I/X product trace by tick. Each column is a separate intervention direction.')
                    print('  tick B+ports B A+ports A')
                    for tick in range(2*L+1):
                        print(' ', tick, *(f"{d[key][tick,0,0]:.8g}"
                                           for key in ('Bport','B','Aport','A')))
    print('\nCounterfactual instantaneous pair gate, B distances at t=0 for product I/X')
    for phi in (.04, math.pi/2, math.pi):
        direct = ideal(phi, True, .5)
        value = response(marginal(direct, [0]), 'A')[0, 0]
        acausal.append(value)
        print(f'Phi={phi:.8g} D_B={value:.10g}')
    print('\nMaximum prearrival distance by receiving subsystem and input class')
    for k in sorted(pre_class):
        print(k, f'{pre_class[k]:.9g}')

    def check(name, ok):
        print('PASS' if ok else 'FAIL', name)
        tests.append(ok)

    print('\nScientific hypotheses')
    print('FAIL' if counts['long_fail'] else 'PASS', 'longer length is minimum terminal time,',
          counts['long_fail'], 'violations in', counts['unequal_resolved'], 'unequal resolved circuits')
    print('FAIL' if counts['mean_fail'] else 'PASS', 'fixed p0=.5 implements actual mean p=.23,',
          counts['mean_fail'], 'violations in', counts['unmatched_prior'], 'circuits, minimum distance',
          f'{min_mismatch:.10g}')
    print('\nImplementation checks across', counts['circuits'], 'circuits')
    for name, value in sorted(pre.items()):
        check(f'{name} prearrival max {value:.9g}', value <= 1.e-14)
    for name, value in sorted(err.items()):
        check(f'{name} max error {value:.9g}', value < 1.e-12)
    check('first product I/X distinction at shortest route iff resolved', arrival_ok)
    check('acausal direct gate at tick zero detected', min(acausal) > .01)
    check('unmatched prior mismatch detected', min_mismatch > .005)
    print('Implementation checks passed', sum(tests), 'of', len(tests))
    if not all(tests):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
