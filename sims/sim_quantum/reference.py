"""Independent state-vector reference.  Does NOT import engine.py and knows nothing about
lattices, ticks, packets, merging or boards.

Each experiment is written as an abstract optical circuit on *rails* (spatial modes,
optionally split into time bins) x polarisation, using dense numpy tensors in first
quantisation (one tensor factor per particle; markers are qubits).  All measurements are
deferred to the end (valid: no feed-forward in any test).  Identical bosons are handled by
symmetrising the first-quantised input state over the photons that can overlap.

Physical conventions (shared physical spec, independently implemented):
  beam splitter: transmitted keeps travel direction, amplitude t; reflected amplitude i r.
  mirror amplitude 1.  PBS: H transmits, V reflects, amplitude 1.
  rotator R(th): H -> cos th H + sin th V.
"""
import itertools
import math
import numpy as np


class Reg:
    def __init__(self, dims):
        self.dims = list(dims)
        self.psi = np.zeros(self.dims, complex)

    def set(self, idx, amp):
        self.psi[tuple(idx)] += amp

    def normalise(self):
        self.psi /= np.linalg.norm(self.psi)

    def op1(self, k, U):
        psi = np.tensordot(U, self.psi, axes=([1], [k]))
        self.psi = np.moveaxis(psi, 0, k)

    def op_all(self, ks, U):
        for k in ks:
            self.op1(k, U)

    def op2(self, k, l, U):
        dk, dl = self.dims[k], self.dims[l]
        U4 = U.reshape(dk, dl, dk, dl)
        psi = np.tensordot(U4, self.psi, axes=([2, 3], [k, l]))
        self.psi = np.moveaxis(psi, [0, 1], [k, l])

    def symmetrise(self, a, b):
        sw = np.swapaxes(self.psi, a, b)
        self.psi = self.psi + sw
        self.normalise()

    def distribution(self, outcome_of):
        dist = {}
        p = np.abs(self.psi) ** 2
        for idx in zip(*np.nonzero(p > 1e-30)):
            key = outcome_of(tuple(int(i) for i in idx))
            dist[key] = dist.get(key, 0.0) + float(p[idx])
        return dist


# --------------------------------------------------------------- single-particle optics
class Optics:
    """Single-photon space: rails x pol, index = rail*2 + pol."""

    def __init__(self, rails):
        self.R = rails
        self.d = 2 * rails

    def I(self):
        return np.eye(self.d, dtype=complex)

    def bs(self, h, v, T=0.5):
        """h = horizontal-travel input/output port, v = vertical-travel port."""
        t, r = math.sqrt(T), math.sqrt(1 - T)
        M = self.I()
        for p in (0, 1):
            H, V = 2 * h + p, 2 * v + p
            M[H, H] = t
            M[V, V] = t
            M[H, V] = 1j * r
            M[V, H] = 1j * r
        return M

    def phase(self, rail, phi):
        M = self.I()
        for p in (0, 1):
            M[2 * rail + p, 2 * rail + p] = np.exp(1j * phi)
        return M

    def swap(self, a, b):
        M = self.I()
        for p in (0, 1):
            i, j = 2 * a + p, 2 * b + p
            M[i, i] = M[j, j] = 0
            M[i, j] = M[j, i] = 1
        return M

    def pol(self, rail, U2):
        M = self.I()
        M[2 * rail:2 * rail + 2, 2 * rail:2 * rail + 2] = U2
        return M

    def pbs(self, rail, vrail):
        """H stays on `rail`; V is moved to `vrail` (which must be empty)."""
        M = self.I()
        i, j = 2 * rail + 1, 2 * vrail + 1
        M[i, i] = M[j, j] = 0
        M[i, j] = M[j, i] = 1
        return M


def R(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]], complex)


U_X = R(-math.pi / 4)                                    # maps D=(H+V)/sqrt2 -> H
U_Y = np.array([[1, -1j], [1, 1j]], complex) / math.sqrt(2)  # maps R=(H+iV)/sqrt2 -> H
HAD = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)


def marker_coupling(opt, rail, chi):
    """Photon on `rail` rotates marker qubit by chi.  Returns (d_photon*2)^2 matrix."""
    P = np.zeros((opt.d, opt.d), complex)
    for p in (0, 1):
        P[2 * rail + p, 2 * rail + p] = 1
    return np.kron(P, R(chi)) + np.kron(opt.I() - P, np.eye(2))


def rail_of(i):
    return i // 2


def pol_of(i):
    return i % 2


# =============================================================== experiments
def beam_splitter(T):
    o = Optics(2)            # rail 0 = horizontal (transmitted), 1 = vertical (reflected)
    r = Reg([o.d])
    r.set([0], 1)
    r.op1(0, o.bs(0, 1, T))
    return r.distribution(lambda i: ('T',) if rail_of(i[0]) == 0 else ('R',))


def mach_zehnder(phi, chis=(), readout=None, T1=0.5, T2=0.5):
    """MZ: rail 0 = lower arm (transmitted at BS1), rail 1 = upper arm (reflected).
    Phase phi and the markers (couplings chis) sit in the upper arm.  Mirrors swap the
    travel direction of both arms, so at BS2 the upper arm enters the horizontal port.
    Outputs: horizontal -> 'DE', vertical -> 'DN'.
    readout: None, or angle beta: every marker measured in basis {R(beta)|0>, R(beta)|1>}
    (outcome 'm+'/'m-' for a single marker)."""
    o = Optics(2)
    n = len(chis)
    r = Reg([o.d] + [2] * n)
    r.set([0] + [0] * n, 1)
    r.op1(0, o.bs(0, 1, T1))
    r.op1(0, o.phase(1, phi))
    for k, chi in enumerate(chis):
        r.op2(0, 1 + k, marker_coupling(o, 1, chi))
    r.op1(0, o.swap(0, 1))
    r.op1(0, o.bs(0, 1, T2))
    if readout is not None:
        for k in range(n):
            r.op1(1 + k, R(-readout))

    def key(i):
        ph = 'DE' if rail_of(i[0]) == 0 else 'DN'
        if readout is None:
            return (ph,)
        return (ph,) + tuple('m+' if i[1 + k] == 0 else 'm-' for k in range(n))
    return r.distribution(key)


def mz_unequal(phi, delta):
    """MZ whose lower arm is longer by delta ticks.  delta>0: the two arms arrive in
    different time bins, so they are different modes (wavepacket = one cell).
    Rails: 0 lower-early, 1 upper-early, 2 lower-late, 3 upper-late (late = +delta)."""
    o = Optics(4)
    r = Reg([o.d])
    r.set([0], 1)
    r.op1(0, o.bs(0, 1, 0.5))
    r.op1(0, o.phase(1, phi))
    if delta:
        r.op1(0, o.swap(0, 2))        # lower arm delayed into the late bin
    r.op1(0, o.swap(0, 1))            # mirrors (early bin)
    r.op1(0, o.swap(2, 3))            # mirrors (late bin)
    r.op1(0, o.bs(0, 1, 0.5))         # BS2 acts on each time bin separately
    r.op1(0, o.bs(2, 3, 0.5))

    def key(i):
        rl = rail_of(i[0])
        return ('DE',) if rl in (0, 2) else ('DN',)
    return r.distribution(key)


def nested(phi, theta):
    """Outer MZ (phase phi on the lower arm) with an inner MZ (phase theta on its upper
    sub-arm) in the outer upper arm; the inner vertical output goes to D_in.
    Rails: 0 = outer lower L, 1 = outer upper U / inner lower, 2 = inner upper."""
    o = Optics(3)
    r = Reg([o.d])
    r.set([0], 1)
    r.op1(0, o.bs(0, 1))          # BS1: L (h, transmitted) / U (v, reflected)
    # U turns E at a mirror -> enters BS_a in its horizontal port
    r.op1(0, o.bs(1, 2))          # BS_a: transmitted (h) stays rail 1, reflected -> rail 2
    r.op1(0, o.phase(2, theta))
    # inner mirrors: rail 1 (inner lower) now travels N (v port), rail 2 travels E (h port)
    r.op1(0, o.bs(2, 1))          # BS_b(h=rail2, v=rail1): rail2 -> E output, rail1 -> N output
    r.op1(0, o.phase(0, phi))
    # L reflects at a mirror and enters BS2 vertically; inner E output enters horizontally
    r.op1(0, o.bs(2, 0))          # BS2(h=rail2, v=rail0): rail2 -> DE, rail0 -> DN

    def key(i):
        return {0: ('DN',), 1: ('Din',), 2: ('DE',)}[rail_of(i[0])]
    return r.distribution(key)


def bell(a, b, bob_mz_phi=None, alice_measures=True):
    """Pair (|HH>+|VV>)/sqrt2.  Each side: rotator R(-angle), PBS: H -> '+', V -> '-'.
    Bob may instead send his photon through a polarisation-blind MZ with phase phi
    (outputs 'B1' (horizontal) / 'B2' (vertical)).  Alice may not measure (photon lost)."""
    oa = Optics(1)
    ob = Optics(2)
    r = Reg([2, ob.d])
    r.set([0, 0], 1 / math.sqrt(2))
    r.set([1, 1], 1 / math.sqrt(2))
    if alice_measures:
        r.op1(0, R(-a))
    if bob_mz_phi is None:
        r.op1(1, ob.pol(0, R(-b)))
    else:
        r.op1(1, ob.bs(0, 1))
        r.op1(1, ob.phase(1, bob_mz_phi))
        r.op1(1, ob.swap(0, 1))
        r.op1(1, ob.bs(0, 1))

    def key(i):
        A = (('+' if i[0] == 0 else '-'),) if alice_measures else ()
        if bob_mz_phi is None:
            Bk = '+' if pol_of(i[1]) == 0 else '-'
        else:
            Bk = 'B1' if rail_of(i[1]) == 0 else 'B2'
        return (A[0] if A else 'none', Bk)
    return r.distribution(key)


def ghz(bases):
    """(|HHH>+|VVV>)/sqrt2, each photon measured in X ('x') or Y ('y') basis: '+' if H after
    the basis unitary."""
    r = Reg([2, 2, 2])
    r.set([0, 0, 0], 1 / math.sqrt(2))
    r.set([1, 1, 1], 1 / math.sqrt(2))
    for k, bs in enumerate(bases):
        r.op1(k, U_X if bs == 'x' else U_Y)
    return r.distribution(lambda i: tuple('+' if v == 0 else '-' for v in i))


def hom(boson=True, pol2=0, delay=False):
    """Two photons enter a 50/50 BS through the two ports.  Rails 0 = horizontal port,
    1 = vertical port (early), 2/3 = same ports in a late time bin (delay of photon 2).
    Output key: sorted tuple of detector names ('DE' horizontal, 'DN' vertical), one
    entry per photon."""
    o = Optics(4)
    r = Reg([o.d, o.d])
    r.set([0 * 2 + 0, (3 if delay else 1) * 2 + pol2], 1)
    if boson:
        r.symmetrise(0, 1)
    U = o.bs(0, 1) @ np.eye(o.d)
    U = o.bs(2, 3) @ U
    r.op_all([0, 1], U)

    def key(i):
        return tuple(sorted('DE' if rail_of(k) in (0, 2) else 'DN' for k in i))
    return r.distribution(key)


def swap_gate(a, b):
    """Entanglement swapping with a CNOT-cell Bell measurement.  Photons 1,2 and 3,4 are
    each in (|HH>+|VV>)/sqrt2; CNOT(control 2, target 3); Hadamard on 2; measure 2,3 in H/V;
    photons 1 and 4 measured with rotators R(-a), R(-b)."""
    r = Reg([2, 2, 2, 2])
    for x in (0, 1):
        for y in (0, 1):
            r.set([x, x, y, y], 0.5)
    C = np.zeros((4, 4), complex)
    for c in (0, 1):
        for t in (0, 1):
            C[c * 2 + (t ^ c), c * 2 + t] = 1
    r.op2(1, 2, C)
    r.op1(1, HAD)
    r.op1(0, R(-a))
    r.op1(3, R(-b))
    s = lambda v: '+' if v == 0 else '-'
    return r.distribution(lambda i: (s(i[0]), 'H' if i[1] == 0 else 'V', 'H' if i[2] == 0 else 'V', s(i[3])))


def swap_linear(a, b, boson=True):
    """Entanglement swapping with a linear-optics Bell measurement: photons 2 and 3 meet on a
    50/50 BS (2 enters the horizontal port, 3 the vertical port); each output passes a PBS
    and H/V detectors.  Photons 1 and 4 measured with R(-a), R(-b).
    Photon 2/3 space: rails 0 (horizontal port/output 'E'), 1 (vertical port/output 'N').
    Key: (out1, sorted BSM clicks, out4)."""
    o = Optics(2)
    r = Reg([2, o.d, o.d, 2])
    for x in (0, 1):
        for y in (0, 1):
            r.set([x, 0 * 2 + x, 1 * 2 + y, y], 0.5)
    if boson:
        r.symmetrise(1, 2)
    r.op_all([1, 2], o.bs(0, 1))
    r.op1(0, R(-a))
    r.op1(3, R(-b))
    s = lambda v: '+' if v == 0 else '-'

    def key(i):
        clicks = tuple(sorted(('E' if rail_of(k) == 0 else 'N') + ('H' if pol_of(k) == 0 else 'V')
                              for k in (i[1], i[2])))
        return (s(i[0]), clicks, s(i[3]))
    return r.distribution(key)


# --------------------------------------------------------------- derived quantities
def E_corr(dist, ia=0, ib=1):
    e = 0.0
    for k, p in dist.items():
        sa = {'+': 1, '-': -1}.get(k[ia], 0)
        sb = {'+': 1, '-': -1}.get(k[ib], 0)
        e += sa * sb * p
    return e
