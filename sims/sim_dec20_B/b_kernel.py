"""Test B kernel (plan V2): one 1D ring, one probe (Bob's) whose coin angle is m exp(-U), a source that is a two-place system (L, R; it sat at O
before the split) entangled with Alice's qubit, and ONE joint state table.  The rules differ only in the map from the table / board / record to U.

A rule and a setting of Alice (Z or X, measured at t = 0) give a list of GROUPS.  A group is one classical history together with one outcome of
Alice; inside a group the components (place s, amplitude, probe state) are coherent, different groups add as probabilities.  All squared
amplitudes over all groups sum to 1."""
import itertools
import math

import numpy as np

import b_lib as B

RULES = ('R0', 'R1a', 'R1b', 'R2', 'R3', 'R4', 'R5a', 'R5b_far', 'R5b_near', 'R6a', 'R6a_cond', 'R6b')
r2 = 1/math.sqrt(2)


class Theater:
    def __init__(self, cfg, U0, lamT=1.0, burn=None, eps_over_U0=0.1, r5b=None, probe=None, places=None):
        self.N, self.m, self.T, self.U0 = cfg['N'], cfg['m'], cfg['T'], U0
        x = np.arange(self.N, dtype=float)
        self.x = x
        xL, xR = places if places else (cfg['xL'], cfg['xR'])
        xO = cfg.get('xO', 0.5*(xL + xR))
        self.shape = dict(L=B.lorentz(x, xL, cfg['w'], self.N), R=B.lorentz(x, xR, cfg['w'], self.N), O=B.lorentz(x, xO, cfg['w'], self.N))
        self.psi0 = probe if probe is not None else B.packet(self.N, cfg['x0'], cfg['sig'], cfg['k'], self.m)
        self.lamT, self.burn, self.eps, self.r5b = lamT, burn, eps_over_U0*U0, r5b
        self.cache = {}

    # ---- fields.  A descriptor is ('lin', cL, cR, cO) or ('merged', s): U0 x (cL shape_L + cR shape_R + cO shape_O), or the R6a field of branch s
    def U(self, desc):
        if desc[0] == 'lin':
            return self.U0*(desc[1]*self.shape['L'] + desc[2]*self.shape['R'] + desc[3]*self.shape['O'])
        UL, UR = self.U0*self.shape['L'], self.U0*self.shape['R']
        same = np.abs(UL - UR) < self.eps
        return np.where(same, 0.5*(UL + UR), UL if desc[1] == 0 else UR)

    def evolve(self, sched):
        """probe state after the schedule ((T1, desc1), (T2, desc2), ...); prefixes are cached"""
        if sched not in self.cache:
            psi = self.evolve(sched[:-1]) if len(sched) > 1 else self.psi0
            T, desc = sched[-1]
            self.cache[sched] = B.walk_static(psi, self.m*np.exp(-self.U(desc)), T)
        return self.cache[sched]

    def full(self, desc):
        return self.evolve(((self.T, desc),))

    def front(self, s, which):
        """R5b: field of O until the news of the posting (place s found) arrives, then the field of s"""
        key = ('front', s, which)
        if key not in self.cache:
            dA = self.r5b['far'] if which == 'far' else self.r5b['near']
            arr = (dA + B.ring(self.x, self.r5b['x_alice'], self.N)).astype(np.int64)
            self.cache[key] = B.walk_switch(self.psi0, self.m*np.exp(-self.U(O_)), self.m*np.exp(-self.U(L_ if s == 0 else R_)), arr, self.T)
        return self.cache[key]

    # ---- rules
    def groups(self, rule, setting):
        f, T = self.full, self.T
        br = (f(L_), f(R_))                                               # per-branch probe states
        if rule in ('R2', 'R1a', 'R5a', 'R6a_cond', 'R5b_far', 'R5b_near') and setting == 'Z':
            if rule.startswith('R5b'):
                st = (self.front(0, rule[4:]), self.front(1, rule[4:]))
            else:
                st = br                                                   # the posting conditions the mean / moves the settled field at t = 0
            return [[(0, r2, st[0])], [(1, r2, st[1])]]
        if rule == 'R2':
            return [[(0, 0.5, br[0]), (1, sg*0.5, br[1])] for sg in (1, -1)]
        if rule in ('R1a', 'R1b'):
            pm = f(M_)
            if setting == 'Z':                                            # only R1b gets here: the mean is never conditioned
                return [[(0, r2, pm)], [(1, r2, pm)]]
            return [[(0, 0.5, pm), (1, sg*0.5, pm)] for sg in (1, -1)]
        if rule in ('R5a', 'R5b_far', 'R5b_near'):                        # X: nothing resolves the place; the field stays at O
            po = f(O_)
            return [[(0, 0.5, po), (1, sg*0.5, po)] for sg in (1, -1)]
        if rule in ('R6a', 'R6a_cond'):
            mg = (f(('merged', 0)), f(('merged', 1)))
            if setting == 'Z':                                            # R6a: merged cells keep the unconditioned mean
                return [[(0, r2, mg[0])], [(1, r2, mg[1])]]
            return [[(0, 0.5, mg[0]), (1, sg*0.5, mg[1])] for sg in (1, -1)]
        if rule in ('R3', 'R6b'):
            q = 0.5*(1 + math.exp(-self.lamT)) if rule == 'R3' else 0.5   # dephasing = with probability 1 - q the sign of the R amplitude flips
            out = []
            for flip, w in ((1, q), (-1, 1 - q)):
                a = math.sqrt(w)
                if setting == 'Z':
                    out += [[(0, a*r2, br[0])], [(1, a*r2, br[1])]]
                else:
                    out += [[(0, a*0.5, br[0]), (1, a*flip*sg*0.5, br[1])] for sg in (1, -1)]
            return out
        if rule == 'R4':                                                  # hidden place h: U = U_h in every branch
            if setting == 'Z':                                            # a place measurement returns h
                return [[(0, r2, br[0])], [(1, r2, br[1])]]
            return [[(0, 0.5*r2, br[h]), (1, sg*0.5*r2, br[h])] for h in (0, 1) for sg in (1, -1)]      # outcomes by the Born rule, blind to h
        if rule == 'R0':
            K, p0, p1 = self.burn['K'], self.burn['p0'], self.burn['p1']
            Te = T//K
            out = []
            for rec in itertools.product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=K):          # (hit at L, hit at R) per epoch
                sched, nL, nR = [], 0, 0
                for j in range(K):
                    eL = (nL/j - p0)/(p1 - p0) if j else 0.0
                    eR = (nR/j - p0)/(p1 - p0) if j else 0.0
                    sched.append((Te, ('lin', eL, eR, 0.0)))
                    nL, nR = nL + rec[j][0], nR + rec[j][1]
                phi = self.evolve(tuple(sched))
                wL = math.prod(math.sqrt((p1 if hL else 1 - p1)*(p0 if hR else 1 - p0)) for hL, hR in rec)     # Kraus weight, source at L
                wR = math.prod(math.sqrt((p0 if hL else 1 - p0)*(p1 if hR else 1 - p1)) for hL, hR in rec)     # source at R
                if setting == 'Z':
                    out += [[(0, r2*wL, phi)], [(1, r2*wR, phi)]]
                else:
                    out += [[(0, 0.5*wL, phi), (1, sg*0.5*wR, phi)] for sg in (1, -1)]
            return out
        raise ValueError(rule)

    # ---- Bob
    def bob(self, groups, theta):
        """P[port, cell]: Bob recombines the source at angle theta (port + = cos|L> + sin|R>) and records the probe's cell"""
        P = np.zeros((2, self.N))
        for g in groups:
            for b, (cL, cR) in enumerate(((math.cos(theta), math.sin(theta)), (-math.sin(theta), math.cos(theta)))):
                v = sum((cL if s == 0 else cR)*a*phi for s, a, phi in g)
                P[b] += (np.abs(v)**2).sum(0)
        return P

    def tv(self, rule, theta):
        """total-variation distance of Bob's statistics between Alice Z and Alice X: (joint (port, cell), probe cell only)"""
        PZ, PX = self.bob(self.groups(rule, 'Z'), theta), self.bob(self.groups(rule, 'X'), theta)
        return 0.5*np.abs(PZ - PX).sum(), 0.5*np.abs(PZ.sum(0) - PX.sum(0)).sum()

    def superposed(self, rule):
        """groups for a source prepared in (|L> + |R>)/sqrt(2) with no Alice (= her X outcome '+', renormalised)"""
        gs = self.groups(rule, 'X')
        keep = [g for g in gs if len(g) == 2 and (g[0][1]*g[1][1]).real > 0] if rule not in ('R3', 'R6b') else None
        if keep is None:                                                  # dephasing flips the relative sign itself: take sg = +1 of each flip
            keep = gs[0::2]
        return [[(s, a*math.sqrt(2), phi) for s, a, phi in g] for g in keep]

    def vis_dist(self, rule):
        """(V, D): source fringe visibility 2|rho_LR|, and the trace distance between the probe states that go with 'field / source at L' and 'at R'"""
        gs = self.superposed(rule)
        rho_lr = sum(g[0][1]*np.conj(g[1][1])*np.vdot(g[1][2], g[0][2]) for g in gs)
        if rule == 'R4':                                                  # the probe carries h, not the quantum place
            vecs, coefs = [self.full(L_), self.full(R_)], [1.0, -1.0]
        else:
            pL = sum(abs(g[0][1])**2 for g in gs)
            pR = sum(abs(g[1][1])**2 for g in gs)
            vecs = [g[0][2] for g in gs] + [g[1][2] for g in gs]
            coefs = [abs(g[0][1])**2/pL for g in gs] + [-abs(g[1][1])**2/pR for g in gs]
        return 2*abs(rho_lr), 0.5*B.trace_norm_mixture(vecs, coefs)

    def negativity(self, rule):
        """negativity between the source (qubit) and the probe for the superposed preparation"""
        gs = self.superposed(rule)
        vecs = np.array([phi.reshape(-1) for g in gs for _s, _a, phi in g])
        _u, sv, vh = np.linalg.svd(vecs, full_matrices=False)
        basis = vh[sv > 1e-10*sv[0]]
        r = len(basis)
        rho = np.zeros((2*r, 2*r), complex)
        for g in gs:
            v = np.zeros((2, r), complex)
            for s, a, phi in g:
                v[s] += a*(basis.conj() @ phi.reshape(-1))
            v = v.reshape(-1)
            rho += np.outer(v, v.conj())
        return B.negativity(rho, 2, r) + (float(np.trace(rho).real),)


L_, R_, O_, M_ = ('lin', 1.0, 0.0, 0.0), ('lin', 0.0, 1.0, 0.0), ('lin', 0.0, 0.0, 1.0), ('lin', 0.5, 0.5, 0.0)
