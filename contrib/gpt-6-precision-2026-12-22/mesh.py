"""Fixed dyadic mesh alignment for Rule 26. See MESH_PLAN.md for preregistration."""
import numpy as np

A, B, C = (0, 1, 2, 4, 8), (0, 4, 6, 7, 8), (0, 4, 8)
F = tuple(sorted(set(A) | set(B)))
N = len(F) - 1
TOL = 1e-13
SQ = np.sqrt(2)


def cells(grid):
    return list(zip(grid, grid[1:]))


def overlap(left, right):
    """Integrate normalized indicator products directly, in units of 1/8."""
    return np.array([[max(0, min(b, d) - max(a, c)) / np.sqrt((b-a)*(d-c))
                      for c, d in cells(right)] for a, b in cells(left)])


def tree(grid):
    """Map original cells + local detail slots to common refinement via sibling gates."""
    count = len(grid) - 1
    eye = np.eye(N)
    rows = dict(zip(cells(grid), eye[:count]))
    owners = cells(grid)
    depth = 0
    while set(rows) != set(cells(F)):
        depth += 1
        if depth > N:
            raise ValueError("Incompatible refinement")
        for (a, b), u in sorted(rows.copy().items()):
            if (a, b) in cells(F):
                continue
            mid = (a+b)//2
            v = eye[len(owners)]
            owners.append((a, b))
            del rows[a, b]
            rows[a, mid] = (u+v)/SQ
            rows[mid, b] = (u-v)/SQ
    q = np.stack([rows[p] for p in cells(F)])
    embed = np.array([[np.sqrt((b-a)/(d-c)) if c <= a and b <= d else 0.
                       for c, d in cells(grid)] for a, b in cells(F)])
    outside = max((abs(q[j, k]) for j, (a, b) in enumerate(cells(F))
                   for k, (c, d) in enumerate(owners) if not c <= a < b <= d), default=0.)
    return q, dict(depth=abs(depth-2), support=outside,
                   unitary=np.max(abs(q.T @ q-eye)), embedding=np.max(abs(q[:, :count]-embed)))


def prob(x):
    return np.vdot(x, x).real


def uniform(grid):
    return np.sqrt(np.diff(grid)/8)


def evolution(grid, mode):
    x = np.array(F[:-1])
    if mode == "none":
        sign = np.zeros(N)
    elif mode == "constant":
        sign = np.where(x < 4, 1, -1)
    else:
        inside = x >= 4 if grid == A else x < 4
        sign = np.where(inside, np.where(x % 4 < 2, 1, -1), 0)
    return np.exp(1j * np.pi/3 * sign)


def ports(pair):
    """Unconditional bright/dark probabilities, conditional bright probability, visibility."""
    u, v = pair
    bright, dark = prob(u+v)/4, prob(u-v)/4
    weight = bright + dark
    return np.array([bright, dark, bright/weight, abs(np.vdot(u, v))/weight])


def distance(rho, sigma):
    return np.sum(abs(np.linalg.eigvalsh(rho-sigma)))/2


def main():
    errors = {}

    def check(label, value, target=0):
        err = np.max(np.abs(np.asarray(value)-target))
        if not np.isfinite(err):
            raise ArithmeticError(label)
        errors[label] = max(errors.get(label, 0.), float(err))

    print("Boundaries in eighths", "A", A, "B", B, "C", C, "F", F)
    q = {}
    for mesh in (A, B, C):
        q[mesh], residuals = tree(mesh)
        print("Tree", mesh, "coarse modes", len(mesh)-1, "detail modes", N+1-len(mesh))
        for key, val in residuals.items():
            check(key, val)
    ea, eb = q[A][:, :4], q[B][:, :4]
    check("cross-basis overlap", ea.T @ eb, overlap(A, B))
    aligned = np.vdot(ea @ uniform(A), eb @ uniform(B))
    naive = np.vdot(uniform(A), uniform(B))
    print(f"Uniform input overlap   aligned {aligned:.15g}   by index {naive:.15g}")
    check("uniform alignment", aligned, 1)
    check("index control", naive, (2+SQ)/4)

    full, restored, projected, attempted = [], [], [], []
    losses = []
    z = np.array([1, 1j, -2, 3-1j])
    for mesh in (A, B):
        for mode in ("none", "constant", "stress"):
            phase = evolution(mesh, mode)
            for i, x in enumerate([uniform(mesh), *np.eye(4), z/np.linalg.norm(z)]):
                state = np.pad(x, (0, 2))
                fine = phase * (q[mesh] @ state)
                own = q[mesh].T @ fine
                packed = q[C].T @ fine
                back = phase.conj() * (q[C] @ packed)
                check("full inverse including empty slots", q[mesh].T @ back, state)
                check("full norm", prob(packed), 1)
                lost_a, lost_c = prob(own[4:]), prob(packed[2:])
                check("projection vs details", [1-prob(own[:4]), 1-prob(packed[:2])],
                      [lost_a, lost_c])
                if mode != "stress":
                    check("constant phase branch leakage", lost_a)
                    if i == 0:
                        check("uniform control on C", lost_c)
                if i == 5 or i == 0:
                    print(mesh, mode, "uniform" if i == 0 else "complex",
                          f"detail probabilities   own {lost_a:.15g}   C {lost_c:.15g}")
                if mode == "stress" and i == 0:
                    check("stress loss formula", [lost_a, lost_c], 3/8)
                    losses.extend([lost_a, lost_c])
                    full.append(packed)
                    restored.append(back)
                    projected.append(packed[:2])
                    attempted.append(phase.conj() * (q[C][:, :2] @ packed[:2]))

    print("Lossless coarse-only hypothesis", "FAIL" if max(losses) > TOL else "PASS")
    print("Columns: bright, dark, bright conditional on retained norm, visibility")
    for name, pair in (("Full", full), ("Projected", projected), ("Reversed", restored),
                       ("Projected then reversed", attempted)):
        print(name, *(f"{v:.15g}" for v in ports(pair)))
    check("stress overlap", np.vdot(*full), 1/2)
    check("full interference", ports(full), [3/4, 1/4, 3/4, 1/2])
    check("coarse interference", ports(projected)[:3], [9/16, 1/16, 9/10])
    check("reverse interference", ports(restored), [1, 0, 1, 1])

    # Each row is Bob's unnormalized post-measurement path + space vector.
    # No outcome is sent to Bob. Sum the two density operators without postselection.
    joint = np.zeros((2, 2*N), complex)
    joint[0, :N], joint[1, N:] = full[0]/SQ, full[1]/SQ
    c, s = np.cos(np.pi/7), np.sin(np.pi/7)
    bases = dict(Z=np.eye(2), X=np.array([[1, 1], [1, -1]])/SQ,
                 Y=np.array([[1, 1], [1j, -1j]])/SQ, tilted=np.array([[c, -s], [s, c]]))
    ref = joint.T @ joint.conj()
    for name, basis in bases.items():
        outcomes = basis.conj().T @ joint
        rho = outcomes.T @ outcomes.conj()
        d = distance(rho, ref)
        print("Fixed encoding, remote basis", name, f"unconditional trace distance {d:.3e}")
        check("unconditional trace distance", d)
    chosen = [np.outer(v, v.conj())/prob(v) for v in joint]
    print(f"Selected Z branches, trace distance {distance(*chosen):.15g}")
    check("conditional control", distance(*chosen), 1)
    for label, err in errors.items():
        print("PASS" if err <= TOL else "FAIL", label, f"max error {err:.3e}")
    if max(errors.values()) > TOL:
        raise SystemExit("Registered numerical criterion failed")


if __name__ == "__main__":
    main()
