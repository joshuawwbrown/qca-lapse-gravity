"""Rule 26 single-copy channel test. Run with Python and NumPy. Read WEIGHTS_PLAN.md."""
import math
import numpy as np

TOL = 2e-15
I = np.eye(2, dtype=complex)
PLUS = np.array([1, 1], dtype=complex) / math.sqrt(2)
# Tag states in fixed order. Both r=1/2 preparations carry the same tag.
TAGS = (.25, .5, .75)
RS = (.5, .25)


def ketbra(psi):
    return np.outer(psi, psi.conj())


def distance(a, b):
    delta = a - b
    return float(np.abs(np.linalg.eigvalsh((delta + delta.conj().T)/2)).sum()/2)


def require(name, ok):
    print(f"{'PASS' if ok else 'FAIL'} {name}")
    if not ok:
        raise AssertionError(name)


def diagnostic(name, ok):
    print(f"{'PASS' if ok else 'FAIL'} {name} (physical requirement)")


def basis(r):
    return np.array([[math.sqrt(1-r), math.sqrt(r)],
                     [math.sqrt(r), -math.sqrt(1-r)]], dtype=complex)


def marginal(joint):
    """Trace out the source qubit and retain the probe."""
    return np.trace(joint.reshape(2, 2, 2, 2), axis1=0, axis2=2)


def prob1(rho):
    return float(rho[1, 1].real)


def phase(a):
    return np.diag([1., np.exp(1j*a)])


def turn(u, rho):
    return u @ rho @ u.conj().T


def uncertainty(u):
    return np.max(np.abs(u.conj().T @ u - np.eye(len(u))))


def source_ensembles():
    """Build the two steering ensembles in the source lab from a Bell pair."""
    bell = I.reshape(4)/math.sqrt(2)
    records = []
    for r in RS:
        states = []
        for vector in basis(r):
            # Unnormalized conditional source state, Alice's system traced out.
            op = np.kron(ketbra(vector), I)
            partial = np.trace(ketbra(op @ bell).reshape(2, 2, 2, 2), axis1=0, axis2=2)
            w = float(np.trace(partial).real)
            rho = partial / w
            states.append((w, rho))
            print(f"r={r:g} outcome={len(states)-1} weight={w:.16g} p={prob1(rho):.16g}")
            require("Bell outcome and conditional preparation",
                    abs(w-.5) <= TOL and distance(rho, ketbra(vector)) <= TOL)
        records.append(states)
    reduced = [sum(w*rho for w, rho in states) for states in records]
    mismatch = distance(*reduced)
    print(f"unlabelled input distance {mismatch:.5g}")
    require("equal source mixtures", mismatch <= TOL and all(
        distance(rho, I/2) <= TOL for rho in reduced))
    return records, reduced


def run(a, records, reduced):
    expected = (1-math.cos(a/4))/2
    print(f"\nA={a:.14g} rad, formula D={expected:.14g}, minimax floor={expected/2:.14g}")
    probe = ketbra(PLUS)
    readout = turn(phase(a/2), probe)
    coherent = np.diag([1., 1., 1., np.exp(1j*a)])
    fixed = phase(a/2)
    rotations = [phase(a*p) for p in TAGS]
    # Tag is a separate physical register, locally readable after transmission.
    tag_ops = [ketbra(t) for t in np.eye(len(TAGS))]
    tagged_rotation = sum(np.kron(t, np.kron(I, u)) for t, u in zip(tag_ops, rotations))
    errors = [uncertainty(u) for u in [coherent, fixed, tagged_rotation]+rotations]

    def joint_mean(s):
        # A prescribed state-dependent response, not a claim of a physical channel.
        u = phase(a*prob1(s))
        errors.append(uncertainty(u))
        return np.kron(s, turn(u, probe))

    def joint_coherent(s):
        return turn(coherent, np.kron(s, probe))

    def joint_bin(s):
        return np.kron(s, turn(fixed, probe))

    # Before the record arrives, use the unconditioned local source state.
    for label, control in [("causal density mean", joint_mean),
                           ("coherent phase", joint_coherent), ("one bin", joint_bin)]:
        out = [control(s) for s in reduced]
        shift = distance(*out)
        print(f"pre-arrival {label} joint trace distance {shift:.5g}")
        require("no pre-arrival dependence on remote basis", shift <= TOL)

    targets, tagged_inputs, tagged_probes = [], [], []
    norm_errors, tag_errors, coherent_errors, bin_errors = [], [], [], []
    for states in records:
        target = np.zeros_like(probe)
        incoming = np.zeros_like(tagged_rotation, dtype=complex)
        for w, s in states:
            ideal = marginal(joint_mean(s))
            target += w*ideal
            tag_index = int(np.argmin(np.abs(np.array(TAGS)-prob1(s))))
            incoming_state = np.kron(tag_ops[tag_index], np.kron(s, probe))
            incoming += w*incoming_state
            joint = turn(tagged_rotation, incoming_state)
            single = marginal(np.trace(joint.reshape(3, 4, 3, 4), axis1=0, axis2=2))
            tag_errors.append(distance(single, ideal))
            coherent_errors.append(distance(marginal(joint_coherent(s)), ideal))
            bin_errors.append(distance(marginal(joint_bin(s)), ideal))
            for rho in (s, ideal, single, joint, joint_coherent(s), joint_bin(s)):
                norm_errors.append(abs(np.trace(rho)-1))
        targets.append(target)
        tagged_inputs.append(incoming)
        out = turn(tagged_rotation, incoming)
        tagged_probes.append(marginal(np.trace(out.reshape(3, 4, 3, 4), axis1=0, axis2=2)))
    fringe = [np.trace(readout @ x).real for x in targets]
    delta = abs(fringe[1]-fringe[0])
    shift = distance(*targets)
    print(f"pure target averaged over each ensemble: P(+)={fringe[0]:.14g}, {fringe[1]:.14g}")
    print(f"absolute fringe difference {delta:.14g}, probe distance {shift:.14g}")
    require("componentwise mean obstruction matches formula",
            expected > .01 and max(abs(delta-expected), abs(shift-expected)) <= TOL)
    diagnostic("one fixed unlabelled channel realizes the exact mean on all four inputs",
               shift <= TOL)
    for name, discrepancies in (("coherent phase", coherent_errors), ("one bin", bin_errors)):
        worst = max(discrepancies)
        print(f"{name} worst pure-input probe error {worst:.14g}")
        require("expected tradeoff with exact pure target", worst+TOL >= expected/2)
        diagnostic(name + " realizes all pure targets", worst <= TOL)
    labelled_shift = distance(*tagged_inputs)
    after = distance(*tagged_probes)
    print(f"tagged input distance {labelled_shift:.14g}, max tagged probe error {max(tag_errors):.5g}")
    print(f"new hold after tag delivery, probe distance {after:.14g}")
    require("distinct physical inputs including weight register", labelled_shift > TOL)
    require("classical control realizes all target responses",
            max(tag_errors) <= TOL and abs(after-expected) <= TOL)
    print(f"maximum unitarity and normalization errors {max(errors):.5g}, {max(norm_errors):.5g}")
    require("unitary controls and normalized outputs", max(errors+norm_errors) <= TOL)


if __name__ == "__main__":
    preparations, mixtures = source_ensembles()
    for A in (math.pi, math.pi/3):
        run(A, preparations, mixtures)
