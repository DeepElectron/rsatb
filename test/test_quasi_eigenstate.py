"""Quasi-eigenstates against exact diagonalization.

A state must be normalized in the overlap, carry the energy it reports, and --
over many samples -- weight each eigenstate by a Gaussian in E - E_n. The last
one is the definition, and it is what a state seeded without the overlap's
S^-1 covariance fails while still sitting at the right energy.
"""

import copy
import json
import pathlib

import pytest

pytest.importorskip("mpi4py.MPI")   # MPI is initialized before rsatb uses it
np = pytest.importorskip("numpy")
linalg = pytest.importorskip("scipy.linalg")
pytest.importorskip("rsatb")
pytest.importorskip("_rsatb")     # on the path once rsatb is imported

from rsatb.cli import main  # noqa: E402
from rsatb.inputs import build_calculation, load_and_resolve, templates  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIAMOND = ROOT / "test" / "data" / "diamond"
GAAS = ROOT / "examples" / "abacus_nextham"
K = [0.13, -0.21, 0.07]


def _calculation(document, tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    resolved, issues = load_and_resolve(str(path))
    assert not [i for i in issues if i.is_error], issues
    return build_calculation(resolved)[0]


def _dense(calc, which, k=0):
    rows, cols, values = calc._cpp_obj.dump_operator_coo(which, 0, k)
    size = int(max(rows.max(), cols.max())) + 1
    out = np.zeros((size, size), dtype=complex)
    np.add.at(out, (rows, cols), values)
    return out


def _graphene():
    document = copy.deepcopy(templates.get("sktb"))
    document["structure"]["supercell"] = [3, 3, 1]
    document["run"]["kpoints"] = [[0.0, 0.0, 0.0], [0.13, -0.21, 0.0]]
    return document


def _diamond(form):
    names = sorted(p.name for p in DIAMOND.glob("*.orb"))
    return {
        "structure": {"file": str(DIAMOND / "conf.vasp")},
        "model": {"type": "lcao", "orbitals": {"dir": str(DIAMOND), "names": names},
                  "hamiltonian": {"path": str(DIAMOND / "hamiltonians.h5")}},
        "run": {"kpoints": [K], "preconditioner": {
            "operator_form": form, "maxiter": 0 if form == "solve" else 30, "tol": 1e-9, "sptol": 0.0}},
        "tasks": [{"type": "energy_bounds"}],
    }


def _gaas():
    text = (GAAS / "gaas_soc_nextham.json").read_text()
    document = json.loads(text.replace('"data/', '"' + str(GAAS / "data") + "/"))
    document["structure"].pop("supercell")
    document["run"].update(kpoints=[K], npar=1)
    return document


CASES = {"orthogonal": (_graphene, 1, 2.0), "solve": (lambda: _diamond("solve"), 0, 2.0),
         "sandwich": (lambda: _diamond("sandwich"), 0, 2.0), "spinor": (_gaas, 0, 1.0)}


@pytest.mark.order(-1)
@pytest.mark.parametrize("case", sorted(CASES))
def test_states_follow_the_exact_spectrum(case, tmp_path):
    make, k, spin_degeneracy = CASES[case]
    calc = _calculation(make(), tmp_path)
    h = _dense(calc, "H", k)
    # The sandwich form releases S, which does not depend on the form.
    s = (np.eye(len(h)) if case == "orthogonal" else
         _dense(_calculation(_diamond("solve"), tmp_path) if case == "sandwich" else calc, "S", k))
    e_n, vectors = linalg.eigh(h, s)

    eta, n_samples = 0.6, 3000
    energies = [e_n[len(e_n) // 2] + 0.1, e_n[1] + 0.3]
    out = calc.compute_quasi_eigenstates(energies, eta, n_samples=n_samples)
    states = out["coefficients"][k]
    assert states.dtype == complex and states.shape == (2, n_samples, len(h))
    assert list(out["orbital_index"]) == list(range(len(h)))

    for i, energy in enumerate(energies):
        c = states[i].T
        hc, sc = h @ c, s @ c
        assert np.abs(np.sum(c.conj() * sc, axis=0) - 1.0).max() < 1e-5
        mean = np.sum(c.conj() * hc, axis=0).real
        assert np.abs(mean - out["energy_mean"][k, i]).max() < 1e-4
        b = vectors.conj().T @ sc           # amplitude on each eigenstate
        spread = np.sqrt(np.maximum(0.0, (e_n ** 2) @ np.abs(b) ** 2 - mean ** 2))
        assert np.abs(spread - out["energy_spread"][k, i]).max() < 1e-3

        dos = out["dos"][k, i] / spin_degeneracy
        weights = (np.abs(b) ** 2 * dos).mean(axis=1)
        exact = np.exp(-((energy - e_n) / eta) ** 2 / 2) / (eta * np.sqrt(2 * np.pi))
        assert np.abs(weights - exact).max() < 0.1 * exact.max()
        assert dos.mean() == pytest.approx(exact.sum(), rel=0.05)


@pytest.mark.order(-1)
def test_a_narrow_window_gives_the_eigenstate_with_the_documented_phase(tmp_path):
    """Graphene's upper band: c_B / c_A follows from sum_R t exp(-2 pi i k.(R + f_B - f_A))."""
    document = copy.deepcopy(templates.get("sktb"))
    document["run"]["kpoints"] = [[0.13, -0.21, 0.0]]
    calc = _calculation(document, tmp_path)
    h = _dense(calc, "H")
    upper = np.linalg.eigvalsh(h)[1]
    out = calc.compute_quasi_eigenstates([upper], 0.05)
    c = out["coefficients"][0, 0, 0]
    assert np.abs(h @ c - upper * c).max() < 1e-6

    positions = np.array(document["structure"]["positions"])
    cell = np.array(document["structure"]["cell"])
    k = np.array(document["run"]["kpoints"][0])
    total = 0.0
    for r in np.ndindex(5, 5):
        shift = np.array([r[0] - 2, r[1] - 2, 0])
        bond = positions[1] - positions[0] + shift @ cell
        if np.linalg.norm(bond) < 1.6:
            total += np.exp(-2j * np.pi * k @ np.linalg.solve(cell.T, bond))
    # t total c_B = E c_A with t = -2.7 and E = 2.7 |total|.
    expected = -abs(total) / total
    assert c[1] / c[0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.order(-1)
def test_the_task_writes_the_states_and_warns_in_a_gap(tmp_path, capsys):
    document = _graphene()
    document["tasks"] = [{"type": "quasi_eigenstate", "energies": [1.0, 8.55], "eta": 0.05,
                          "n_samples": 2}]
    document["output"] = {"dir": str(tmp_path / "out")}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    assert main(["run", str(path)]) == 0
    part = np.load(str(tmp_path / "out" / "quasi_eigenstate.rank00000.npz"))
    assert part["coefficients"].shape == (2, 2, 2, 18)
    assert np.iscomplexobj(part["coefficients"])
    assert list(part["k_index"]) == [0, 1]
    assert "no states within" in capsys.readouterr().out
