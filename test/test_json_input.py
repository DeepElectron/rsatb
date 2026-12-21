"""Tests for the JSON input interface and the CLI that reads it.

Everything here runs without the compiled extension and without MPI, which is
the property `rsatb check`, `rsatb doc`, `rsatb schema` and `rsatb template`
are supposed to have. The one test that computes is marked and skipped when
the extension is not importable.

    pytest test/test_json_input.py
"""

import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsatb.cli import main
from rsatb.inputs import check, report, spec, templates
from rsatb.inputs.nodes import ERROR, WARNING


def errors(issues):
    return [issue for issue in issues if issue.is_error]


def warnings(issues):
    return [issue for issue in issues if not issue.is_error]


def paths(issues):
    return [issue.path for issue in issues]


# --- templates -------------------------------------------------------------


@pytest.mark.parametrize("name", templates.names())
def test_every_template_validates_against_the_schema(name):
    """A template that no longer parses is a stale example, so this must hold."""
    _, issues = check.resolve(copy.deepcopy(templates.get(name)), check_paths=False)
    assert errors(issues) == [], [str(i) for i in errors(issues)]


@pytest.mark.parametrize("name", templates.names())
def test_every_template_has_a_description(name):
    assert templates.DESCRIPTIONS[name]


EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "examples")
EXAMPLES = sorted(f for f in os.listdir(EXAMPLE_DIR) if f.endswith(".json"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_example_input_is_well_formed(name):
    """Structure only: 06 deliberately points at a moire cell the user supplies."""
    document = check.load(os.path.join(EXAMPLE_DIR, name))
    _, issues = check.resolve(document, check_paths=False)
    assert errors(issues) == [], [str(i) for i in errors(issues)]


@pytest.mark.parametrize("name", [n for n in EXAMPLES if not n.startswith("06")])
def test_the_self_contained_examples_pass_a_full_check(name):
    """Everything 01-05 read is in examples/data, so they run as written."""
    _, issues = check.load_and_resolve(os.path.join(EXAMPLE_DIR, name))
    assert errors(issues) == [], [str(i) for i in errors(issues)]


def test_a_template_is_carried_through_the_cli_and_back(tmp_path, capsys):
    target = str(tmp_path / "input.json")
    assert main(["template", "sktb", "-o", target]) == 0
    assert main(["check", target]) == 0


# --- schema and defaults ---------------------------------------------------


MINIMAL = {
    "structure": {"positions": [[0.0, 0.0, 0.0]], "symbols": ["C"],
                  "cell": [[2.0, 0, 0], [0, 20, 0], [0, 0, 20]]},
    "model": {
        "type": "sktb",
        "basis": {"C": ["pz"]},
        "hamiltonian": {"onsite": {"C": {"pz": 0.0}},
                        "pairs": {"C-C": {"pp_pi": {"kind": "constant",
                                                    "value": -1.0, "r_cut": 2.5}}}},
    },
}


def resolve(overrides=None, **kwargs):
    document = copy.deepcopy(MINIMAL)
    for key, value in (overrides or {}).items():
        document[key] = value
    return check.resolve(document, check_paths=False, **kwargs)


def test_defaults_are_filled_in():
    resolved, issues = resolve()
    assert errors(issues) == []
    assert resolved["version"] == spec.INPUT_VERSION
    assert resolved["run"]["npar"] == 1
    assert resolved["run"]["kpoints"] == [[0.0, 0.0, 0.0]]
    assert resolved["run"]["bounds"]["mode"] == "auto"
    assert resolved["run"]["preconditioner"]["maxiter"] == 0
    assert resolved["output"]["format"] == "npz"
    assert resolved["tasks"] == []


def test_an_unknown_key_is_an_error_not_a_default():
    _, issues = resolve({"run": {"kpoint": [[0, 0, 0]]}})
    assert "run.kpoint" in paths(errors(issues))
    assert "kpoints" in errors(issues)[0].hint


def test_a_misspelled_enum_suggests_the_right_one():
    _, issues = resolve({"model": dict(MINIMAL["model"], spin="colinear")})
    assert "collinear" in errors(issues)[0].hint


def test_an_underscore_key_is_carried_through_uninterpreted():
    resolved, issues = resolve({"_comment": "why this run exists"})
    assert errors(issues) == []
    assert resolved["_comment"] == "why this run exists"


def test_a_number_where_a_list_belongs_is_reported_by_path():
    _, issues = resolve({"run": {"kpoints": [[0.0, 0.0]]}})
    assert paths(errors(issues)) == ["run.kpoints[0]"]


def test_required_keys_are_named_when_missing():
    document = copy.deepcopy(MINIMAL)
    del document["model"]["basis"]
    _, issues = check.resolve(document, check_paths=False)
    assert "basis" in errors(issues)[0].message


# --- structure -------------------------------------------------------------


def test_a_structure_is_either_a_file_or_inline_but_not_both():
    _, issues = resolve({"structure": dict(MINIMAL["structure"], file="a.vasp")})
    assert any("mutually exclusive" in issue.message for issue in errors(issues))


def test_inline_positions_need_a_cell():
    structure = {k: v for k, v in MINIMAL["structure"].items() if k != "cell"}
    _, issues = resolve({"structure": structure})
    assert any("cell" in issue.message for issue in errors(issues))


def test_symbol_and_position_counts_must_agree():
    _, issues = resolve({"structure": dict(MINIMAL["structure"], symbols=["C", "C"])})
    assert "structure.symbols" in paths(errors(issues))


def test_a_cell_key_is_rejected_alongside_a_structure_file():
    _, issues = resolve({"structure": {"file": "a.vasp", "cell": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}})
    assert "structure.cell" in paths(errors(issues))


# --- Slater-Koster parameters ---------------------------------------------


def test_a_pair_key_must_name_two_species():
    model = copy.deepcopy(MINIMAL["model"])
    model["hamiltonian"]["pairs"] = {"CC": model["hamiltonian"]["pairs"]["C-C"]}
    _, issues = resolve({"model": model})
    assert any("species pair" in issue.message for issue in errors(issues))


def test_a_channel_name_must_be_a_shell_pair_and_bond_type():
    model = copy.deepcopy(MINIMAL["model"])
    model["hamiltonian"]["pairs"]["C-C"] = {"pppi": {"kind": "constant", "value": -1.0,
                                                     "r_cut": 2.5}}
    _, issues = resolve({"model": model})
    assert any("Slater-Koster channel" in issue.message for issue in errors(issues))


def test_a_species_in_the_parameters_must_be_in_the_basis():
    model = copy.deepcopy(MINIMAL["model"])
    model["hamiltonian"]["pairs"]["C-H"] = model["hamiltonian"]["pairs"]["C-C"]
    _, issues = resolve({"model": model})
    assert any("'H' is not in 'basis'" in issue.message for issue in errors(issues))


def test_a_spline_needs_matching_r_and_values():
    model = copy.deepcopy(MINIMAL["model"])
    model["hamiltonian"]["pairs"]["C-C"]["pp_pi"] = {
        "kind": "spline", "r": [1.0, 2.0], "values": [-1.0], "r_cut": 2.5}
    _, issues = resolve({"model": model})
    assert any("entries" in issue.message for issue in errors(issues))


def test_a_spline_held_constant_out_to_its_cutoff_warns():
    """The clamp beyond the last tabulated point is silent in C++, so it warns here."""
    model = copy.deepcopy(MINIMAL["model"])
    model["hamiltonian"]["pairs"]["C-C"]["pp_pi"] = {
        "kind": "spline", "r": [1.0, 1.5], "values": [-2.7, -2.7], "r_cut": 5.0}
    _, issues = resolve({"model": model})
    assert errors(issues) == []
    assert any("held at" in issue.message for issue in warnings(issues))


# --- capabilities and tasks ------------------------------------------------


def test_capabilities_follow_the_model_family():
    assert check.capabilities({"type": "sktb"})["velocity"] is True
    assert check.capabilities({"type": "sktb", "overlap": {}})["velocity"] is False
    assert check.capabilities({"type": "dftb"}) == {"overlap": True, "velocity": False,
                                                    "position": False}
    assert check.capabilities({"type": "lcao"})["velocity"] is True
    assert check.capabilities(
        {"type": "lcao", "pseudopotentials": {"names": ["C.upf"]}})["velocity"] is True


def test_a_task_needing_velocity_is_refused_when_the_model_has_none():
    model = copy.deepcopy(MINIMAL["model"])
    model["overlap"] = {"onsite": {"C": {"pz": 1.0}}}
    _, issues = resolve({"model": model, "tasks": [{"type": "ac"}]})
    assert any("velocity operator" in issue.message for issue in errors(issues))


def test_msd_is_refused_on_a_non_orthogonal_model_without_velocity():
    # Both MSD kernels run on the commutator velocity alone, which a
    # non-orthogonal Slater-Koster model cannot supply (no dipole
    # integrals) -- whatever the method value says.
    model = copy.deepcopy(MINIMAL["model"])
    model["overlap"] = {"onsite": {"C": {"pz": 1.0}}}
    for method in (None, "stepwise", "spectral"):
        task = {"type": "msd"}
        if method:
            task["method"] = method
        _, issues = resolve({"model": model, "tasks": [task]})
        assert any("velocity operator" in issue.message for issue in errors(issues)), [
            str(issue) for issue in errors(issues)]


def test_msd_is_allowed_on_lcao():
    # LCAO carries the dipole integrals, so the non-orthogonal MSD is
    # available (doc/position_commutator.md section 8).
    lcao = {"type": "lcao", "hamiltonian": {"path": "h.h5"},
            "orbitals": {"names": ["C.orb"]}}
    _, issues = resolve({"model": lcao, "tasks": [{"type": "msd"}]})
    assert not any("velocity operator" in issue.message or "orthogonal" in issue.message
                   for issue in errors(issues))


def test_duplicate_result_names_are_refused():
    _, issues = resolve({"tasks": [{"type": "dos"}, {"type": "dos", "dE": 0.05}]})
    assert any("already used" in issue.message for issue in errors(issues))


def test_labels_separate_two_runs_of_the_same_task():
    _, issues = resolve({"tasks": [{"type": "dos", "label": "coarse", "dE": 0.4},
                                   {"type": "dos", "label": "fine", "dE": 0.04}]})
    assert errors(issues) == []


def test_deeptb_tiling_is_allowed_for_a_file_backed_hamiltonian():
    document = {
        "structure": {"file": "a.vasp", "supercell": [2, 2, 1]},
        "model": {"type": "tb_file",
                  "hamiltonian": {"path": "h.h5"},
                  "type_symbols": ["C"], "type_norb": [1], "cutoff_radius": [1.1]},
    }
    _, issues = check.resolve(document, check_paths=False)
    assert errors(issues) == []


@pytest.mark.parametrize("file_format", ["abacus", "nextham"])
def test_abacus_order_hamiltonians_tile_under_lcao(file_format):
    document = {
        "structure": {"file": "a.vasp", "supercell": [2, 2, 2]},
        "model": {"type": "lcao",
                  "hamiltonian": {"path": "hrs1_nao.csr", "format": file_format},
                  "orbitals": {"names": ["Al.orb"]}},
    }
    _, issues = check.resolve(document, check_paths=False)
    assert errors(issues) == []


@pytest.mark.parametrize("file_format", ["abacus", "nextham"])
def test_abacus_order_hamiltonians_are_refused_by_tb_file(file_format):
    document = {
        "structure": {"file": "a.vasp"},
        "model": {"type": "tb_file",
                  "hamiltonian": {"path": "h", "format": file_format},
                  "type_symbols": ["Al"], "type_norb": [21], "cutoff_radius": [3.7]},
    }
    _, issues = check.resolve(document, check_paths=False)
    assert paths(errors(issues)) == ["model.hamiltonian.format"]


def _spinor_lcao(file_format, tasks=()):
    return {
        "structure": {"file": "a.vasp"},
        "model": {"type": "lcao", "spin": "spinorbit",
                  "hamiltonian": {"path": "h", "format": file_format},
                  "orbitals": {"names": ["Ga.orb", "As.orb"]}},
        "tasks": list(tasks),
    }


@pytest.mark.parametrize("file_format", ["deeptb", "abacus", "nextham"])
def test_a_spin_orbit_hamiltonian_is_read_from_every_format(file_format):
    _, issues = check.resolve(_spinor_lcao(file_format), check_paths=False)
    assert errors(issues) == []


def test_slater_koster_tables_cannot_be_spinor():
    model = copy.deepcopy(templates.get("sktb"))
    model["model"]["spin"] = "spinorbit"
    _, issues = check.resolve(model, check_paths=False)
    assert paths(errors(issues)) == ["model.spin"]


def _tb_file(**extra):
    model = {"type": "tb_file", "hamiltonian": {"path": "h.h5"}, "type_symbols": ["C"],
             "type_norb": [4], "cutoff_radius": [1.6]}
    model.update(extra)
    return model


@pytest.mark.parametrize("extra, velocity", [
    ({}, True),
    ({"overlap": {"path": "s.h5"}}, False),
    ({"overlap": {"path": "s.h5"}, "position": "mulliken"}, True),
])
def test_a_tb_file_velocity_follows_its_overlap_and_position(extra, velocity):
    document = {"structure": {"file": "a.vasp"}, "model": _tb_file(**extra),
                "tasks": [{"type": "dc", "mu": 0.0, "temp": 300.0, "n_moments": 10}]}
    _, issues = check.resolve(document, check_paths=False)
    assert (paths(errors(issues)) == []) == velocity


def test_the_mulliken_position_needs_an_overlap():
    document = {"structure": {"file": "a.vasp"}, "model": _tb_file(position="mulliken"), "tasks": []}
    _, issues = check.resolve(document, check_paths=False)
    assert paths(errors(issues)) == ["model.position"]


@pytest.mark.parametrize("kind, warned", [("ac", True), ("dc", False)])
def test_the_mulliken_position_warns_where_interband_weight_matters(kind, warned):
    task = {"type": kind, "mu": 0.0, "temp": 300.0}
    task.update({"ac": {"nt": 10, "n_kpm": 10}, "dc": {"n_moments": 10}}[kind])
    document = {"structure": {"file": "a.vasp"}, "tasks": [task],
                "model": _tb_file(overlap={"path": "s.h5"}, position="mulliken")}
    _, issues = check.resolve(document, check_paths=False)
    assert errors(issues) == []
    assert any("Mulliken" in str(issue) for issue in warnings(issues)) == warned


def test_the_overlap_file_is_an_optional_deeptb_file():
    document = _spinor_lcao("deeptb")
    document["model"]["overlap"] = {"path": "overlaps.h5"}
    resolved, issues = check.resolve(document, check_paths=False)
    assert errors(issues) == []
    assert resolved["model"]["overlap"]["format"] == "deeptb"
    document["model"]["overlap"]["format"] = "abacus"
    _, issues = check.resolve(document, check_paths=False)
    assert paths(errors(issues)) == ["model.overlap.format"]


@pytest.mark.parametrize("kind", ["ldos", "density"])
def test_real_space_maps_refuse_a_spinor_basis(kind):
    task = {"type": kind}
    task.update({"ldos": {"energies": [0.0], "eta": 0.1},
                 "density": {"mu": 0.0, "temp": 300.0}}[kind])
    _, issues = check.resolve(_spinor_lcao("abacus", [task]), check_paths=False)
    assert "tasks[0]" in paths(errors(issues))


def test_the_sandwich_form_warns_without_refinement():
    sandwich = {"run": {"preconditioner": {"operator_form": "sandwich"}}}
    _, issues = resolve(sandwich)
    assert "run.preconditioner.maxiter" in paths(warnings(issues))
    refined = {"run": {"preconditioner": {"operator_form": "sandwich", "maxiter": 20}}}
    _, issues = resolve(refined)
    assert "run.preconditioner.maxiter" not in paths(warnings(issues))
    _, issues = resolve()  # the default: solve, seed only
    assert "run.preconditioner.maxiter" not in paths(warnings(issues))


def test_bounds_mode_fixed_needs_an_energy_window():
    _, issues = resolve({"run": {"bounds": {"mode": "fixed"}}})
    assert any("emin, emax" in issue.message for issue in errors(issues))


def test_bounds_energy_without_fixed_mode_warns_rather_than_being_ignored():
    _, issues = resolve({"run": {"bounds": {"energy": [-1.0, 1.0]}}})
    assert errors(issues) == []
    assert "run.bounds.energy" in paths(warnings(issues))


# --- paths -----------------------------------------------------------------


def test_paths_resolve_against_the_input_file(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "chain.h5").write_text("")
    (tmp_path / "cell.vasp").write_text("")
    document = {
        "structure": {"file": "cell.vasp"},
        "model": {"type": "tb_file", "hamiltonian": {"path": "data/chain.h5"},
                  "type_symbols": ["C"], "type_norb": [1], "cutoff_radius": [1.1]},
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    resolved, issues = check.load_and_resolve(str(path))
    assert errors(issues) == []
    assert resolved["model"]["hamiltonian"]["path"] == str(data / "chain.h5")


def test_a_missing_file_is_an_error_naming_the_key(tmp_path):
    path = tmp_path / "input.json"
    document = copy.deepcopy(MINIMAL)
    document["structure"] = {"file": "absent.vasp"}
    path.write_text(json.dumps(document))
    _, issues = check.load_and_resolve(str(path))
    assert "structure.file" in paths(errors(issues))


# --- generated k-points and energies ---------------------------------------


def test_a_mesh_expands_to_explicit_kpoints():
    from rsatb.inputs.build import build_kpoints
    points = build_kpoints({"mesh": [2, 2, 1], "shift": [0.0, 0.0, 0.0]})
    assert len(points) == 4
    assert [0.0, 0.0, 0.0] in points
    assert [0.5, 0.5, 0.0] in points


def test_a_line_does_not_repeat_its_shared_vertices():
    from rsatb.inputs.build import build_kpoints
    points = build_kpoints({"line": [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]],
                            "points_per_segment": 3})
    assert len(points) == 5
    assert points[0] == [0.0, 0.0, 0.0]
    assert points[-1] == [0.5, 0.5, 0.0]


def test_an_energy_grid_expands_to_its_endpoints():
    from rsatb.inputs.build import build_energies
    energies = build_energies({"min": -1.0, "max": 1.0, "n": 5})
    assert energies[0] == -1.0 and energies[-1] == 1.0 and len(energies) == 5


# --- documentation ---------------------------------------------------------


def test_every_topic_renders():
    for name, node in spec.topics().items():
        text = report.render(name, node)
        assert name in text and len(text) > 100


def test_the_overview_lists_every_topic():
    text = report.overview()
    for name in spec.topics():
        assert name in text


def test_the_exported_schema_is_valid_json_schema():
    schema = report.json_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    json.dumps(schema)  # must be serializable
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    for name in templates.names():
        assert list(validator.iter_errors(templates.get(name))) == [], name


def test_short_numeric_rows_stay_on_one_line():
    text = report.pretty_json({"cell": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})
    assert "[1.0, 0.0, 0.0]" in text


# --- CLI -------------------------------------------------------------------


def test_check_exits_non_zero_on_an_invalid_input(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"structure": {"file": "a.vasp"}}))
    assert main(["check", str(path)]) == 1


def test_check_json_reports_machine_readably(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"model": {"type": "nope"}}))
    assert main(["check", "--json", str(path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert {"severity", "path", "message", "hint"} <= set(payload["issues"][0])
    assert "model.type" in [issue["path"] for issue in payload["issues"]]


def test_show_prints_the_resolved_input(tmp_path, capsys):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(MINIMAL))
    assert main(["show", str(path)]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["run"]["nsamples"] == 1


def test_doc_names_an_unknown_topic(capsys):
    assert main(["doc", "model.sktbb"]) == 1
    assert "model.sktb" in capsys.readouterr().err


def test_info_runs_without_the_solver(capsys):
    assert main(["info"]) == 0
    assert "input format version" in capsys.readouterr().out


def test_star_import_resolves_every_lazy_name():
    """`from rsatb import *` walks __all__ through the lazy hook; it must not recurse."""
    pytest.importorskip("_rsatb")
    namespace = {}
    exec("from rsatb import *", namespace)  # noqa: S102 - that is the thing under test
    import rsatb
    for name in rsatb.__all__:
        assert name in namespace, name


# --- end to end ------------------------------------------------------------


@pytest.mark.order(-1)
def test_a_graphene_dos_runs_from_json(tmp_path, capsys):
    """The analytic check: three neighbours at 1.42 A give 3|t| = 8.1 eV."""
    pytest.importorskip("_rsatb")
    document = copy.deepcopy(templates.get("sktb"))
    document["run"]["nsamples"] = 8
    document["tasks"] = [{"type": "energy_bounds"}, {"type": "dos", "dE": 0.27}]
    document["output"] = {"dir": str(tmp_path / "out")}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))

    assert main(["run", str(path)]) == 0

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    bounds = summary["setup"]["energy_bounds"]
    assert bounds[0] == pytest.approx(-8.6, abs=1e-6)   # -(3|t| + 0.5)
    assert bounds[1] == pytest.approx(8.6, abs=1e-6)

    numpy = pytest.importorskip("numpy")
    arrays = numpy.load(str(tmp_path / "out" / "dos.npz"))
    assert arrays["dos"].shape[0] == 1                  # one k-point
    assert arrays["energy"].shape[0] == arrays["dos"].shape[1]


@pytest.mark.order(-1)
@pytest.mark.parametrize("method", ["kpm", "corr"])
def test_the_dos_counts_states_and_electrons(tmp_path, capsys, method):
    """The DOS integrates to the cell's states, and to its electrons up to mu.

    Graphene at half filling: 8 atoms x 1 pz x 2 spins = 16 states, 8 electrons.
    One electron per atom is what the Fermi level then holds, and with both
    spins counted that is also what the density and transport tasks mean.
    """
    pytest.importorskip("_rsatb")
    numpy = pytest.importorskip("numpy")
    document = copy.deepcopy(templates.get("sktb"))
    document["structure"]["supercell"] = [2, 2, 1]
    document["run"]["nsamples"] = 16
    document["run"]["kpoints"] = {"mesh": [8, 8, 1]}
    document["tasks"] = [{"type": "dos", "dE": 0.1, "method": method},
                         {"type": "pdos", "dE": 0.1, "projection": "atom"},
                         {"type": "fermi_level", "n_electrons": 8, "temp": 300.0}]
    document["output"] = {"dir": str(tmp_path / "out")}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))

    assert main(["run", str(path)]) == 0

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    scalars = {r["type"]: r["scalars"] for r in summary["results"]}
    assert scalars["dos"]["n_states"] == 16
    assert scalars["fermi_level"]["n_electrons"] == pytest.approx(8, rel=1e-6)

    arrays = numpy.load(str(tmp_path / "out" / "dos.npz"))
    energy, dos = arrays["energy"], arrays["dos"].mean(axis=0)
    assert numpy.trapezoid(dos, energy) == pytest.approx(16, rel=1e-4)
    # Per k-point too: a line narrower than the grid must not count more than once.
    rows = numpy.trapezoid(arrays["dos"], energy, axis=1)
    assert numpy.abs(rows - 16).max() < 1e-2
    mu = scalars["fermi_level"]["mu"]
    filled = energy <= mu
    assert numpy.trapezoid(dos[filled], energy[filled]) == pytest.approx(8, rel=1e-2)

    # The projections carry the same unit: each atom holds 2 of the 16 states.
    pdos = numpy.load(str(tmp_path / "out" / "pdos.npz"))
    assert numpy.trapezoid(pdos["total"].mean(axis=0), pdos["energy"]) == pytest.approx(16, rel=1e-4)
    per_atom = numpy.trapezoid(pdos["pdos"].mean(axis=0), pdos["energy"], axis=-1)
    assert per_atom.shape == (8,)
    assert per_atom.sum() == pytest.approx(16, rel=1e-4)


@pytest.mark.order(-1)
def test_a_sheet_conductance_is_the_bulk_value_times_the_thickness(tmp_path, capsys):
    """S/m, S and S m follow the axis: sheet = bulk x |c|, wire = bulk x |a x b| ... in metres.

    test_transport_scale pins the bulk value against an analytic S/m, so this
    pins the other two. Until 2026-11-30 every axis took the S/m factor, which
    put sheets 1e10 and wires 1e20 too high.
    """
    pytest.importorskip("_rsatb")
    numpy = pytest.importorskip("numpy")
    document = copy.deepcopy(templates.get("sktb"))
    document["structure"]["supercell"] = [4, 4, 1]
    document["run"]["nsamples"] = 2
    document["run"]["kpoints"] = {"mesh": [4, 4, 1]}
    dc = {"type": "dc", "n_moments": 128, "mu": 0.5, "temp": 300.0}
    document["tasks"] = [dict(dc, label=axis, axis=axis) for axis in ("abc", "ab", "a")]
    document["output"] = {"dir": str(tmp_path / "out")}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))
    assert main(["run", str(path)]) == 0

    sigma = {axis: numpy.load(str(tmp_path / "out" / (axis + ".npz")))["sigma"][0, 0] for axis in ("abc", "ab", "a")}
    cell = numpy.array(document["structure"]["cell"]) * numpy.array([[4], [4], [1]])
    volume = abs(numpy.linalg.det(cell))
    thickness = volume / numpy.linalg.norm(numpy.cross(cell[0], cell[1]))
    cross_section = volume / numpy.linalg.norm(cell[0])
    assert sigma["abc"] > 0
    assert sigma["ab"] == pytest.approx(sigma["abc"] * thickness * 1e-10, rel=1e-9)
    assert sigma["a"] == pytest.approx(sigma["abc"] * cross_section * 1e-20, rel=1e-9)


def test_a_negative_conductivity_is_measured_against_its_peak():
    numpy = pytest.importorskip("numpy")
    from rsatb.inputs.tasks import negative_ac_depth
    sigma = numpy.zeros((2, 5, 6), dtype=complex)
    sigma[:, :, 3] = [0.0, 1.0, 10.0, 4.0, 2.0]
    sigma[:, :, 1] = -50.0                       # xy may have either sign
    assert negative_ac_depth(sigma) == 0.0
    sigma[:, :, 5] = 1j * -7.0                   # so may the reactive part
    assert negative_ac_depth(sigma) == 0.0
    sigma[0, 1, 3], sigma[1, 1, 3] = -5.0, 1.0   # the k-average, -2 of 10, counts
    assert negative_ac_depth(sigma) == pytest.approx(0.2)


@pytest.mark.order(-1)
def test_the_sample_seed_moves_the_noise_and_only_the_noise(tmp_path, capsys):
    """Same seed, same numbers; another seed, another draw. ac warns when the noise shows."""
    pytest.importorskip("_rsatb")
    numpy = pytest.importorskip("numpy")
    document = copy.deepcopy(templates.get("sktb"))
    document["structure"]["supercell"] = [4, 4, 1]
    document["run"]["nsamples"] = 1
    document["tasks"] = [{"type": "ac", "nt": 40, "n_kpm": 100, "temp": 300.0, "mu": 0.0, "axis": "ab"}]
    path = tmp_path / "input.json"
    sigma, depth = {}, {}
    for name, seed in (("a", 1), ("again", 1), ("b", 2)):
        document["run"]["sample_seed"] = seed
        document["output"] = {"dir": str(tmp_path / name)}
        path.write_text(json.dumps(document))
        assert main(["run", str(path)]) == 0
        printed = capsys.readouterr()
        sigma[name] = numpy.load(str(tmp_path / name / "ac.npz"))["sigma"]
        summary = json.loads((tmp_path / name / "summary.json").read_text())
        depth[name] = summary["results"][0]["scalars"]["negative_depth"]
        assert ("This is sampling noise" in printed.out + printed.err) == (depth[name] > 0.02)
    scale = numpy.abs(sigma["a"]).max()
    assert numpy.abs(sigma["a"] - sigma["again"]).max() < 1e-9 * scale
    assert numpy.abs(sigma["a"] - sigma["b"]).max() > 1e-3 * scale
    # 32 orbitals and one vector: at least one of the draws is visibly noisy.
    assert max(depth.values()) > 0.02


def test_the_axis_choices_volume_is_rejected_only_at_check_time():
    """Cartesian letters and the non-cyclic 'ac' are not volume axes.

    The transport axis names the cell axes spanning the normalization
    volume, so its vocabulary is lattice letters in cyclic pair order --
    the same set volume() accepts, which is what keeps a validated input
    from crashing in C++ ("Invalid axis", 2026-08-26).
    """
    for bad in ("x", "ac"):
        _, issues = resolve({"tasks": [{"type": "dc_spectrum", "axis": bad}]})
        assert paths(errors(issues)) == ["tasks[0].axis"], bad
        assert errors(issues)[0].hint, bad


@pytest.mark.order(-1)
def test_every_transport_axis_choice_runs_and_scales_by_its_volume(tmp_path):
    """One dc_spectrum per AXIS choice; sigma * measure(axis), in metres, is invariant.

    The axis picks the normalization measure -- a volume, an area or a length,
    in Angstrom^d -- and with it the SI unit, S/m, S or S m. So in SI, runs that
    share every other knob differ by the measure ratio in metres. The cell is
    made fully triclinic first: on the stock cell b, c and a, c are
    orthogonal pairs, and |v x w| = |v||w| bugs would cancel.
    """
    pytest.importorskip("_rsatb")
    numpy = pytest.importorskip("numpy")

    document = copy.deepcopy(templates.get("sktb"))
    document["structure"]["cell"][2] = [0.4, 0.7, 20.0]
    document["run"]["nsamples"] = 2
    document["tasks"] = [
        {"type": "dc_spectrum", "label": "sigma_" + axis, "axis": axis,
         "n_moments": 32}
        for axis in spec.AXIS.choices
    ]
    document["output"] = {"dir": str(tmp_path / "out")}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(document))

    assert main(["run", str(path)]) == 0

    cell = numpy.array(document["structure"]["cell"], dtype=float)
    a, b, c = cell
    volume = {
        "abc": abs(numpy.linalg.det(cell)),
        "ab": numpy.linalg.norm(numpy.cross(a, b)),
        "bc": numpy.linalg.norm(numpy.cross(b, c)),
        "ca": numpy.linalg.norm(numpy.cross(c, a)),
        "a": numpy.linalg.norm(a),
        "b": numpy.linalg.norm(b),
        "c": numpy.linalg.norm(c),
    }
    assert set(volume) == set(spec.AXIS.choices)

    reference = None
    for axis in spec.AXIS.choices:
        sigma = numpy.load(str(tmp_path / "out" / ("sigma_" + axis + ".npz")))["sigma"]
        assert numpy.isfinite(sigma).all(), axis
        rescaled = sigma * volume[axis] * 1e-10 ** len(axis)   # Angstrom^d -> m^d
        if reference is None:
            reference = rescaled
            assert numpy.abs(reference).max() > 0.0
        else:
            numpy.testing.assert_allclose(
                rescaled, reference, rtol=1e-9,
                atol=1e-12 * numpy.abs(reference).max(), err_msg=axis)


@pytest.mark.parametrize("family,example", [
    ("sktb", "01_sktb_graphene.json"),
    ("dftb", "03_dftb_skf.json"),
    ("tb_file", "04_tb_file_chain.json"),
    pytest.param("lcao", "02_lcao_diamond.json", marks=pytest.mark.mpi),
])
def test_capabilities_match_the_compiled_models(family, example):
    """The Python capability table must agree with each model's own declaration.

    `check.capabilities` restates, in pure Python, the operator-source table
    every C++ model declares -- it has to, because `rsatb check` runs where the
    extension does not. This is what keeps the restatement honest: build the
    model and compare.

    LCAO is marked `mpi` because `LcaoModel::Create` calls MPI_Comm_rank, which
    aborts if MPI was never initialized; importing mpi4py does that.
    """
    pytest.importorskip("_rsatb")
    if family == "lcao":
        pytest.importorskip("mpi4py").MPI  # initializes MPI
    from rsatb.inputs.build import build_model

    resolved, issues = check.load_and_resolve(os.path.join(EXAMPLE_DIR, example))
    assert errors(issues) == [], example
    assert resolved["model"]["type"] == family

    compiled = build_model(resolved["model"]).capabilities
    assert check.capabilities(resolved["model"]) == {
        "overlap": compiled.overlap,
        "velocity": compiled.velocity,
        "position": compiled.position,
    }, family


def test_an_sktb_overlap_turns_off_velocity_in_both_places():
    """The orthogonality hinge, checked against the compiled model too.

    An SKTB model with an overlap is non-orthogonal, so the generic commutator
    velocity and diagonal position are no longer correct and the model stops
    offering them. Both the table and `operator_sources()` have to say so.
    """
    pytest.importorskip("_rsatb")
    from rsatb.inputs.build import build_model

    model = copy.deepcopy(MINIMAL["model"])
    model["overlap"] = {
        "onsite": {"C": {"pz": 1.0}},
        "pairs": {"C-C": {"pp_pi": {"kind": "constant", "value": 0.1, "r_cut": 2.5}}},
    }
    resolved, issues = check.resolve(dict(MINIMAL, model=model), check_paths=False)
    assert errors(issues) == []

    compiled = build_model(resolved["model"]).capabilities
    assert compiled.overlap and not compiled.velocity and not compiled.position
    assert check.capabilities(resolved["model"]) == {
        "overlap": True, "velocity": False, "position": False}
