---
description: What every task writes to disk — array names, shapes, units — and the summary.json run record.
---

<p class="rs-kicker">Reference</p>

# Output files

<div class="rs-lead" markdown>
A run writes into `output.dir`: one archive per task, named after the task's
`label` (default: the task type), plus `summary.json`, the record of the run.
`output.prefix` is added to the start of each name. MPI process 0 writes
all files except those of [`quasi_eigenstate`](#quasi_eigenstate),
[`ldos`](#ldos) and [`density`](#density), which each process writes for its
own orbitals or grid points.
</div>

```text
results/
├── summary.json          # resolved input, setup, every scalar, every array shape
├── dos.npz               # one archive per task, named for its label
├── dc_spectrum.npz
└── ldos.rank00000.npz    # real-space tasks: one file per MPI process
```

`output.format` chooses `npz` (default, compressed NumPy archives), `json`
(arrays as nested lists) or `none` (summary only).

## Conventions

| | |
|---|---|
| Leading axis | Every k-resolved array starts with a k-point axis, in the order of `run.kpoints`; the axis is present even for a single k-point. |
| Energies | eV, absolute (not shifted to the Fermi level). |
| Tensors | Six components of the symmetric conductivity tensor on the last axis, in the order **(xx, xy, xz, yy, yz, zz)**. |
| Spin | The DOS, electron counts and transport quantities include both spins: a spin-degenerate basis is counted twice, a spinor basis already holds both. The `ldos` is per spin. |
| Conductivity | Normalized by the task's `axis`: S/m for the cell volume (`"abc"`), S (a sheet conductance) for a lattice plane (`"ab"`, `"bc"`, `"ca"`), S·m for a single lattice vector. |

## `summary.json` { #summary }

```json
{
  "input":   { "...": "the resolved input, every default filled in" },
  "setup":   {"model": "SKTB", "type_symbols": ["C"], "type_norb": [1],
              "cutoff_radius": [0.85],
              "capabilities": {"overlap": false, "velocity": true, "position": true},
              "n_kpoint": 1, "n_rank": 1, "energy_bounds": [-9.0, 9.0]},
  "results": [
    {"label": "msd", "type": "msd", "seconds": 2.736, "scalars": {},
     "distributed": false,
     "arrays": {"msd": {"shape": [1, 41, 256], "dtype": "float64"}, "...": {}},
     "file": "graphene_msd.npz"}
  ]
}
```

The summary records what is needed to reproduce a run: `input` is the resolved input,
`setup.energy_bounds` is the spectral window every expansion was scaled to,
and each result lists its scalars, the shape of every array and the file that
holds them. Arrays are written as soon as their task finishes, so a job that
runs out of wall time keeps the tasks it completed.

## Spectrum and populations

### `energy_bounds` { #energy_bounds }

Scalars only: `emin`, `emax` (eV), the window the Chebyshev expansions use.

### `dos` { #dos }

| Array | Shape | Units |
|---|---|---|
| `energy` | `(n_E,)` | eV |
| `dos` | `(n_k, n_E)` | states/eV of the simulated cell, both spins counted |

Scalars: `n_states`.

!!! note "Normalization"
    Over the whole spectrum the `dos` array integrates to `n_states`, the
    number of states of the simulated cell: twice the number of basis
    functions for a spin-degenerate basis, the number of basis functions for a
    spinor one. Averaged over k-points and integrated up to the Fermi level, it
    gives the electron count of [`fermi_level`](#fermi_level).

    ```python
    n_electrons = np.trapezoid(dos.mean(axis=0)[energy <= mu], energy[energy <= mu])
    rho_per_state = dos / n_states               # ∫ rho dE = 1
    ```

    Each value is the average of the DOS over a bin of the energy grid, centred
    on that energy, so the integrals are exact however narrow a peak is compared
    with the grid. The integral up to `mu` is the count to within one bin of
    the DOS at `mu`.

### `pdos` { #pdos }

| Array | Shape | Units |
|---|---|---|
| `energy` | `(n_E,)` | eV |
| `pdos` | `(n_k, n_group, n_E)` | as `dos` |
| `total` | `(n_k, n_E)` | as `dos`; equals `pdos.sum(axis=1)` to rounding |
| `group_type`, `group_slot` | `(n_group,)` | `orbital_slot` projection only |

Scalars: `n_states`, `n_group`, and `population`: `"lowdin"` with the sandwich operator
form, `"mulliken"` with the solve form. Mulliken populations can be
negative.

### `occupation` { #occupation }

Scalars: `n_electrons` (of the simulated cell, both spins counted),
`band_energy` (eV, of the same electrons), `mu` (eV),
`n_moments`, `indicator`, `indicator_fired`. `indicator_fired = false` means
the degree cap `n_max` was reached before the error indicator fell below its
threshold.

### `fermi_level` { #fermi_level }

The same scalars as `occupation`, evaluated at the chemical potential `mu`
whose electron count matches the requested `n_electrons`.

## States

### `quasi_eigenstate` { #quasi_eigenstate }

Each MPI process writes one file, `<prefix><label>.rank00000.npz`, …, with
its own orbitals and k-points. With one process, one file holds everything,
with the atoms in input order.

| Array | Shape | Meaning |
|---|---|---|
| `coefficients` | `(n_k_own, n_E, n_samples, n_own)` | complex orbital coefficients $c$, normalized so that $c^\dagger S c = 1$ |
| `orbital_index` | `(n_own,)` | index of each orbital in the whole basis, atoms in input order |
| `atom_index`, `atom_orbital` | `(n_own,)` | the atom of each orbital, and its place within the atom |
| `k_index`, `kpoint` | `(n_k_own,)`, `(n_k_own, 3)` | position in `run.kpoints`, and fractional coordinates |
| `energy` | `(n_E,)` | requested energies, eV |
| `energy_mean`, `energy_spread` | `(n_k, n_E, n_samples)` | mean and standard deviation of the energy in each state, eV |
| `dos` | `(n_k, n_E, n_samples)` | norm of the state before normalization: an estimate of the DOS, in the units of `dos` |

Scalars: `n_orbital`, `filter_degree`.

The state in real space is

$$
\psi(\mathbf r) = \sum_{\mathbf R, j} c_j\,
e^{-2\pi i\,\mathbf k\cdot(\mathbf R + \mathbf f_j)}\,
\phi_j(\mathbf r - \mathbf R - \mathbf r_j),
$$

with $\mathbf R$ the lattice vectors and $\mathbf f_j$ the fractional position
of the atom. Note the minus sign in the phase, which many codes take as plus.
The orbitals of an atom follow the order of the basis; with an `lcao` model a
shell runs over the real harmonics $m = -l \dots l$. In a spinor basis the two spins of an orbital are adjacent, at $2o$ and $2o+1$. To join the
files, see [Read and plot results](../guides/results.md#states).

A single state depends on the random seed. Average $|c|^2$ over several
samples before reading it as a property of the material, or make `eta` smaller
than the level spacing to approach one eigenstate. In a gap there are no
states near the energy: `energy_mean` is then far from `energy`, and the run
prints a warning.

## Real-space electronic structure

### `ldos` { #ldos }

Each MPI process writes one file, `<prefix><label>.rank00000.npz`, …, with
its own grid points and the information needed to place them in the grid.

| Array | Shape | Meaning |
|---|---|---|
| `shape` | `(3,)` | grid dimensions `(n0, n1, n2)` |
| `energy` | `(n_E,)` | eV |
| `point_index` | `(n_owned,)` | flat global index of each owned point |
| `ldos` | `(n_E, n_owned)` | LDOS at those points, states/eV/Å³ per spin: for a spin-degenerate basis, $2\int \mathrm{ldos}\,d^3r$ over the cell is the `dos` |
| `capture` | `(n_E,)` | captured fraction of the energy window |
| `sketch_rank` | `(n_E,)` | effective sketch rank |
| `predicted_rel_error` | `(n_E,)` | $\sqrt{2(1-\text{capture})/\text{rank}}$ |

Scalars: `n_point` (global point count), `filter_degree`, `n_states`,
`sampler_residual`, `capture_min`, `sketch_rank_min`,
`predicted_rel_error_max`. To reassemble the grid, see
[Read and plot results](../guides/results.md#real-space-grids).

### `density` { #density }

One file per MPI process, as for `ldos`, with `density` of shape
`(n_owned,)` in place of `ldos` and no energy axis.

Scalars: `n_point`, `filter_degree`, `n_states`, `sampler_residual` and
`electrons_on_grid`, the density integrated over the grid. It approaches the
electron count as the grid is refined, so it checks the grid. With the
fragment correction (`fragment_buffer > 0`), also `n_fragments`,
`correction_rms`, `control_beta`; with `energy_windows > 1`, `n_windows`.

## Electrical and optical response

### `dc` { #dc }

| Array | Shape | Units |
|---|---|---|
| `sigma` | `(n_k, 6)` | S/m, S or S·m by `axis` |

### `dc_spectrum` { #dc_spectrum }

| Array | Shape | Units |
|---|---|---|
| `energy` | `(n_moments,)` | eV, on the Chebyshev nodes |
| `sigma` | `(n_k, n_moments, 6)` | as `dc`, at zero temperature |

### `ac` { #ac }

| Array | Shape | Units |
|---|---|---|
| `omega_cm1` | `(nt+1,)` | frequency, cm⁻¹ (divide by 8065.56 for eV) |
| `sigma` | `(n_k, nt+1, 6)` | complex, units as `dc`; the imaginary part is the Kramers–Kronig transform of the real part |
| `epsilon` | `(n_k, nt+1, 6)` | complex dielectric function, $1 + i\sigma/(\varepsilon_0\omega)$; this and the three below for `axis` `"abc"` only, as a sheet or a wire has no dielectric function |
| `refractive_index` | `(n_k, nt+1, 6)` | $n = \operatorname{Re}\sqrt{\varepsilon}$ |
| `extinction_coefficient` | `(n_k, nt+1, 6)` | $\kappa = \operatorname{Im}\sqrt{\varepsilon}$ |
| `absorption_coefficient` | `(n_k, nt+1, 6)` | $\alpha = 2\omega\kappa/c$, cm⁻¹ |

Scalar: `negative_depth`, the largest negative value of the diagonal
$\operatorname{Re}\sigma$ (averaged over k-points) as a fraction of its peak.
Above about 0.01 it is sampling noise; increase `run.nsamples`.

## Dynamics and quantum geometry

### `msd` { #msd }

| Array | Shape | Units |
|---|---|---|
| `time_fs` | `(n_steps+1,)` | fs |
| `energy` | `(n_kpm,)` | eV |
| `msd` | `(1, n_steps+1, n_kpm)` | $\Delta X^2(E,t)$, Å² |
| `diffusion` | `(1, n_steps+1, n_kpm)` | $D(E,t)=\tfrac12\,\partial_t\Delta X^2$, Å²/fs |

The k axis has length one, because the MSD is computed at Gamma.
1 Å²/fs = 0.1 cm²/s.

### `quantum_metric` { #quantum_metric }

| Array | Shape | Units |
|---|---|---|
| `gxx` | `(n_k,)` | longitudinal quantum metric |
| `sigma_xx` | `(n_k, nt+1)` | the AC conductivity it is integrated from |
| `omega_ev` | `(nt+1,)` | eV |
