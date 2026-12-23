#ifndef RSATB_CALC_QUASI_EIGENSTATE_HPP
#define RSATB_CALC_QUASI_EIGENSTATE_HPP

// Quasi-eigenstates: random states filtered to an energy, as coefficients.
//
//     chi_E = F_E(A) c0,   F_E = delta_eta^{1/2}(E - .),   E[c0 c0^H] = S^-1
//
// is a random superposition of the eigenstates near E. Writing chi_E = sum_n
// b_n c_n over the S-orthonormal eigenvectors, the amplitudes are independent
// with E|b_n|^2 = delta_eta(E - e_n), a Gaussian of standard deviation eta. It
// is the state the LDOS map squares (rs_ldos.hpp; doc/design_stochastic_ldos.md
// section 4.2), here kept with its phases.
//
// The operator forms differ in where the metric sits:
//
//   Orthogonal  chi = F(H) xi
//   Sandwich    chi = Z F(Z^H H Z) xi
//   Solve       chi = F(S^-1 H) c0,  c0 = MetricSampler(xi)
//
// with xi unit-modulus random phases. Filtering plain xi in the solve form
// would also give a state near E, but one that favours eigenvectors with small
// overlap eigenvalues instead of drawing all of them alike.
//
// One Chebyshev sweep serves every energy.

#include "../utils/interrupt.hpp"
#include "cheby.hpp"
#include "metric_sampler.hpp"
#include "preconditioner.hpp"
#include "rs_ldos.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace rsatb {
namespace calc {

struct QuasiEigenstateOptions {
    std::vector<double> energies;  ///< eV, absolute
    double eta = 0.1;              ///< standard deviation of the energy window, eV
    int n_samples = 1;             ///< independent states per energy
    unsigned long seed = 12345;
    double coeff_eps = 1e-8;       ///< Chebyshev truncation of the filter
};

/// The states of the k-points this rank works on, on the orbitals it owns.
struct QuasiEigenstateResult {
    int n_energy = 0;
    int n_sample = 0;
    int filter_degree = 0;
    int64_t n_orbital = 0;  ///< of the whole system

    /// Per owned orbital, sorted by orbital_index: its position in the basis
    /// with the atoms in input order, its atom, and its place in that atom.
    std::vector<int64_t> orbital_index;
    std::vector<int> atom_index;
    std::vector<int> atom_orbital;

    std::vector<int> k_index;     ///< position in run.kpoints
    std::vector<double> kpoint;   ///< (k_index.size(), 3), fractional

    /// (k_index.size(), n_energy, n_sample, orbital_index.size()), with
    /// c^H S c = 1 per state.
    std::vector<std::complex<double>> coefficients;

    /// (all k-points, n_energy, n_sample) on every rank: <E> and the standard
    /// deviation of the energy in each state, and c^H S c before normalization,
    /// an estimate of the DOS at E (states/eV, both spins).
    std::vector<double> energy_mean, energy_spread, dos;
};

/// Fills the orbital labels of `result` and returns, for each entry, the local
/// matrix row it comes from.
inline std::vector<int> LabelOwnedOrbitals(const vbcsr::atomic::AtomicData& atomic_data,
                                           MPI_Comm comm, QuasiEigenstateResult& result) {
    const int n_atom = atomic_data.n_atom;
    auto norb_of = [&](int a) { return atomic_data.type_norb[atomic_data.atom_type[a]]; };

    // First orbital of every atom in input order. The matrix rows follow the
    // partition instead, which changes with the number of ranks.
    int last_atom = -1;
    for (int a = 0; a < n_atom; ++a) last_atom = std::max(last_atom, atomic_data.atom_index[a]);
    if (comm != MPI_COMM_NULL) MPI_Allreduce(MPI_IN_PLACE, &last_atom, 1, MPI_INT, MPI_MAX, comm);
    std::vector<int> norb(static_cast<size_t>(last_atom) + 1, 0);
    for (int a = 0; a < n_atom; ++a) norb[atomic_data.atom_index[a]] = norb_of(a);
    if (comm != MPI_COMM_NULL) {
        MPI_Allreduce(MPI_IN_PLACE, norb.data(), static_cast<int>(norb.size()), MPI_INT, MPI_SUM,
                      comm);
    }
    std::vector<int64_t> first(norb.size() + 1, 0);
    for (size_t i = 0; i < norb.size(); ++i) first[i + 1] = first[i] + norb[i];
    result.n_orbital = first.back();

    std::vector<int> row0(static_cast<size_t>(n_atom) + 1, 0), order(n_atom);
    for (int a = 0; a < n_atom; ++a) {
        row0[a + 1] = row0[a] + norb_of(a);
        order[a] = a;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return atomic_data.atom_index[a] < atomic_data.atom_index[b];
    });

    std::vector<int> source;
    source.reserve(row0.back());
    for (int a : order) {
        const int atom = atomic_data.atom_index[a];
        for (int o = 0; o < norb_of(a); ++o) {
            source.push_back(row0[a] + o);
            result.orbital_index.push_back(first[atom] + o);
            result.atom_index.push_back(atom);
            result.atom_orbital.push_back(o);
        }
    }
    return source;
}

/// Computes the states of one k-point.
///
/// Args:
///   cheby: The expansion driver of this k-point, in any operator form.
///   S: The overlap; read in the solve form only.
///   Zt: The S^-1/2 factor; read in the solve and sandwich forms.
///   atomic_data: Names the atoms, so a state does not depend on the partition.
///   options: Energies, window, count and seed.
///   source: Local matrix row of each output orbital (LabelOwnedOrbitals).
///   coefficients: (n_energy, n_sample, source.size()), written.
///   mean, spread, norm2: (n_energy, n_sample), written: <E> and its standard
///     deviation in eV, and c^H S c before normalization, per orbital-basis spin.
/// Returns:
///   The number of Chebyshev terms used.
template <typename T>
int ComputeQuasiEigenstates(Chebyshev<T>& cheby, SpinFactoredMatrix<T>* S,
                            SpinFactoredMatrix<T>* Zt,
                            const vbcsr::atomic::AtomicData& atomic_data,
                            const QuasiEigenstateOptions& options, const std::vector<int>& source,
                            std::complex<double>* coefficients, double* mean, double* spread,
                            double* norm2) {
    using MultiVector = vbcsr::DistMultiVector<T>;
    const int n_energy = static_cast<int>(options.energies.size());
    const int n_sample = options.n_samples;
    vbcsr::DistGraph* graph = cheby.H.graph;

    if (cheby.form != ChebyOpForm::Orthogonal && Zt == nullptr) {
        throw std::runtime_error("Quasi-eigenstates of a non-orthogonal model need S^{-1/2}.");
    }
    if (cheby.form == ChebyOpForm::Solve && S == nullptr) {
        throw std::runtime_error("Quasi-eigenstates in the solve form need the overlap.");
    }

    const auto tables = detail::SqrtGaussianTables(options.energies, options.eta, cheby.center,
                                                   cheby.half_width, options.coeff_eps);
    size_t degree = 0;
    for (const auto& table : tables) degree = std::max(degree, table.size());

    auto previous = std::make_unique<MultiVector>(graph, n_sample);
    auto current = std::make_unique<MultiVector>(graph, n_sample);
    auto next = std::make_unique<MultiVector>(graph, n_sample);
    current->set_random(static_cast<uint64_t>(options.seed), /*normalize=*/false,
                        atomic_data.atom_index.data());
    if (cheby.form == ChebyOpForm::Solve) {
        MetricSampler<T>(*S, *Zt).Sample(*current, *previous);
    } else {
        previous->copy_from(*current);
    }

    std::vector<std::unique_ptr<MultiVector>> states;
    for (int e = 0; e < n_energy; ++e) {
        states.push_back(std::make_unique<MultiVector>(graph, n_sample));
        states[e]->set_constant(T(0.0));
    }
    auto accumulate = [&](size_t n, const MultiVector& term) {
        for (int e = 0; e < n_energy; ++e) {
            if (n < tables[e].size()) states[e]->axpy(CoeffCast<T>::apply(tables[e][n]), term);
        }
    };

    accumulate(0, *previous);
    if (degree > 1) {
        cheby.apply_op(*previous, *current);
        accumulate(1, *current);
    }
    for (size_t n = 2; n < degree; ++n) {
        if ((n & 15) == 0) util::throw_if_interrupted(graph->comm);
        cheby.apply_op(*current, *next);
        next->axpby(T(-1.0), *previous, T(2.0));
        accumulate(n, *next);
        previous->swap(*current);
        current->swap(*next);
    }

    // In the sandwich form the states are still in the orthogonalized basis
    // here, where the metric is the identity; the solve form carries S.
    const bool metric = cheby.form == ChebyOpForm::Solve;
    MultiVector& image = *current;
    MultiVector& scratch = *next;
    for (int e = 0; e < n_energy; ++e) {
        std::unique_ptr<MultiVector> state = std::move(states[e]);
        cheby.apply_op(*state, image);

        auto in_metric = [&](MultiVector& x) -> MultiVector& {
            if (!metric) return x;
            S->mult_dense(x, scratch);
            return scratch;
        };
        const std::vector<T> second = image.bdot(in_metric(image));
        const std::vector<T> first = image.bdot(in_metric(*state));
        const std::vector<T> zeroth = state->bdot(metric ? scratch : *state);

        std::vector<double> scale(n_sample);
        for (int s = 0; s < n_sample; ++s) {
            const size_t i = static_cast<size_t>(e) * n_sample + s;
            const double weight = std::real(zeroth[s]);
            if (!(weight > 0.0)) {
                throw std::runtime_error(
                    "The quasi-eigenstate at " + std::to_string(options.energies[e]) +
                    " eV is zero: there are no states near this energy.");
            }
            const double x = std::real(first[s]) / weight;
            const double x2 = std::real(second[s]) / weight;
            mean[i] = cheby.center + cheby.half_width * x;
            spread[i] = cheby.half_width * std::sqrt(std::max(0.0, x2 - x * x));
            norm2[i] = weight;
            scale[s] = 1.0 / std::sqrt(weight);
        }

        MultiVector* out = state.get();
        if (cheby.form == ChebyOpForm::Sandwich) {
            Zt->mult_dense(*state, scratch);
            out = &scratch;
        }
        const size_t n_row = source.size();
        std::complex<double>* block =
            coefficients + static_cast<size_t>(e) * static_cast<size_t>(n_sample) * n_row;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_row; ++i) {
            const T* values = out->row_data(source[i]);
            for (int s = 0; s < n_sample; ++s) {
                block[static_cast<size_t>(s) * n_row + i] = scale[s] * std::complex<double>(values[s]);
            }
        }
    }
    return static_cast<int>(degree);
}

}  // namespace calc
}  // namespace rsatb

#endif  // RSATB_CALC_QUASI_EIGENSTATE_HPP
