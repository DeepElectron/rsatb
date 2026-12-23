#ifndef RSATB_CALC_OBSERVABLES_HPP
#define RSATB_CALC_OBSERVABLES_HPP

// The physical quantities RSATB computes.
//
// These were methods on RSATB, which meant they could only be exercised by
// constructing a full calculation: communicators, atomic data, a model, and a
// setup pass. As free functions over an ObservableContext they depend on the
// operators and sample vectors alone.
//
// Every one of them has the same shape: loop over the k-points this rank owns,
// write into the slice of a [global_nk][per_k] buffer, and reduce. The context
// owns that reduction so the loop bodies stay about physics.

#include "../utils/interrupt.hpp"
#include "../utils/profile.hpp"
#include "../setup/operator_assembly.hpp"
#include "ac.hpp"
#include "cheby.hpp"
#include "collocation.hpp"
#include "dos.hpp"
#include "pdos.hpp"
#include "quasi_eigenstate.hpp"
#include "rs_density.hpp"
#include "rs_ldos.hpp"
#include "fft.hpp"
#include "fftcheb_transport.hpp"
#include "metric_sampler.hpp"
#include "msd.hpp"
#include "msd_spectral.hpp"
#include "occupation.hpp"

#include "vbcsr/core/atomic/atomic_data.hpp"
#include "vbcsr/core/dist_multivector.hpp"
#include "vbcsr/core/dist_vector.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

namespace rsatb {
namespace calc {

using ObservableScalar = std::complex<double>;

/// The random vectors the stochastic trace estimators sample with.
struct SampleVectors {
    using Vector = vbcsr::DistVector<ObservableScalar>;
    using MultiVector = vbcsr::DistMultiVector<ObservableScalar>;

    int nsamples = 1;
    std::unique_ptr<Vector> sample_vec;
    std::unique_ptr<MultiVector> sample_multi_vec;

    void reset() {
        sample_vec.reset();
        sample_multi_vec.reset();
        nsamples = 1;
    }

    /// Draws the sample vectors: unit-norm random phase, from an explicit seed.
    ///
    /// Random phase rather than a normalised complex Gaussian. Both are unit
    /// norm, so every estimator downstream reads the same mu_0 = <v,v> = 1, but
    /// the phase draw carries less variance (it cancels the whole diagonal
    /// sum_i |A_ii|^2 where the Gaussian only cancels (tr A)^2 / N) and its
    /// norm is |v|^2 = N analytically -- so normalising is a scale by
    /// 1/sqrt(N) and the global dot product that used to pay for it is gone.
    ///
    /// The seed is not optional. These vectors used to come from
    /// std::random_device via per-thread engines over static slices, so the
    /// answer moved with the entropy pool, the thread count AND the rank count:
    /// four runs of one DOS gave four different curves with no way to pin them.
    ///
    /// A single sample uses the vector form rather than a one-column
    /// multivector because the kernels have a cheaper path for it.
    void initialize(vbcsr::atomic::AtomicData& atomic_data, int requested_nsamples,
                    unsigned long seed) {
        reset();
        nsamples = requested_nsamples;
        if (nsamples == 1) {
            sample_vec = std::make_unique<Vector>(atomic_data.get_graph());
            sample_vec->set_random(static_cast<uint64_t>(seed), /*normalize=*/true,
                                   atomic_data.atom_index.data());
            return;
        }
        sample_multi_vec = std::make_unique<MultiVector>(atomic_data.get_graph(), nsamples);
        sample_multi_vec->set_random(static_cast<uint64_t>(seed), /*normalize=*/true,
                                     atomic_data.atom_index.data());
    }
};

/// Everything an observable needs that is not one of its own arguments.
struct ObservableContext {
    using Matrix = vbcsr::BlockSpMat<ObservableScalar>;

    setup::OperatorSet* operators = nullptr;
    vbcsr::atomic::AtomicData* atomic_data = nullptr;
    /// One-slot fragment-basis cache owned by the RSATB object (null when
    /// the caller has none): the real-space tasks share their fragment
    /// eigensolves through it across calls of one setup.
    detail::FragmentBasisCache* fragment_cache = nullptr;
    const SampleVectors* samples = nullptr;
    /// Leaders of each sub-communicator; per-k results are summed across it.
    MPI_Comm master_comm = MPI_COMM_NULL;
    /// This rank's sub-communicator; complete results are broadcast within it.
    MPI_Comm sub_comm = MPI_COMM_NULL;
    bool verbose = false;
    /// Spin components per spatial orbital in the basis: 1, or 2 for spinor.
    int spin_components = 1;

    /// States per basis function: 2 when the basis holds one spin and both
    /// are degenerate, 1 when it is a spinor basis holding both explicitly.
    double SpinDegeneracy() const { return spin_components == 2 ? 1.0 : 2.0; }

    /// States in the simulated cell, both spins counted: what the DOS integrates
    /// to over the whole spectrum, and the most electrons the cell can hold.
    double StatesInCell() const {
        return SpinDegeneracy() * static_cast<double>(atomic_data->norb());
    }

    setup::OperatorSet& RequireOperators() const {
        if (operators == nullptr) {
            throw std::runtime_error(
                "RSATB is not set up yet. Call setup(...) before computing properties.");
        }
        return *operators;
    }

    /// Reduces a per-k-point result across ranks, in place.
    ///
    /// Sub-communicator leaders sum their disjoint k-point slices, then the
    /// complete array is broadcast within each sub-communicator. Summation is
    /// safe precisely because the slices are disjoint and unowned entries are
    /// zero.
    void GatherKPointResults(std::vector<double>* values) const {
        if (values->empty()) return;
        if (master_comm != MPI_COMM_NULL) {
            std::vector<double> reduced(values->size(), 0.0);
            MPI_Allreduce(values->data(), reduced.data(), static_cast<int>(values->size()),
                          MPI_DOUBLE, MPI_SUM, master_comm);
            values->swap(reduced);
        }
        if (sub_comm != MPI_COMM_NULL) {
            MPI_Bcast(values->data(), static_cast<int>(values->size()), MPI_DOUBLE, 0, sub_comm);
        }
    }

    /// Publishes a grid that is identical for every k-point, in place.
    ///
    /// Energy and frequency axes depend only on the spectral bounds, so a rank
    /// owning no k-point computes nothing and must be given the grid rather
    /// than contribute to it. This replaces summing the grid across ranks,
    /// which worked only because non-contributing ranks left it zero-filled.
    void BroadcastSharedGrid(std::vector<double>* values, bool owner_has_values) const {
        if (values->empty()) return;
        if (master_comm != MPI_COMM_NULL) {
            int master_rank = 0;
            int master_size = 1;
            MPI_Comm_rank(master_comm, &master_rank);
            MPI_Comm_size(master_comm, &master_size);
            const int candidate = owner_has_values ? master_rank : master_size;
            int root = candidate;
            MPI_Allreduce(&candidate, &root, 1, MPI_INT, MPI_MIN, master_comm);
            if (root < master_size) {
                MPI_Bcast(values->data(), static_cast<int>(values->size()), MPI_DOUBLE, root, master_comm);
            }
        }
        if (sub_comm != MPI_COMM_NULL) {
            MPI_Bcast(values->data(), static_cast<int>(values->size()), MPI_DOUBLE, 0, sub_comm);
        }
    }

    /// Builds the Chebyshev driver for the operator form this k-point records.
    std::unique_ptr<Chebyshev<ObservableScalar>> MakeChebyshev(
        const setup::OperatorSet::KPointOperatorState& state) const {
        Matrix* hk = state.hamiltonian.get();
        auto* sk = state.overlap.get();
        auto* preconditioner = state.preconditioner.get();
        const auto& ops = RequireOperators();

        if (!hk) {
            throw std::runtime_error("Hamiltonian is not available for the requested k-point.");
        }
        // Each form names the operands it needs; check them rather than
        // dereferencing on trust. build_preconditioner sets the form and those
        // operands together, so a null here is a broken invariant upstream --
        // worth saying so, instead of segfaulting inside the constructor.
        switch (state.form()) {
            case ChebyOpForm::Orthogonal:
                return std::make_unique<Chebyshev<ObservableScalar>>(
                    *hk, ops.emin(), ops.emax(), verbose);
            case ChebyOpForm::Sandwich:
                if (!preconditioner) {
                    throw std::runtime_error(
                        "The sandwich form needs a preconditioner to supply Z, but this "
                        "k-point has none.");
                }
                return std::make_unique<Chebyshev<ObservableScalar>>(
                    *hk, *preconditioner, preconditioner->get_type(), ops.emin(), ops.emax(),
                    verbose);
            case ChebyOpForm::Solve:
                if (!sk) {
                    throw std::runtime_error(
                        "The solve form needs the overlap S, but this k-point has none.");
                }
                if (preconditioner) {
                    return std::make_unique<Chebyshev<ObservableScalar>>(
                        *hk, *sk, *preconditioner, preconditioner->get_type(), ops.emin(),
                        ops.emax(), verbose);
                }
                return std::make_unique<Chebyshev<ObservableScalar>>(
                    *hk, *sk, ops.emin(), ops.emax(), verbose);
        }
        throw std::runtime_error("Unhandled Chebyshev operator form.");
    }

    /// Returns the global index of the Gamma point, agreed across all ranks.
    int SelectGammaKPointIndex() const;
};

inline bool IsGammaKPoint(const std::vector<double>& kpoint, double tol = 1e-12) {
    for (double value : kpoint) {
        if (std::abs(value) > tol) return false;
    }
    return true;
}

inline int ObservableContext::SelectGammaKPointIndex() const {
    const auto& ops = RequireOperators();
    int local_gamma = ops.global_nk();
    for (const auto& kp : ops.local_kpoints()) {
        if (IsGammaKPoint(kp.second)) {
            local_gamma = std::min(local_gamma, kp.first);
        }
    }

    int global_gamma = local_gamma;
    if (master_comm != MPI_COMM_NULL) {
        MPI_Allreduce(&local_gamma, &global_gamma, 1, MPI_INT, MPI_MIN, master_comm);
    }
    if (sub_comm != MPI_COMM_NULL) {
        MPI_Bcast(&global_gamma, 1, MPI_INT, 0, sub_comm);
    }
    if (global_gamma >= ops.global_nk()) {
        throw std::runtime_error(
            "This observable requires a Gamma point in the setup k-point list.");
    }
    return global_gamma;
}

/// Maps an axis name onto a Cartesian index.
inline int AxisToIndex(const std::string& axis) {
    if (axis == "x") return 0;
    if (axis == "y") return 1;
    if (axis == "z") return 2;
    throw std::runtime_error("compute_msd_spectrum axis must be one of: x, y, z");
}

inline const op::VelocityAxis& SelectAxisData(
    const op::VelocityTriplet& velocity, int axis_idx) {
    if (axis_idx == 0) return velocity.x;
    if (axis_idx == 1) return velocity.y;
    if (axis_idx == 2) return velocity.z;
    throw std::runtime_error("compute_msd_spectrum axis must be one of: x, y, z");
}

// Normalization volume for the transport prefactor -- the full set the
// inputs schema (AXIS) offers: 'abc' is the cell volume, a cyclic pair
// ('ab', 'bc', 'ca') the corresponding lattice-plane area, and a single
// letter that lattice vector's length (a 1D wire's normalization). The 3D
// and planar cases delegate to AtomicData::volume; the 1D lengths are
// computed here, where the transport meaning of the axis knob is defined --
// AtomicData::volume never implemented them, so single-letter inputs threw
// "Invalid axis" from deep inside the geometry layer.
/// The SI value of one unit of a conductivity rsatb assembles: velocities in
/// eV Angstrom (hbar = 1), energies in eV, and the measure of the task's axis in
/// Angstrom^d, so a conductivity is e^2/hbar times Angstrom^(2 - d).
///   d = 3, the cell volume ("abc"): e^2/(hbar Angstrom) = 2.4341348e6 S/m
///   d = 2, a lattice plane ("ab"): e^2/hbar = 2.4341348e-4 S, a sheet conductance
///   d = 1, a lattice vector ("a"): e^2 Angstrom/hbar = 2.4341348e-14 S m
/// Until 2026-11-30 the d = 3 factor was applied to every axis, so sheet values
/// came out 1e10 too large and line values 1e20.
inline double ConductivityToSi(const std::string& axis) {
    constexpr double e2_over_hbar = 2.4341348e-4;  // S
    switch (axis.size()) {
        case 3: return e2_over_hbar * 1e10;
        case 2: return e2_over_hbar;
        case 1: return e2_over_hbar * 1e-10;
    }
    throw std::runtime_error("Conductivity axis must name one, two or three cell axes, not '" + axis + "'.");
}

inline double TransportNormalizationVolume(vbcsr::atomic::AtomicData& atomic_data,
                                           const std::string& axis) {
    if (axis == "a" || axis == "b" || axis == "c") {
        const int row = (axis == "a") ? 0 : (axis == "b") ? 1 : 2;
        const double* v = atomic_data.cell.data() + 3 * row;
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    return atomic_data.volume(axis);
}

// Density of states. The user-facing knob is the energy resolution `de_ev`
// (eV); the internal step/moment counts are derived from it against the
// spectral span, which only exists here at run time:
//
//   nt = ceil(span / dE)   -- Chebyshev time steps / grid half-size
//
// Two kernels behind one contract, both driven by the same moment
// recurrence (kpm_dos_moments, ~2*span/dE matvecs with the Hermitian
// doubling):
//
//   method "kpm"  -- Jackson-smoothed moment summation. The default: the
//                    kernel is strictly positive (no negative DOS, no
//                    ringing).
//   method "corr" -- the TBPM correlation kernel: the time series
//                    C(t_j) = Sum_n c_n(t_j) mu_n is reconstructed from the
//                    same moments (corr_from_moments) and fed through the
//                    historical Hann window + FFT, reproducing the stepwise
//                    estimator's output to expansion truncation at moment
//                    cost. Stepwise propagation itself survives only as an
//                    inline cross-check in test_dos.
//
// Both kernels honour dE as their broadening FWHM and report on the same
// uniform 2*nt energy grid, so switching methods changes the kernel, not
// the resolution, the cost class, or the output shape.
//
// The result is in states/eV of the simulated cell, both spins counted: over
// the whole spectrum it integrates to StatesInCell(), and up to the Fermi level
// to the electron count fermi_level and occupation report.
inline void ComputeDos(const ObservableContext& context, double de_ev, std::vector<double>& dos_out, std::vector<double>& omega_out,
                       const std::string& method = "kpm") {
    RSATB_PHASE("task/dos");
    util::InterruptGuard interrupt_guard;
        auto& ops = context.RequireOperators();
        if (!ops.has_bounds()) {
            throw std::runtime_error("Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
        }
        if (method != "kpm" && method != "corr") {
            throw std::runtime_error("dos method must be 'kpm' or 'corr', got '" + method + "'");
        }
        if (!(de_ev > 0.0)) {
            throw std::runtime_error("dos dE must be a positive energy resolution in eV");
        }

        const double span = ops.emax() - ops.emin();
        const double half_width = span / 2.0;
        // dE is the FWHM of the effective broadening kernel; each estimator
        // derives its own count from its own kernel theory.
        //
        // corr: a Hann-windowed correlation over nt samples of dt =
        // pi/half_width; FWHM measured on a delta spectrum is
        // 1.96*half_width/nt, so nt = span/dE delivers 0.98*dE. nt also
        // sizes the shared 2*nt output grid (~2 points per FWHM), so
        // switching kernels never changes the output shape.
        const int nt = std::max(1, static_cast<int>(std::ceil(span / de_ev)));
        // kpm: the Jackson kernel at N moments is a Gaussian of sigma =
        // pi*half_width/N (Weisse et al., RMP 78, 275), so FWHM =
        // sqrt(8 ln 2)*sigma and N = sqrt(8 ln 2)*pi*half_width/dE = 7.396*
        // half_width/dE. The delta-spectrum measurement gives 7.39/N,
        // matching the theory to 0.1%.
        //
        // The corr kernel needs the moments of the longest reconstructed
        // time e^{-i Op nt*pi} instead: the Bessel truncation length at
        // nt*pi, about 3.14*nt + tail -- the same cost class.
        int N;
        if (method == "kpm") {
            const double jackson_fwhm = std::sqrt(8.0 * std::log(2.0)) * M_PI;
            N = std::max(1, static_cast<int>(std::ceil(jackson_fwhm * half_width / de_ev)));
        } else {
            std::vector<std::complex<double>> coeffs_tot;
            rsatb::calc::timeprop_coeff(nt * M_PI, 1e-14, true, coeffs_tot);
            N = static_cast<int>(coeffs_tot.size());
        }

        int world_rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        if (world_rank == 0 && util::Log::enabled(util::LogLevel::kProgress)) {
            std::cout << "dos: dE " << de_ev << " eV over span " << span
                      << " eV -> " << nt << " steps, " << N << " moments ("
                      << method << ")" << std::endl;
        }

        std::vector<double> local_dos(ops.global_nk() * 2 * nt, 0.0);

        double scale = half_width;
        double shift = (ops.emax() + ops.emin()) / 2.0;

        if (method == "kpm") {
            for (const auto& kp : ops.local_kpoints()) {
                int k_idx = kp.first;
                auto cheby = context.MakeChebyshev(ops.kpoint_state(k_idx));

                std::vector<std::complex<double>> mu =
                    (context.samples->nsamples == 1)
                        ? rsatb::calc::kpm_dos_moments(*cheby, *context.samples->sample_vec, N)
                        : rsatb::calc::kpm_dos_moments(*cheby, *context.samples->sample_multi_vec, N);

                // Amplitude convention matches the correlation route: the
                // unnormalised inverse FFT of C(t) sampled at dt = pi gives
                // 2*rho_scaled, so the KPM density (integral mu_0 = 1) is
                // scaled by 2 as well. Verified against "corr" in test_dos.
                // A bin average, not a point sample: see kpm_bin_density.
                const std::vector<double> rho = rsatb::calc::kpm_bin_density(mu, nt);
                size_t offset = k_idx * 2 * nt;
                for (int i = 0; i < 2 * nt; ++i) {
                    local_dos[offset + i] = 2.0 * rho[i];
                }
            }
        } else {
            for (const auto& kp : ops.local_kpoints()) {
                int k_idx = kp.first;
                const auto& state = ops.kpoint_state(k_idx);

                auto cheby = context.MakeChebyshev(state);

                // One moment recurrence replaces nt stepwise propagations of
                // ~19 matvecs each; the reconstructed series is identical to
                // the stepwise one to expansion truncation (test_dos).
                std::vector<std::complex<double>> mu =
                    (context.samples->nsamples == 1)
                        ? rsatb::calc::kpm_dos_moments(*cheby, *context.samples->sample_vec, N)
                        : rsatb::calc::kpm_dos_moments(*cheby, *context.samples->sample_multi_vec, N);
                std::vector<std::complex<double>> cdos;
                rsatb::calc::corr_from_moments(mu, nt, cdos);

                // Transform per K-point: Hann-windowed correlation, mirrored
                // to negative times, inverse FFT.
                std::vector<std::complex<double>> cdos_full(2 * nt + 1);
                cdos_full[0] = cdos[0];

                for (int i = 1; i <= nt; ++i) {
                    double factor = 0.5 * (1 + std::cos(M_PI * (i - 1) / nt));
                    cdos_full[i] = cdos[i] * factor;
                    cdos_full[2 * nt - i] = std::conj(cdos[i]) * factor;
                }

                std::vector<std::complex<double>> temp_dos(2 * nt);
                rsatb::calc::ifft_1d(2 * nt, cdos_full.data(), temp_dos.data());

                // Store in local_dos at offset k_idx * 2*nt
                size_t offset = k_idx * 2 * nt;
                for (int i = 0; i < nt; ++i) {
                    local_dos[offset + i] = temp_dos[nt + i].real();
                    local_dos[offset + nt + i] = temp_dos[i].real();
                }
            }
        }

        // Both routes above give 2 rho(x), rho being the density in the scaled
        // variable x = (E - shift) / half_width, of unit integral since the
        // sample vectors are unit-norm. So per unit of E the density of one unit
        // of trace is 2 rho / span, and the trace is StatesInCell().
        const double to_states_per_ev = context.StatesInCell() / span;
        for (double& value : local_dos) value *= to_states_per_ev;

        dos_out = std::move(local_dos);
        context.GatherKPointResults(&dos_out);

        // Omega depends only on the spectral bounds, so every rank builds it.
        omega_out.resize(2 * nt);
        for(int i=0; i<nt; ++i) {
            omega_out[i] = (i - nt) * scale / nt + shift;
            omega_out[nt + i] = i * scale / nt + shift;
        }
    }

// Projected DOS: the DOS recursion with a per-group segmented reduction
// (calc/pdos.hpp). One run yields every group plus the all-rows total, on the
// same energy grid ComputeDos uses, so sum_g pdos_g = total holds bin by bin.
//
// WHICH population comes out follows the operator form and is returned in
// `population_out` rather than chosen: the sandwich form projects onto Lowdin
// orbitals, the solve form onto Mulliken populations (which may legitimately
// go negative). See pdos.hpp for the derivation. KPM (Jackson) only: the
// correlation route reconstructs per group just as linearly, but nothing
// production asks for it yet. In states/eV of the simulated cell, as ComputeDos.
inline void ComputePdos(const ObservableContext& context, double de_ev,
                        const std::string& projection, std::vector<double>& pdos_out,
                        std::vector<double>& total_out, std::vector<double>& omega_out,
                        int& n_group_out, std::string& population_out,
                        std::vector<int>& group_type_out,
                        std::vector<int>& group_slot_out) {
    RSATB_PHASE("task/pdos");
    util::InterruptGuard interrupt_guard;
    auto& ops = context.RequireOperators();
    if (!ops.has_bounds()) {
        throw std::runtime_error(
            "Spectral bound is not computed yet. Set it true during Setup stage for random "
            "state method support.");
    }
    if (!(de_ev > 0.0)) {
        throw std::runtime_error("pdos dE must be a positive energy resolution in eV");
    }
    if (context.atomic_data == nullptr) {
        throw std::runtime_error("pdos needs atomic data for the orbital grouping.");
    }

    PdosGroups groups;
    if (projection == "atom") {
        groups = PdosGroupsByAtom(*context.atomic_data, context.atomic_data->comm);
    } else if (projection == "orbital_slot") {
        groups = PdosGroupsByOrbitalSlot(*context.atomic_data);
    } else {
        throw std::runtime_error("pdos projection must be 'atom' or 'orbital_slot', got '" +
                                 projection + "'");
    }
    n_group_out = groups.n_groups;
    group_type_out = groups.group_type;
    group_slot_out = groups.group_slot;

    const double span = ops.emax() - ops.emin();
    const double half_width = span / 2.0;
    const int nt = std::max(1, static_cast<int>(std::ceil(span / de_ev)));
    // Same kernel theory as ComputeDos's kpm branch: Jackson at N moments is
    // a Gaussian of FWHM 7.396 * half_width / N.
    const double jackson_fwhm = std::sqrt(8.0 * std::log(2.0)) * M_PI;
    const int N = std::max(1, static_cast<int>(std::ceil(jackson_fwhm * half_width / de_ev)));

    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    if (world_rank == 0 && util::Log::enabled(util::LogLevel::kProgress)) {
        std::cout << "pdos: dE " << de_ev << " eV over span " << span << " eV -> " << nt
                  << " steps, " << N << " moments, " << groups.n_groups << " groups ("
                  << projection << ")" << std::endl;
    }

    const double scale = half_width;
    const double shift = (ops.emax() + ops.emin()) / 2.0;

    const double to_states_per_ev = context.StatesInCell() / span;  // as ComputeDos
    const size_t per_k = static_cast<size_t>(groups.n_groups) * 2 * nt;
    std::vector<double> local_pdos(ops.global_nk() * per_k, 0.0);
    std::vector<double> local_total(ops.global_nk() * static_cast<size_t>(2 * nt), 0.0);
    population_out = "";

    for (const auto& kp : ops.local_kpoints()) {
        const int k_idx = kp.first;
        auto cheby = context.MakeChebyshev(ops.kpoint_state(k_idx));
        // The population convention follows the operator form; report it.
        population_out = cheby->op_is_hermitian() ? "lowdin" : "mulliken";

        const PdosMoments mom =
            (context.samples->nsamples == 1)
                ? kpm_pdos_moments(*cheby, *context.samples->sample_vec, N, groups)
                : kpm_pdos_moments(*cheby, *context.samples->sample_multi_vec, N, groups);

        // Same amplitude as ComputeDos, so total == the dos task's output and
        // the group rows sum to it.
        const std::vector<double> rho_total = kpm_bin_density(mom.total, nt);
        for (int i = 0; i < 2 * nt; ++i) {
            local_total[k_idx * static_cast<size_t>(2 * nt) + i] = 2.0 * rho_total[i] * to_states_per_ev;
        }
        std::vector<std::complex<double>> mu_g(N);
        for (int g = 0; g < groups.n_groups; ++g) {
            for (int m = 0; m < N; ++m) mu_g[m] = mom.at(g, m);
            const std::vector<double> rho = kpm_bin_density(mu_g, nt);
            double* out = local_pdos.data() + k_idx * per_k +
                          static_cast<size_t>(g) * 2 * nt;
            for (int i = 0; i < 2 * nt; ++i) out[i] = 2.0 * rho[i] * to_states_per_ev;
        }
    }

    pdos_out = std::move(local_pdos);
    total_out = std::move(local_total);
    context.GatherKPointResults(&pdos_out);
    context.GatherKPointResults(&total_out);

    omega_out.resize(2 * nt);
    for (int i = 0; i < nt; ++i) {
        omega_out[i] = (i - nt) * scale / nt + shift;
        omega_out[nt + i] = i * scale / nt + shift;
    }
}

// AC conductivity. Two routes to the same Kubo correlator, both sampling at
// the correlator's Nyquist step pi/(2*half_width) (calc::kAcOversample), so
// both are alias-free and agree sample for sample:
//
//   method "concurrent" -- shared-Chebyshev-state evolution (the default):
//                          one long recurrence per time block replaces
//                          step-by-step propagation, ~9x fewer propagation
//                          matvecs at the default block.
//   method "sequential" -- stepwise propagation, one pi/2 expansion per
//                          sample. Kept as the independent cross-check.
//
// Both report sigma on the same (nt+1)-point frequency grid up to the
// half-width; `block` (concurrent only) caps the stored-state memory,
// 0 = the built-in default min(nt, 128).
inline void ComputeAc(const ObservableContext& context, int nt, int n_kpm, double temp, double mu, std::vector<double>& ac_out, std::vector<double>& omega_out, std::string axis="abc",
                      const std::string& method = "concurrent", int block = 0) {
    RSATB_PHASE("task/ac");
    util::InterruptGuard interrupt_guard;
        // Output size: global_nk * (nt+1) * 6
        auto& ops = context.RequireOperators();
        if (!ops.has_bounds()) {
            throw std::runtime_error("Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
        }
        if (!ops.has_velocity()) {
            throw std::runtime_error("compute_ac requires a velocity-capable model/operator setup.");
        }
        if (method != "concurrent" && method != "sequential") {
            throw std::runtime_error("ac method must be 'concurrent' or 'sequential', got '" + method + "'");
        }

        std::vector<double> local_ac(ops.global_nk() * (nt + 1) * 6, 0.0);

        double scale = (ops.emax() - ops.emin()) / 2.0;
        double shift = (ops.emax() + ops.emin()) / 2.0;
        double beta = (temp > 0.0) ? (1.0 / (temp * 8.617333262e-5)) : std::numeric_limits<double>::infinity();
        // The correlator is a trace over the basis. A spin-degenerate basis
        // holds one spin, so g_s = 2; a spinor basis holds both, g_s = 1. The
        // dc spectrum carries the same g_s.
        const double spin_degeneracy = context.SpinDegeneracy();
        double ac_prefactor = spin_degeneracy * (double)context.atomic_data->norb() /
                              TransportNormalizationVolume(*context.atomic_data, axis);

        const bool concurrent = (method == "concurrent");
        // Both correlator routes sample at the alias-free Nyquist step.
        const int ns = nt * rsatb::calc::kAcOversample;
        const double t_step = M_PI / scale / rsatb::calc::kAcOversample;
        if (concurrent && block <= 0) block = std::min(nt, 128);

        // Precompute omega
        std::vector<double> omega(nt + 1);
        for(int i=0; i<=nt; ++i) {
             omega[i] = i * scale / (nt + 1);
        }

        for (const auto& kp : ops.local_kpoints()) {
            int k_idx = kp.first;
            const auto& state = ops.kpoint_state(k_idx);
            const auto& velocity = ops.velocity_state(k_idx);
            auto cheby = context.MakeChebyshev(state);

            std::vector<std::complex<double>> cac;

            if (concurrent) {
                if (context.samples->nsamples == 1) {
                    rsatb::calc::corr_ac_concurrent(*cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), *context.samples->sample_vec, nt, temp, mu, n_kpm, 1e-14, &cac, block);
                } else {
                    rsatb::calc::corr_ac_concurrent(*cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), *context.samples->sample_multi_vec, nt, temp, mu, n_kpm, 1e-14, &cac, block);
                }
            } else if (context.samples->nsamples == 1) {
                rsatb::calc::corr_ac(*cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), *context.samples->sample_vec, nt, temp, mu, scale, shift, n_kpm, 1e-14, &cac);
            } else {
                rsatb::calc::corr_ac(*cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), *context.samples->sample_multi_vec, nt, temp, mu, scale, shift, n_kpm, 1e-14, &cac);
            }


            // Transform and store in local_ac. The sine transform runs over
            // the ns correlator samples; the reported grid stays (nt+1)
            // frequencies up to the half-width for either method.
            size_t k_offset = k_idx * (nt + 1) * 6;

            for( int iac=0; iac<6; ++iac ){
                for( int iw=0; iw<=nt; ++iw ){
                    size_t idx = k_offset + iw*6+iac;
                    double val = 0.0;
                    if (omega[iw] != 0.0){
                        for( int it=0; it<=ns; ++it ){
                            val += 2.0 * std::sin(omega[iw]*it*t_step) * std::exp(-2.0*std::pow((double)(it+1) / (ns+1), 2)) * cac[it*6+iac].imag();
                        }
                        const double thermal_factor =
                            (temp > 0.0) ? (std::exp(-beta * omega[iw]) - 1.0) : -1.0;
                        val = ac_prefactor * t_step * val * thermal_factor / omega[iw];
                    }
                    local_ac[idx] = val;
                }
            }
        }

        ac_out = std::move(local_ac);
        context.GatherKPointResults(&ac_out);

        omega_out = omega;
    }

    // Compute the full zero-temperature transport spectrum on the native
    // Chebyshev energy grid for every k-point handled by this RSATB instance.
    //
    // Output layout:
    // - `sigma_out` has shape [global_nk_, n_moments, 6] flattened in row-major
    //   order with tensor components stored as (xx, xy, xz, yy, yz, zz).
    // - `energy_out` has length `n_moments` and is shared by all k-points.
    //
    // `formulation="greenwood"` fills the diagonal components from the
    // longitudinal DC spectrum.
    // `formulation="bastin"` fills the full upper-triangular tensor and
    // includes Hall-type responses for complex Hamiltonians.
// DC spectrum. Two evaluations of the same Greenwood contraction:
//
//   method "fftcheb" -- row-store + row DCT (the default): the right
//                       algorithm for the FULL energy grid; memory
//                       6 * n_moments * rows, bounded by partition
//                       sections at the price of recurrence re-passes.
//                       Also the only route for formulation "bastin".
//   method "qe"      -- quasi-eigenstate accumulation (TBPM layout,
//                       arXiv:2510.17432): memory 3 * NE * rows for an
//                       NE-node window, one pass, no row FFTs. The route
//                       ComputeDc uses for sigma(mu, T), where the thermal
//                       window is a few dozen nodes. Greenwood only.
//
// Both produce identical numbers on shared nodes (same moments, same
// kernel weights, different contraction order) -- checked in
// test_fftcheb_transport.
inline void ComputeDcSpectrum(
    const ObservableContext& context,
        int n_moments,
        std::vector<double>& sigma_out,
        std::vector<double>& energy_out,
        std::string formulation = "greenwood",
        std::string axis = "abc",
        int partition_sections = 0,
        size_t max_workspace_mb = 0,
        std::string kernel = "jackson",
        const std::string& method = "fftcheb",
        const std::vector<int>& qe_nodes = {}
    ) {
        RSATB_PHASE("task/dc_spectrum");
        util::InterruptGuard interrupt_guard;
        auto& ops = context.RequireOperators();
        if (!ops.has_bounds()) {
            throw std::runtime_error("Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
        }
        if (!ops.has_velocity()) {
            throw std::runtime_error("compute_dc_spectrum requires a velocity-capable model/operator setup.");
        }
        if (method != "fftcheb" && method != "qe") {
            throw std::runtime_error("dc method must be 'fftcheb' or 'qe', got '" + method + "'");
        }
        if (method == "qe" && formulation != "greenwood") {
            throw std::runtime_error("dc method 'qe' supports formulation 'greenwood' only; "
                                     "'bastin' needs the fftcheb row transform");
        }

        const auto dc_formulation = parse_dc_formulation(formulation);
        const double trace_prefactor = static_cast<double>(context.atomic_data->norb()) /
                                       TransportNormalizationVolume(*context.atomic_data, axis);
        // Kubo-Greenwood: sigma(E) = (pi e^2 / hbar Omega) g_s Tr[v delta(E-H) v delta(E-H)].
        // The kernel accumulation below delivers (1/4) Tr[v delta v delta] per
        // trace (its Chebyshev normalisation), hence the 4 (8 for Bastin); the
        // 2 pi is the formula's pi times the spin degeneracy g_s = 2 of a
        // spin-degenerate basis, so every transport quantity is the SI value
        // with both spins (the optical conductivity carries the same g_s); a
        // spinor basis traces both spins itself, g_s = 1. Measured against the
        // dense Kubo sum on identical eigen-data: exactly 2 pi was missing
        // before 2026-09-08 (pub_exp/transport/RESULTS.md).
        const double spin_degeneracy = context.SpinDegeneracy();
        const double transport_prefactor = M_PI * spin_degeneracy *
            (dc_formulation == DCFormulation::Greenwood ? 4.0 : 8.0) * trace_prefactor;

        std::vector<double> local_sigma(ops.global_nk() * n_moments * 6, 0.0);
        std::vector<double> local_energy;

        for (const auto& kp : ops.local_kpoints()) {
            int k_idx = kp.first;
            const auto& state = ops.kpoint_state(k_idx);
            const auto& velocity = ops.velocity_state(k_idx);
            auto cheby = context.MakeChebyshev(state);

            SampleVectors::MultiVector sample_mv(context.atomic_data->get_graph(), context.samples->nsamples == 1 ? 1 : context.samples->nsamples);
            if (context.samples->nsamples == 1) {
                sample_mv.set_col(0, *context.samples->sample_vec);
            } else {
                sample_mv.copy_from(*context.samples->sample_multi_vec);
            }

            std::vector<double> sigma_k;
            std::vector<double> energy_k;
            if (method == "qe") {
                rsatb::calc::dc_spectrum_qe(
                    *cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), sample_mv, n_moments,
                    transport_prefactor, sigma_k, energy_k, parse_kpm_kernel(kernel), qe_nodes
                );
            } else {
                rsatb::calc::dc_spectrum_fftcheb(
                    *cheby, velocity.x.view(), velocity.y.view(), velocity.z.view(), sample_mv, n_moments, dc_formulation,
                    transport_prefactor, partition_sections, max_workspace_mb,
                    sigma_k, energy_k, parse_kpm_kernel(kernel)
                );
            }

            if (local_energy.empty()) {
                local_energy = energy_k;
            }

            const size_t offset = static_cast<size_t>(k_idx) * static_cast<size_t>(n_moments) * 6;
            std::copy(sigma_k.begin(), sigma_k.end(), local_sigma.begin() + offset);
        }

        sigma_out = std::move(local_sigma);
        context.GatherKPointResults(&sigma_out);

        // A sub-communicator that owns no k-point computed no energy grid, so
        // it has to receive one rather than contribute zeros.
        const bool has_energy = !local_energy.empty();
        energy_out.assign(static_cast<size_t>(n_moments), 0.0);
        if (has_energy) {
            energy_out = local_energy;
        }
        context.BroadcastSharedGrid(&energy_out, has_energy);
    }

    // Convenience wrapper over `compute_dc_spectrum(...)`.
    // It evaluates the finite-temperature conductivity tensor by integrating
    // the zero-temperature spectrum against -df/dE at the target (mu, T).
inline void ComputeDc(
    const ObservableContext& context,
        int n_moments,
        double mu,
        double temp,
        std::vector<double>& dc_out,
        std::string formulation = "greenwood",
        std::string axis = "abc",
        int partition_sections = 0,
        size_t max_workspace_mb = 0,
        std::string kernel = "jackson",
        const std::string& method = "fftcheb"
    ) {
        RSATB_PHASE("task/dc");
        util::InterruptGuard interrupt_guard;

        // With the qe route, sigma(eps) is only needed where -df/dE weighs
        // it: a window of nodes around mu (plus a floor of a few nodes for
        // the T = 0 interpolation). The window IS the memory: 3 * NE * rows
        // instead of the full-grid row store.
        std::vector<int> qe_nodes;
        if (method == "qe") {
            auto& ops = context.RequireOperators();
            const double half_width = (ops.emax() - ops.emin()) / 2.0;
            const double center = (ops.emax() + ops.emin()) / 2.0;
            const double kb = 8.617333262e-5;
            const double window = std::max(20.0 * temp * kb,
                                           3.0 * M_PI * half_width / n_moments);
            for (int k = 0; k < n_moments; ++k) {
                const int src = n_moments - 1 - k;
                const double theta = M_PI * (src + 0.5) / n_moments;
                const double energy = center + half_width * std::cos(theta);
                if (std::abs(energy - mu) <= window) qe_nodes.push_back(k);
            }
            if (qe_nodes.empty()) {
                throw std::runtime_error("dc: mu lies outside the spectral window");
            }
            int world_rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
            if (world_rank == 0 && util::Log::enabled(util::LogLevel::kProgress)) {
                std::cout << "dc: qe window " << qe_nodes.size() << " / " << n_moments
                          << " nodes around mu = " << mu << " eV" << std::endl;
            }
        }

        std::vector<double> sigma_spectrum;
        std::vector<double> energy_out;
        ComputeDcSpectrum(context, n_moments, sigma_spectrum, energy_out, formulation, axis,
                          partition_sections, max_workspace_mb, kernel, method, qe_nodes);

        auto& ops = context.RequireOperators();
        dc_out.assign(ops.global_nk() * 6, 0.0);
        for (int k_idx = 0; k_idx < ops.global_nk(); ++k_idx) {
            std::vector<double> sigma_k(sigma_spectrum.begin() + static_cast<size_t>(k_idx) * static_cast<size_t>(n_moments) * 6,
                                        sigma_spectrum.begin() + static_cast<size_t>(k_idx + 1) * static_cast<size_t>(n_moments) * 6);
            std::vector<double> dc_k;
            rsatb::calc::integrate_dc_spectrum(sigma_k, energy_out, mu, temp, dc_k);
            std::copy(dc_k.begin(), dc_k.end(), dc_out.begin() + static_cast<size_t>(k_idx) * 6);
        }
    }

// Diffusion spectrum DeltaX^2(E, t). ONE formalism -- the commutator
// velocity correlator, valid for every basis, form, and boundary condition
// -- behind two evaluation kernels on the `method` knob, both delivering
// the same [n_steps + 1, n_kpm] density-normalised contract on the same
// energy grid:
//
//   method "stepwise" -- the commutator kernel (msd.hpp): propagate the
//                        (psi, [X, U] psi) pair, re-expand delta(E - A~) at
//                        every output time. n_steps * n_kpm operator
//                        applies; the right choice when applies are cheap
//                        (orthogonal TB), whose matvecs undercut the
//                        spectral route's dot floor. Positivity oracle: at
//                        full moments every row is a diagonal Jackson
//                        density, non-negative bin by bin.
//   method "spectral" -- the segmented single-chain route
//                        (msd_spectral.hpp): resolution-plus-evolution
//                        cost, linear in the window, output grid free.
//   method "auto"     -- spectral wherever operator applies are expensive
//                        (the Solve and Sandwich forms) AND the apply-count
//                        estimate favours it (spectral_msd_cheaper,
//                        machine-independent: both routes' dominant cost
//                        there is applies of the same operator); stepwise
//                        otherwise. The estimate only ever picks stepwise
//                        in the sparse-output-sampling corner of very long
//                        windows -- everywhere measured the spectral route
//                        is parity-at-worst (doc/design_msd_spectral.md
//                        section 6). Note the two kernels are different
//                        unbiased estimators of one trace: a parameter
//                        sweep that must not switch estimators mid-sweep
//                        should pin the method.
//
// `n_kpm_compute` (0 = off) applies to both methods: compute that many
// moments and extend to n_kpm by linear prediction (moment_extrapolation.hpp).
// It is opt-in and stays off for a measured reason -- see the warning below.
inline void ComputeMsdSpectrum(
    const ObservableContext& context,
        int n_steps,
        double dt_fs,
        int n_kpm,
        std::vector<double>& msd_out,
        std::vector<double>& energy_out,
        std::vector<double>& time_out,
        std::string axis = "x",
        const std::string& method = "auto",
        int n_kpm_compute = 0
    ) {
        RSATB_PHASE("task/msd");
        util::InterruptGuard interrupt_guard;
        // MSD always uses the configured Gamma-point state. Both kernels run
        // on the commutator velocity, so the one capability the task needs
        // beyond H is the velocity operator; boundary conditions enter only
        // through V itself (a single R = 0 image IS the open-boundary
        // [H, X]).

        auto& ops = context.RequireOperators();
        if (!ops.has_bounds()) {
            throw std::runtime_error("Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
        }
        if (!ops.has_hamiltonian()) {
            throw std::runtime_error("compute_msd_spectrum requires a Hamiltonian-capable model/operator setup.");
        }
        if (method != "auto" && method != "stepwise" && method != "spectral") {
            throw std::runtime_error(
                "msd method must be 'auto', 'stepwise' or 'spectral', got '" + method + "'");
        }
        if (!ops.has_velocity()) {
            throw std::runtime_error(
                "compute_msd_spectrum runs on the commutator velocity, which this "
                "model cannot supply. An orthogonal model always has it (the bond "
                "moment of H); a non-orthogonal model needs the position/dipole "
                "integrals (doc/position_commutator.md section 7 -- the dipole "
                "term is not droppable).");
        }
        if (n_kpm_compute > 0 && n_kpm_compute < n_kpm) {
            int world_rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
            if (world_rank == 0 && util::Log::enabled(util::LogLevel::kSummary)) {
                std::cout << "msd: n_kpm_compute is set -- moment prediction is "
                             "UNSAFE on discrete/sparse spectra (measured 29-56% "
                             "negative grid points and ~24% D(E,t) bias on small "
                             "cells; doc/design_msd_spectral.md section 5.1). "
                             "Prefer full moments unless the spectrum is dense."
                          << std::endl;
            }
        }

        const size_t per_k_size = static_cast<size_t>(n_steps + 1) * static_cast<size_t>(n_kpm);
        std::vector<double> local_msd(per_k_size, 0.0);
        std::vector<double> local_energy;
        const int axis_idx = AxisToIndex(axis);
        const int gamma_k_idx = context.SelectGammaKPointIndex();
        const auto* gamma_state = ops.try_kpoint_state(gamma_k_idx);

        if (gamma_state != nullptr) {
            auto cheby = context.MakeChebyshev(*gamma_state);
            const auto& velocity_axis =
                SelectAxisData(ops.velocity_state(gamma_k_idx), axis_idx);

            bool use_spectral = false;
            if (method == "spectral") {
                use_spectral = true;
            } else if (method == "auto") {
                // The estimate is width-aware: the routes run their applies
                // at different SpMM widths (stepwise = the whole sample
                // block, spectral = its chunk cap), and per-apply cost is
                // not width-independent.
                const int msd_width =
                    context.samples->sample_multi_vec
                        ? context.samples->sample_multi_vec->num_vectors
                        : 1;
                use_spectral = cheby->form != ChebyOpForm::Orthogonal &&
                               rsatb::calc::spectral_msd_cheaper(*cheby, n_steps, dt_fs,
                                                                 n_kpm, n_kpm_compute,
                                                                 /*time_oversample=*/2,
                                                                 /*segment_scaled=*/0.0,
                                                                 msd_width);
            }

            auto run_msd_for_sample = [&](const auto& sample) {
                if (use_spectral) {
                    rsatb::calc::corr_msd_spectral(
                        *cheby,
                        velocity_axis.view(),
                        sample,
                        n_steps,
                        dt_fs,
                        n_kpm,
                        local_msd,
                        local_energy,
                        /*time_oversample=*/2,
                        /*block_substeps=*/0,
                        n_kpm_compute);
                    return;
                }
                rsatb::calc::corr_msd(
                    *cheby,
                    velocity_axis.view(),
                    sample,
                    n_steps,
                    dt_fs,
                    n_kpm,
                    local_msd,
                    local_energy,
                    n_kpm_compute);
            };

            // metric_density_moments uses <v|S T_n(S^-1 H)|v> in the Solve
            // form.  Its stochastic trace is physical only when
            // E[v v^H] is proportional to S^-1.  The setup-wide samples are
            // white (identity covariance), which is correct for the
            // orthogonal and Sandwich forms but would instead estimate
            // Tr[S T_n] here.  Colour the MSD samples through the same
            // certified S^-1/2 chain used by the real-space density/LDOS
            // estimators.  A wrong covariance changes the energy-resolved
            // amplitude while preserving an apparently perfect t^2 MSD --
            // exactly the kind of silent bias this branch prevents.
            if (cheby->form == ChebyOpForm::Solve) {
                auto* overlap = gamma_state->overlap.get();
                auto* isqrt = dynamic_cast<ISQRTMPreconditioner<ObservableScalar>*>(
                    gamma_state->preconditioner.get());
                if (overlap == nullptr || isqrt == nullptr) {
                    throw std::runtime_error(
                        "solve-form MSD needs S and its inverse-square-root factor "
                        "to construct metric-correct stochastic samples.");
                }
                MetricSampler<ObservableScalar> sampler(
                    *overlap, isqrt->factor(), MetricSamplerOptions{});
                if (context.samples->nsamples == 1) {
                    SampleVectors::Vector metric_sample(context.atomic_data->get_graph());
                    sampler.Sample(*context.samples->sample_vec, metric_sample);
                    run_msd_for_sample(metric_sample);
                } else {
                    SampleVectors::MultiVector metric_samples(
                        context.atomic_data->get_graph(), context.samples->nsamples);
                    sampler.Sample(*context.samples->sample_multi_vec, metric_samples);
                    run_msd_for_sample(metric_samples);
                }
            } else if (context.samples->nsamples == 1) {
                run_msd_for_sample(*context.samples->sample_vec);
            } else {
                run_msd_for_sample(*context.samples->sample_multi_vec);
            }
        }

        // MSD is evaluated at Gamma only, so exactly one sub-communicator
        // contributes and the rest hold zeros.
        msd_out = std::move(local_msd);
        context.GatherKPointResults(&msd_out);

        // The energy grid used to be summed across leaders, which gave the
        // right answer only because every non-Gamma rank left it zero-filled.
        // Broadcasting from the rank that actually computed it says what is
        // meant and does not depend on that coincidence.
        const bool has_energy = !local_energy.empty();
        energy_out.assign(static_cast<size_t>(n_kpm), 0.0);
        if (has_energy) {
            energy_out = local_energy;
        }
        context.BroadcastSharedGrid(&energy_out, has_energy);

        time_out.resize(static_cast<size_t>(n_steps + 1), 0.0);
        for (int step = 0; step <= n_steps; ++step) {
            time_out[static_cast<size_t>(step)] = dt_fs * static_cast<double>(step);
        }
    }

inline void ComputeQuantumMetric(
    const ObservableContext& context,
        int nt,
        int n_kpm,
        double temp,
        double mu,
        std::vector<double>& gxx_out,
        std::vector<double>& sigma_xx_out,
        std::vector<double>& omega_out,
        std::string axis = "abc",
        double omega_min_ev = 0.0
    ) {
        RSATB_PHASE("task/quantum_metric");
        util::InterruptGuard interrupt_guard;
        std::vector<double> ac_out;
        ComputeAc(context, nt, n_kpm, temp, mu, ac_out, omega_out, axis);

        auto& ops = context.RequireOperators();
        const int nk = ops.global_nk();
        const size_t n_omega = static_cast<size_t>(nt + 1);

        // S/m, S or S m by the axis (ConductivityToSi); the metric then comes
        // out per volume, per area or per length to match.
        const double sigma_au_to_si = ConductivityToSi(axis);
        constexpr double hbar_ev_s = 6.582119569e-16;
        constexpr double h_si = 6.62607015e-34;
        constexpr double e_si = 1.602176634e-19;

        sigma_xx_out.assign(static_cast<size_t>(nk) * n_omega, 0.0);
        gxx_out.assign(static_cast<size_t>(nk), 0.0);

        std::vector<double> omega_rad_s(n_omega, 0.0);
        std::vector<int> mask_indices;
        mask_indices.reserve(n_omega);
        for (size_t iw = 0; iw < n_omega; ++iw) {
            omega_rad_s[iw] = omega_out[iw] / hbar_ev_s;
            if (omega_out[iw] > std::max(omega_min_ev, 1e-12)) {
                mask_indices.push_back(static_cast<int>(iw));
            }
        }

        for (int k_idx = 0; k_idx < nk; ++k_idx) {
            const size_t k_offset_ac = static_cast<size_t>(k_idx) * n_omega * 6;
            const size_t k_offset_sigma = static_cast<size_t>(k_idx) * n_omega;
            for (size_t iw = 0; iw < n_omega; ++iw) {
                sigma_xx_out[k_offset_sigma + iw] = ac_out[k_offset_ac + iw * 6] * sigma_au_to_si;
            }

        }

        if (mask_indices.size() < 2) {
            return;
        }

        const double prefactor = h_si / (M_PI * e_si * e_si);
        for (int k_idx = 0; k_idx < nk; ++k_idx) {
            const size_t k_offset_sigma = static_cast<size_t>(k_idx) * n_omega;
            double integral = 0.0;
            for (size_t idx = 1; idx < mask_indices.size(); ++idx) {
                const int left = mask_indices[idx - 1];
                const int right = mask_indices[idx];
                const double w0 = omega_rad_s[static_cast<size_t>(left)];
                const double w1 = omega_rad_s[static_cast<size_t>(right)];
                if (w0 <= 0.0 || w1 <= 0.0) {
                    continue;
                }

                const double f0 = sigma_xx_out[k_offset_sigma + static_cast<size_t>(left)] / w0;
                const double f1 = sigma_xx_out[k_offset_sigma + static_cast<size_t>(right)] / w1;
                integral += 0.5 * (f0 + f1) * (w1 - w0);
            }
            gxx_out[static_cast<size_t>(k_idx)] = prefactor * integral;
        }
    }

// ---------------------------------------------------------------------------
// Occupation / band energy / Fermi level (trace-mode ACE-FD, occupation.hpp)
// ---------------------------------------------------------------------------

struct OccupationResult {
    // Stochastic trace estimates of g_s Tr[f(H)] and g_s Tr[H f(H)], averaged
    // over k-points: the electrons of the simulated cell, both spins counted,
    // and their band energy. A spin-degenerate basis has g_s = 2.
    double n_electrons = 0.0;
    double band_energy = 0.0;
    double mu = 0.0;
    int n_moments = 0;
    double indicator = 0.0;
    // The stopping indicator fired at every k-point -- a heuristic signal, not
    // an error bound. See FermiExpansionOptions::indicator_threshold.
    bool indicator_fired = true;
};

namespace detail {

// Scalar companion of ObservableContext::GatherKPointResults: reduce with
// `op` across sub-communicator leaders, then broadcast within each
// sub-communicator. Every rank of a sub-communicator holds identical local
// values (collective dots), so only leaders participate in the reduction.
inline void ReduceScalars(const ObservableContext& context, double* values,
                          int n, MPI_Op op) {
    if (context.master_comm != MPI_COMM_NULL) {
        std::vector<double> reduced(static_cast<size_t>(n), 0.0);
        MPI_Allreduce(values, reduced.data(), n, MPI_DOUBLE, op, context.master_comm);
        std::copy(reduced.begin(), reduced.end(), values);
    }
    if (context.sub_comm != MPI_COMM_NULL) {
        MPI_Bcast(values, n, MPI_DOUBLE, 0, context.sub_comm);
    }
}

// Computes the per-k trace moments for this rank's k-points, adaptively
// anchored at (temp, mu_anchor). Aggregates the adaptivity metadata.
inline std::vector<TraceMoments> LocalTraceMoments(
    const ObservableContext& context, double temp, double mu_anchor,
    const FermiExpansionOptions& opt, OccupationResult* meta) {
    auto& ops = context.RequireOperators();
    std::vector<TraceMoments> kmoms;
    for (const auto& kp : ops.local_kpoints()) {
        auto cheby = context.MakeChebyshev(ops.kpoint_state(kp.first));
        TraceMoments tm =
            (context.samples->nsamples == 1)
                ? adaptive_trace_moments(*cheby, *context.samples->sample_vec,
                                         temp, mu_anchor, opt)
                : adaptive_trace_moments(*cheby, *context.samples->sample_multi_vec,
                                         temp, mu_anchor, opt);
        if (meta) {
            meta->n_moments = std::max(meta->n_moments, tm.n_used);
            meta->indicator = std::max(meta->indicator, tm.indicator);
            meta->indicator_fired = meta->indicator_fired && tm.indicator_fired;
        }
        kmoms.push_back(std::move(tm));
    }
    return kmoms;
}

} // namespace detail

// Stochastic-trace electron count and band energy at one (mu, T).
//
// Requires spectral bounds and sample vectors (as ComputeDos). The degree is
// chosen adaptively per k-point; on extended systems it is set by the
// spectral regularity near mu and is essentially temperature independent.
inline OccupationResult ComputeOccupation(const ObservableContext& context,
                                          double mu, double temp,
                                          double indicator_threshold = 1e-4,
                                          int n_max = 1 << 16) {
    RSATB_PHASE("task/occupation");
    util::InterruptGuard interrupt_guard;
    auto& ops = context.RequireOperators();
    if (!ops.has_bounds()) {
        throw std::runtime_error(
            "Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
    }

    FermiExpansionOptions opt;
    opt.indicator_threshold = indicator_threshold;
    opt.n_max = n_max;

    OccupationResult res;
    res.mu = mu;
    const std::vector<TraceMoments> kmoms =
        detail::LocalTraceMoments(context, temp, mu, opt, &res);

    double sums[2] = {0.0, 0.0};
    for (const TraceMoments& tm : kmoms) {
        sums[0] += fermi_trace_sum(tm, temp, mu, KpmKernel::CosTaper, false);
        sums[1] += fermi_trace_sum(tm, temp, mu, KpmKernel::CosTaper, true);
    }
    detail::ReduceScalars(context, sums, 2, MPI_SUM);

    const double trace_scale = context.StatesInCell() / static_cast<double>(ops.global_nk());
    res.n_electrons = trace_scale * sums[0];
    res.band_energy = trace_scale * sums[1];

    double flags[2] = {res.indicator_fired ? 1.0 : 0.0, res.indicator};
    detail::ReduceScalars(context, &flags[0], 1, MPI_MIN);
    detail::ReduceScalars(context, &flags[1], 1, MPI_MAX);
    res.indicator_fired = flags[0] > 0.5;
    res.indicator = flags[1];
    double nmom = static_cast<double>(res.n_moments);
    detail::ReduceScalars(context, &nmom, 1, MPI_MAX);
    res.n_moments = static_cast<int>(nmom);
    return res;
}

// Finds mu such that the stochastic-trace electron count equals
// n_electrons_target at temperature temp, then returns occupation and band
// energy at that mu. One moment set is computed per k-point (anchored at
// mu_guess, default band center); the entire search happens in coefficient
// space at zero additional matvecs. Bracketing uses the monotone Jackson
// summation; the final value is refined with the tapered summation, and the
// convergence indicator is re-checked at the found mu.
inline OccupationResult ComputeFermiLevel(
    const ObservableContext& context, double n_electrons_target, double temp,
    double indicator_threshold = 1e-4, int n_max = 1 << 16,
    double mu_guess = std::numeric_limits<double>::quiet_NaN()) {
    RSATB_PHASE("task/fermi_level");
    util::InterruptGuard interrupt_guard;
    auto& ops = context.RequireOperators();
    if (!ops.has_bounds()) {
        throw std::runtime_error(
            "Spectral bound is not computed yet. Set it true during Setup stage for random state method support.");
    }

    const double anchor =
        std::isfinite(mu_guess) ? mu_guess : 0.5 * (ops.emin() + ops.emax());

    FermiExpansionOptions opt;
    opt.indicator_threshold = indicator_threshold;
    opt.n_max = n_max;

    OccupationResult res;
    const std::vector<TraceMoments> kmoms =
        detail::LocalTraceMoments(context, temp, anchor, opt, &res);

    const double trace_scale = context.StatesInCell() / static_cast<double>(ops.global_nk());
    auto trace_sum = [&](double mu_trial, KpmKernel kernel, bool energy_weighted) {
        double local = 0.0;
        for (const TraceMoments& tm : kmoms) {
            local += fermi_trace_sum(tm, temp, mu_trial, kernel, energy_weighted);
        }
        detail::ReduceScalars(context, &local, 1, MPI_SUM);
        return trace_scale * local;
    };

    // Monotone bracket, then tapered refinement inside a small window.
    const double lo = ops.emin() - 1.0;
    const double hi = ops.emax() + 1.0;
    const double mu_jackson = bisect_fermi_level(
        [&](double m) { return trace_sum(m, KpmKernel::Jackson, false); },
        lo, hi, n_electrons_target);

    const double kb = 8.617333262e-5;
    const double delta = std::max(10.0 * kb * std::max(temp, 0.0),
                                  (ops.emax() - ops.emin()) * 1e-6);
    double mu_star = mu_jackson;
    if (trace_sum(mu_jackson - delta, KpmKernel::CosTaper, false) < n_electrons_target &&
        trace_sum(mu_jackson + delta, KpmKernel::CosTaper, false) > n_electrons_target) {
        mu_star = bisect_fermi_level(
            [&](double m) { return trace_sum(m, KpmKernel::CosTaper, false); },
            mu_jackson - delta, mu_jackson + delta, n_electrons_target, 60);
    }

    res.mu = mu_star;
    res.n_electrons = trace_sum(mu_star, KpmKernel::CosTaper, false);
    res.band_energy = trace_sum(mu_star, KpmKernel::CosTaper, true);

    // Honesty: the adaptive anchor was mu_guess; re-check at the found mu.
    double ind = res.indicator;
    for (const TraceMoments& tm : kmoms) {
        ind = std::max(ind, fermi_trace_indicator(tm, temp, mu_star));
    }
    double flags[2] = {res.indicator_fired ? 1.0 : 0.0, ind};
    detail::ReduceScalars(context, &flags[0], 1, MPI_MIN);
    detail::ReduceScalars(context, &flags[1], 1, MPI_MAX);
    res.indicator = flags[1];
    res.indicator_fired = flags[0] > 0.5 && res.indicator < indicator_threshold;
    double nmom = static_cast<double>(res.n_moments);
    detail::ReduceScalars(context, &nmom, 1, MPI_MAX);
    res.n_moments = static_cast<int>(nmom);
    return res;
}

// ---------------------------------------------------------------------------
// Real-space LDOS map (calc/rs_ldos.hpp), wired to the operator set.

namespace detail {

/// The real part of a Gamma-sampled matrix, on the same graph.
///
/// The operator set is complex-typed for k-point generality, but the
/// real-space path is Gamma-only by the collocation's minimum-image guard --
/// so at its single admissible k-point the matrices are real up to rounding,
/// and the peel is a representation change, not an approximation. A genuine
/// imaginary part means the caller is not actually at Gamma, which is an
/// error, not something to truncate silently.
inline vbcsr::BlockSpMat<double> PeelGammaReal(vbcsr::BlockSpMat<std::complex<double>>& src,
                                               const std::string& what) {
    vbcsr::BlockSpMat<double> out(src.graph);
    const auto& row_ptr = src.row_ptr();
    const auto& col_ind = src.col_ind();
    const int n_rows = static_cast<int>(row_ptr.size()) - 1;
    double max_imag = 0.0;
    std::vector<double> buf;
    for (int i = 0; i < n_rows; ++i) {
        const int gr = src.graph->get_global_index(i);
        const int r = src.graph->block_sizes[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            const int lc = col_ind[k];
            const int gc = src.graph->get_global_index(lc);
            const int c = src.graph->block_sizes[lc];
            const std::complex<double>* blk = src.block_data(k);
            buf.resize(static_cast<size_t>(r) * c);
            for (size_t t = 0; t < buf.size(); ++t) {
                buf[t] = blk[t].real();
                max_imag = std::max(max_imag, std::abs(blk[t].imag()));
            }
            out.add_block(gr, gc, buf.data(), r, c, vbcsr::AssemblyMode::INSERT,
                          vbcsr::MatrixLayout::RowMajor);
        }
    }
    out.assemble();
    if (max_imag > 1e-9) {
        throw std::runtime_error(
            "The " + what + " has imaginary weight " + std::to_string(max_imag) +
            " at the sampled k-point; the real-space LDOS is Gamma-only.");
    }
    return out;
}

/// Everything a real-space grid task needs from the operator set: the Gamma
/// pencil peeled to real, the form, the factor, and the measured bounds.
/// Shared by the LDOS map and the electron density, which differ only in the
/// filter they hand the same estimator.
struct GammaPencil {
    vbcsr::BlockSpMat<double> H;
    std::unique_ptr<vbcsr::BlockSpMat<double>> s;   ///< solve form only
    std::unique_ptr<vbcsr::BlockSpMat<double>> zt;  ///< S^{-1/2} factor
    ChebyOpForm form = ChebyOpForm::Solve;
    double emin = 0.0, emax = 0.0;
};

inline GammaPencil PeelGammaPencil(const ObservableContext& context, const std::string& task) {
    auto& ops = context.RequireOperators();
    // The real-space path peels H to a real Gamma matrix and contracts real
    // coefficients against one spatial orbital per basis function. A spinor
    // H is complex and doubles every orbital; neither is implemented there.
    if (context.spin_components != 1) {
        throw std::runtime_error(
            task + " is implemented for a spin-degenerate basis only; this model is spinor "
            "(spin-orbit), whose Gamma H is complex and whose orbitals carry two spin components.");
    }
    if (!ops.has_bounds()) {
        throw std::runtime_error(
            "Spectral bound is not computed yet. Set it true during Setup stage for random "
            "state method support.");
    }
    if (ops.global_nk() != 1) {
        throw std::runtime_error(
            "The " + task + " is Gamma-only; run with a single k-point at Gamma "
            "(use a supercell instead of a k-mesh).");
    }
    const auto& kpoints = ops.local_kpoints();
    if (kpoints.empty()) {
        throw std::runtime_error("This rank holds no k-point state; cannot compute the " +
                                 task + ".");
    }
    for (double component : kpoints.front().second) {
        if (std::abs(component) > 1e-12) {
            throw std::runtime_error("The " + task + " is Gamma-only, but the k-point is "
                                     "not Gamma.");
        }
    }
    auto& state = ops.kpoint_state(kpoints.front().first);
    if (!ops.has_overlap()) {
        throw std::runtime_error(
            "The " + task + " needs a non-orthogonal model: an orthogonal tight-binding "
            "model has no real-space basis functions to collocate.");
    }
    if (!state.hamiltonian) {
        throw std::runtime_error("The Hamiltonian is not available at the Gamma point.");
    }

    GammaPencil out;
    out.H = PeelGammaReal(*state.hamiltonian, "Hamiltonian");
    out.form = state.form();
    out.emin = ops.emin();
    out.emax = ops.emax();

    // S is peeled for the solve form only. The sandwich form iterates Z H Z
    // and seeds with covariance I, so it never references S -- which is what
    // makes releasing S at setup harmless rather than a loss of capability.
    if (out.form == ChebyOpForm::Solve) {
        if (!state.overlap) {
            throw std::runtime_error(
                "The solve-form " + task + " needs the overlap, which is not "
                "materialized at this k-point.");
        }
        out.s = std::make_unique<vbcsr::BlockSpMat<double>>(
            PeelGammaReal(state.overlap->plain(), "overlap"));
    }

    // The S^{-1/2} factor: reuse the operator set's if it built one (its
    // quality only sets iteration counts, never the answer), else one fresh
    // isqrtm at defaults.
    if (auto* isqrt = dynamic_cast<ISQRTMPreconditioner<ObservableScalar>*>(
            state.preconditioner.get())) {
        out.zt = std::make_unique<vbcsr::BlockSpMat<double>>(
            PeelGammaReal(isqrt->factor().plain(), "S^{-1/2} factor"));
    } else if (out.s) {
        out.zt = std::make_unique<vbcsr::BlockSpMat<double>>(out.s->duplicate(true));
        inverse_sqrt(*out.s, out.zt.get(), InverseSqrtOptions{});
    } else {
        throw std::runtime_error(
            "The sandwich-form " + task + " needs the Z factor held by the overlap "
            "preconditioner, which is not present at this k-point.");
    }
    return out;
}

}  // namespace detail

/// The full-cell LDOS map, from the operator set's Gamma pencil.
///
/// Glue only -- the method lives in rs_ldos.hpp. This adapter peels the
/// complex Gamma matrices to real, reuses the operator set's S^{-1/2} factor
/// when one was built (falling back to a fresh isqrtm), and fills the
/// spectral bounds the operators already measured. Box ownership needs
/// nothing from here: the driver derives it from the atom partition.
///
/// Gamma-only, and it needs a non-orthogonal model: an orthogonal tight-binding
/// model has no real-space basis to evaluate. That question is
/// OperatorSet::has_overlap(), not whether S is still materialized -- the
/// sandwich form releases S and is perfectly able to produce a map.
inline RealSpaceLdosResult ComputeRealSpaceLdos(const ObservableContext& context,
                                                const std::vector<std::string>& orbital_files,
                                                RealSpaceLdosOptions options) {
    RSATB_PHASE("task/rs_ldos");
    detail::GammaPencil pencil = detail::PeelGammaPencil(context, "real-space LDOS");

    // Box ownership is settled inside the driver, from the atom partition
    // itself -- nothing here re-derives how the atoms were distributed.
    vbcsr::atomic::AtomicData& atomic_data = *context.atomic_data;
    MPI_Comm comm = atomic_data.comm;

    const OrbitalCollocation collocation(orbital_files, comm);
    options.emin = pencil.emin;
    options.emax = pencil.emax;
    return ComputeRealSpaceLdos(atomic_data, pencil.H, pencil.s.get(), *pencil.zt,
                                pencil.form, collocation, options, comm);
}

/// Quasi-eigenstate coefficients at every k-point (quasi_eigenstate.hpp), for
/// any model. The coefficients stay with the ranks that own the orbitals.
inline QuasiEigenstateResult ComputeQuasiEigenstates(const ObservableContext& context,
                                                     const QuasiEigenstateOptions& options) {
    RSATB_PHASE("task/quasi_eigenstate");
    util::InterruptGuard interrupt_guard;
    auto& ops = context.RequireOperators();
    if (!ops.has_bounds()) {
        throw std::runtime_error("Quasi-eigenstates need the energy window, which was not computed.");
    }
    if (options.energies.empty() || !(options.eta > 0.0) || options.n_samples < 1) {
        throw std::runtime_error(
            "Quasi-eigenstates need at least one energy, eta > 0 and n_samples >= 1.");
    }
    for (double energy : options.energies) {
        if (energy < ops.emin() || energy > ops.emax()) {
            throw std::runtime_error("Quasi-eigenstate energy " + std::to_string(energy) +
                                     " eV is outside the energy window [" +
                                     std::to_string(ops.emin()) + ", " +
                                     std::to_string(ops.emax()) + "] eV.");
        }
    }

    QuasiEigenstateResult result;
    result.n_energy = static_cast<int>(options.energies.size());
    result.n_sample = options.n_samples;
    const std::vector<int> source =
        LabelOwnedOrbitals(*context.atomic_data, context.atomic_data->comm, result);

    const auto& kpoints = ops.local_kpoints();
    const size_t per_k = static_cast<size_t>(result.n_energy) * result.n_sample;
    result.coefficients.resize(kpoints.size() * per_k * source.size());
    for (auto* values : {&result.energy_mean, &result.energy_spread, &result.dos}) {
        values->assign(ops.global_nk() * per_k, 0.0);
    }
    for (size_t i = 0; i < kpoints.size(); ++i) {
        const int k_idx = kpoints[i].first;
        result.k_index.push_back(k_idx);
        result.kpoint.insert(result.kpoint.end(), kpoints[i].second.begin(),
                             kpoints[i].second.end());
        auto& state = ops.kpoint_state(k_idx);
        auto* factor = dynamic_cast<ISQRTMPreconditioner<ObservableScalar>*>(
            state.preconditioner.get());
        auto cheby = context.MakeChebyshev(state);
        const size_t offset = static_cast<size_t>(k_idx) * per_k;
        result.filter_degree = ComputeQuasiEigenstates(
            *cheby, state.overlap.get(), factor ? &factor->factor() : nullptr,
            *context.atomic_data, options, source,
            result.coefficients.data() + i * per_k * source.size(),
            result.energy_mean.data() + offset, result.energy_spread.data() + offset,
            result.dos.data() + offset);
    }
    for (double& value : result.dos) value *= context.SpinDegeneracy();
    context.GatherKPointResults(&result.energy_mean);
    context.GatherKPointResults(&result.energy_spread);
    context.GatherKPointResults(&result.dos);
    return result;
}

/// The real-space electron density, from the same Gamma pencil. Glue only --
/// the method lives in rs_density.hpp; the same peel, factor reuse and bound
/// fill as the LDOS adapter, plus the fragment basis cache the density's
/// surrogate reuses across tasks of one setup.
inline RealSpaceDensityResult ComputeRealSpaceDensity(const ObservableContext& context,
                                                      const std::vector<std::string>& orbital_files,
                                                      RealSpaceDensityOptions options) {
    RSATB_PHASE("task/density");
    detail::GammaPencil pencil = detail::PeelGammaPencil(context, "real-space density");

    vbcsr::atomic::AtomicData& atomic_data = *context.atomic_data;
    MPI_Comm comm = atomic_data.comm;

    const OrbitalCollocation collocation(orbital_files, comm);
    options.emin = pencil.emin;
    options.emax = pencil.emax;
    return ComputeRealSpaceDensity(atomic_data, pencil.H, pencil.s.get(), *pencil.zt,
                                   pencil.form, collocation, options, comm,
                                   context.fragment_cache);
}

}  // namespace calc
}  // namespace rsatb

#endif  // RSATB_CALC_OBSERVABLES_HPP
