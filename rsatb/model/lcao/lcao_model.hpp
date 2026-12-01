#ifndef RSATB_MODEL_LCAO_MODEL_HPP
#define RSATB_MODEL_LCAO_MODEL_HPP

// LCAO model: a precomputed Hamiltonian plus numerical atomic orbitals.
//
// The Hamiltonian arrives as a format-tagged file. Everything else -- the
// overlap, the position operator, and (given pseudopotentials) the velocity --
// is computed from the orbital basis through op2c. The overlap can also come
// from a file: a model trained on H and S predicts both, and that H belongs
// with that S.
//
// An LCAO basis is non-orthogonal by construction, so the orbital files are
// required rather than optional. Previously they were inferred from whether
// `orb_names` and `orb_dir` happened to be non-empty, which meant omitting them
// produced a silently orthogonal calculation on top of an LCAO Hamiltonian.
//
// The basis itself is read from those same orbital files, so a caller never
// supplies orbital counts or cutoff radii.

#include "utils/profile.hpp"
#include "op2c_engine.hpp"

#include "../model.hpp"
#include "../../operator/nonorthogonal_velocity.hpp"
#include "../hamiltonian_images.hpp"
#include "../../io/hamiltonian_file.hpp"
#include "../../io/hamiltonian_readers.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsatb {
namespace model {

/// Numerical atomic orbital files, one per atom type in ascending-Z order.
struct OrbitalFiles {
    std::vector<std::string> names;
    std::string dir;

    bool empty() const { return names.empty(); }
};

/// Pseudopotential files, one per atom type in the same order as OrbitalFiles.
struct PseudopotentialFiles {
    std::vector<std::string> names;
    std::string dir;

    bool empty() const { return names.empty(); }
};

struct LcaoConfig {
    io::HamiltonianFile hamiltonian;
    io::HamiltonianFile overlap;              // optional: S(R) instead of op2c's
    OrbitalFiles orbitals;                    // required: LCAO is non-orthogonal
    PseudopotentialFiles pseudopotentials;    // optional: enables velocity
    SpinSpec spin;
    std::string log_file = "op2c.log";
};

class LcaoModel : public Model {
public:
    /// Builds an LCAO model and derives its basis from the orbital files.
    ///
    /// Args:
    ///   config: Hamiltonian file, orbital files, and optional pseudopotentials.
    ///   comm: Communicator op2c uses to load and tabulate the basis.
    /// Returns:
    ///   A ready model whose basis() reports the orbital counts and cutoff
    ///   radii read from the orbital files.
    /// Throws:
    ///   std::runtime_error if the Hamiltonian file or orbital files are
    ///   missing, or if the pseudopotential count disagrees with the orbital
    ///   count.
    static std::unique_ptr<LcaoModel> Create(LcaoConfig config, MPI_Comm comm) {
        if (config.hamiltonian.empty()) {
            throw std::runtime_error(
                "LCAO setup requires a Hamiltonian file. Set model.hamiltonian.path.");
        }
        if (config.orbitals.empty()) {
            throw std::runtime_error(
                "LCAO setup requires orbital files: an LCAO basis is non-orthogonal, so the "
                "overlap cannot be omitted. Set model.orbitals.names, or use an SKTB/DFTB "
                "model if you intended an orthogonal calculation.");
        }
        if (!config.pseudopotentials.empty() &&
            config.pseudopotentials.names.size() != config.orbitals.names.size()) {
            throw std::runtime_error(
                "LCAO setup expects one pseudopotential file per orbital file (" +
                std::to_string(config.orbitals.names.size()) + " orbital files, " +
                std::to_string(config.pseudopotentials.names.size()) + " pseudopotential files).");
        }
        if (!config.overlap.empty() &&
            config.overlap.format != io::HamiltonianFormat::kDeeptbHdf5) {
            throw std::runtime_error(
                "An LCAO overlap file must be in the 'deeptb' format, not '" +
                io::ToString(config.overlap.format) + "'.");
        }

        auto model = std::unique_ptr<LcaoModel>(new LcaoModel(std::move(config), comm));
        model->InitializeIntegrals();
        model->DeriveBasis();
        model->basis_.Validate("LCAO");
        return model;
    }

    std::string name() const override { return "LCAO"; }

    const BasisSpec& basis() const override { return basis_; }

    const SpinSpec& spin() const override { return config_.spin; }

    /// Everything from op2c, except H which is read from the file.
    ///
    /// The basis is non-orthogonal by definition, so the generic route is not
    /// available for any of them: with an overlap neither v nor r is diagonal
    /// in the working basis. Velocity additionally needs the pseudopotential
    /// projectors, so without `.upf` files it is honestly unavailable rather
    /// than silently wrong.
    /// The velocity the operator set serves is the section-4 commutator
    /// (kGeneric), built from the images plus this model's dipole matrices --
    /// available unconditionally, since the position integrals need no
    /// pseudopotentials. BuildVelocity below (op2c's explicit gradient +
    /// projector integrals) remains callable on the model as a cross-check
    /// operator; it is deliberately NOT what production propagates
    /// (doc/position_commutator.md section 7).
    OperatorSources operator_sources() const override {
        return OperatorSources{
            /*hamiltonian=*/OperatorSource::kModel,
            /*overlap=*/OperatorSource::kModel,
            /*velocity=*/OperatorSource::kGeneric,
            /*position=*/OperatorSource::kModel,
        };
    }

    HamiltonianImages BuildHamiltonianImages(AtomicData& atomic_data) const override {
        RSATB_PHASE("setup/hamiltonian_read");
        io::FileBasisLayout layout;
        layout.spin_components = config_.spin.Components();
        if (io::NeedsBasisLayout(config_.hamiltonian.format)) {
            layout = FileLayout(atomic_data);
        }
        auto reader = io::OpenHamiltonianFile(config_.hamiltonian, layout, atomic_data.comm);
        return BuildHamiltonianImagesFromFile(atomic_data, *reader);
    }

    std::unique_ptr<ImageContainer> BuildOverlapImages(AtomicData& atomic_data) const override {
        if (!config_.overlap.empty()) {
            RSATB_PHASE("setup/overlap_read");
            auto reader = io::OpenHamiltonianFile(config_.overlap);
            return BuildOverlapImagesFromFile(atomic_data, *reader, config_.spin.Components());
        }
        RSATB_PHASE("setup/overlap_build");
        return integrals_->build_overlap(atomic_data);
    }

    std::unique_ptr<VelocityTriplet> BuildVelocity(
        AtomicData& atomic_data,
        const KPoint& kpoint
    ) const override {
        RequireThreeComponentKPoint(kpoint, "LCAO velocity construction");
        if (!has_velocity_) {
            throw std::runtime_error(
                "LCAO velocity requires pseudopotential files with beta projectors. "
                "Set model.pseudopotentials.names.");
        }

        vbcsr::DistGraph* graph = integrals_->velocity_graph(atomic_data);
        auto triplet = std::make_unique<VelocityTriplet>();
        triplet->x.matrix = std::make_unique<VelocityTriplet::Matrix>(graph);
        triplet->y.matrix = std::make_unique<VelocityTriplet::Matrix>(graph);
        triplet->z.matrix = std::make_unique<VelocityTriplet::Matrix>(graph);

        integrals_->build_overlap_velocity(
            triplet->x.matrix.get(), triplet->y.matrix.get(), triplet->z.matrix.get(),
            atomic_data, kpoint[0], kpoint[1], kpoint[2]);
        return triplet;
    }

    std::unique_ptr<PositionTriplet> BuildPosition(
        AtomicData& atomic_data,
        const KPoint& kpoint
    ) const override {
        RequireThreeComponentKPoint(kpoint, "LCAO position construction");

        auto triplet = std::make_unique<PositionTriplet>();
        triplet->x.matrix = std::make_unique<PositionTriplet::Matrix>(atomic_data.get_graph());
        triplet->y.matrix = std::make_unique<PositionTriplet::Matrix>(atomic_data.get_graph());
        triplet->z.matrix = std::make_unique<PositionTriplet::Matrix>(atomic_data.get_graph());

        integrals_->build_position(
            triplet->x.matrix.get(), triplet->y.matrix.get(), triplet->z.matrix.get(),
            atomic_data, kpoint[0], kpoint[1], kpoint[2]);
        if (!config_.overlap.empty()) {
            RebaseOnFileOverlap(atomic_data, kpoint, *triplet);
        }
        return triplet;
    }

    /// Returns the .orb files, resolved against the configured directory.
    ///
    /// These are the radials the real-space contraction evaluates, and they
    /// are the same files op2c built H and S from -- so the per-atom orbital
    /// ordering agrees with the matrix blocks by construction.
    std::vector<std::string> RealSpaceOrbitalFiles() const override {
        std::vector<std::string> paths;
        paths.reserve(config_.orbitals.names.size());
        for (const auto& name : config_.orbitals.names) {
            paths.push_back(lcao::Op2cEngine::join_path(config_.orbitals.dir, name));
        }
        return paths;
    }

private:
    LcaoModel(LcaoConfig config, MPI_Comm comm)
        : config_(std::move(config)), comm_(comm) {}

    /// Makes op2c's position consistent with an overlap read from a file.
    ///
    /// op2c's dipole is X0 = d + (R + r_j) S_orb: the orbitals' own intra-atomic
    /// dipole d, which decays with the bond, plus where each orbital sits times its
    /// overlap. The velocity removes the second part with the model's overlap,
    /// delta = X0 - (R + r_j) S, which leaves d exactly when S is op2c's. A
    /// predicted or DFT-written S is not, and then delta keeps (R + r_j)(S_orb -
    /// S), an absolute coordinate that grows with the distance from the origin:
    /// translating displaced GaAs by 13.7 cells moved the velocity by 1.8e-3 with
    /// S as ABACUS wrote it, and by 35 with S off by 2e-3. So the second part is
    /// rebuilt from the overlap actually used, X = X0 + (R + r_j)(S_file - S_orb):
    /// delta becomes d, and xbar = d + (R + r_j - r_i) S_file holds only
    /// displacements.
    ///
    /// Both overlaps are built once, at the first k-point, and kept: two
    /// containers the size of S.
    void RebaseOnFileOverlap(AtomicData& atomic_data, const KPoint& kpoint,
                             PositionTriplet& position) const {
        RSATB_PHASE("setup/position_rebase");
        if (overlap_owner_ != &atomic_data) {
            auto reader = io::OpenHamiltonianFile(config_.overlap);
            file_overlap_ = BuildOverlapImagesFromFile(atomic_data, *reader, config_.spin.Components());
            orbital_overlap_ = integrals_->build_overlap(atomic_data);
            overlap_owner_ = &atomic_data;
        }
        using Matrix = op::VelocityTriplet::Matrix;
        using Scalar = op::VelocityTriplet::Scalar;
        vbcsr::DistGraph* graph = atomic_data.get_graph();
        std::unique_ptr<Matrix> file_store[3], orbital_store[3];
        Matrix* file_moment[3];
        Matrix* orbital_moment[3];
        for (int a = 0; a < 3; ++a) {
            file_store[a] = std::make_unique<Matrix>(graph);
            orbital_store[a] = std::make_unique<Matrix>(graph);
            file_moment[a] = file_store[a].get();
            orbital_moment[a] = orbital_store[a].get();
        }
        op::AccumulateBondMoment(atomic_data, *file_overlap_, kpoint, Scalar(1.0, 0.0),
                                 op::MomentWeight::kKetPosition, file_moment);
        op::AccumulateBondMoment(atomic_data, *orbital_overlap_, kpoint, Scalar(1.0, 0.0),
                                 op::MomentWeight::kKetPosition, orbital_moment);
        op::PositionAxisData* axes[3] = {&position.x, &position.y, &position.z};
        for (int a = 0; a < 3; ++a) {
            auto rebased = std::make_unique<Matrix>(graph);
            op::detail::AddScaledRows(atomic_data, *rebased, *axes[a]->matrix, false, a, Scalar(1.0, 0.0));
            op::detail::AddScaledRows(atomic_data, *rebased, *file_moment[a], false, a, Scalar(1.0, 0.0));
            op::detail::AddScaledRows(atomic_data, *rebased, *orbital_moment[a], false, a, Scalar(-1.0, 0.0));
            rebased->assemble();
            axes[a]->matrix = std::move(rebased);
        }
    }

    // op2c tabulation is expensive, so it happens once here and is reused for
    // every k-point. The previous code rebuilt the two-center tables on every
    // velocity and position call.
    void InitializeIntegrals() {
        integrals_ = std::make_shared<lcao::Op2cEngine>(comm_);
        integrals_->init(
            config_.orbitals.names.size(),
            config_.spin.Channels(),
            config_.spin.HasSpinOrbit(),
            config_.orbitals.dir,
            config_.orbitals.names,
            config_.pseudopotentials.dir,
            config_.pseudopotentials.names,
            config_.log_file);

        integrals_->set_spin_components(config_.spin.Components());
        has_velocity_ = !config_.pseudopotentials.empty() && integrals_->has_beta_projectors();
    }

    /// Reads species, orbital counts, and cutoff radii out of the orbital files.
    void DeriveBasis() {
        const auto* orbitals = integrals_->orbital_radials();
        if (orbitals == nullptr) {
            throw std::runtime_error("LCAO setup could not load the orbital basis from op2c.");
        }

        const int n_type = static_cast<int>(config_.orbitals.names.size());
        const int spin_components = config_.spin.Components();

        basis_.type_symbols.clear();
        basis_.type_norb.clear();
        basis_.cutoff_radius.clear();
        basis_.type_symbols.reserve(n_type);
        basis_.type_norb.reserve(n_type);
        basis_.cutoff_radius.reserve(n_type);

        for (int type = 0; type < n_type; ++type) {
            basis_.type_symbols.push_back(vbcsr::atomic::CanonicalSymbol(orbitals->symbol(type)));

            int norb = 0;
            for (int l = 0; l <= orbitals->lmax(type); ++l) {
                norb += (2 * l + 1) * orbitals->nzeta(type, l);
            }
            basis_.type_norb.push_back(norb * spin_components);

            // op2c radial grids are in Bohr; AtomicData works in Angstrom.
            basis_.cutoff_radius.push_back(
                orbitals->rcut_max(type) * lcao::kAngstromPerBohr);
        }
    }

    /// The basis over the Hamiltonian file's atoms, shell by shell.
    ///
    /// The shells come from the same orbital files the overlap is built from,
    /// so a file written in another orbital convention (ABACUS's) is converted
    /// against exactly the basis op2c uses.
    io::FileBasisLayout FileLayout(AtomicData& atomic_data) const {
        const auto* orbitals = integrals_->orbital_radials();
        io::FileBasisLayout layout;
        for (size_t type = 0; type < basis_.n_type(); ++type) {
            std::vector<int> shells;
            const int itype = static_cast<int>(type);
            for (int l = 0; l <= orbitals->lmax(itype); ++l) {
                shells.insert(shells.end(), orbitals->nzeta(itype, l), l);
            }
            layout.type_shells.push_back(std::move(shells));
            layout.type_atomic_number.push_back(
                vbcsr::atomic::AtomicNumber(basis_.type_symbols[type]));
        }
        layout.atom_type = FileAtomTypes(atomic_data);
        layout.spin_components = config_.spin.Components();
        return layout;
    }

    LcaoConfig config_;
    MPI_Comm comm_ = MPI_COMM_WORLD;
    // The two overlaps RebaseOnFileOverlap compares, for the graph they were built on.
    mutable const AtomicData* overlap_owner_ = nullptr;
    mutable std::unique_ptr<ImageContainer> file_overlap_;
    mutable std::unique_ptr<ImageContainer> orbital_overlap_;
    std::shared_ptr<lcao::Op2cEngine> integrals_;
    BasisSpec basis_;
    bool has_velocity_ = false;
};

}  // namespace model
}  // namespace rsatb

#endif  // RSATB_MODEL_LCAO_MODEL_HPP
