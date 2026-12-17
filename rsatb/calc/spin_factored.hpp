#ifndef RSATB_CALC_SPIN_FACTORED_HPP
#define RSATB_CALC_SPIN_FACTORED_HPP

// A matrix that may be stored at spatial size: M = M_sp (x) I_c.
//
// In a spinor basis (c = 2) the overlap is exactly S_sp (x) I2, and so is its
// inverse square root, Z_sp (x) I2: neither couples the spins. Storing and solving
// them at spinor size doubles every block -- four times the memory, eight times
// the dense work of the S^-1/2 seed, measured 3-4x and 6x on GaAs -- for nothing.
// This class holds the spatial matrix and applies M_sp (x) I_c to spinor vectors,
// so every caller keeps the BlockSpMat surface it already uses (mult,
// mult_optimized, mult_dense and their adjoints, `graph`) and never learns which
// way the matrix is stored. With c = 1 it is the matrix itself.
//
// The reduction rests on how rsatb lays out a spinor basis: orbital o and spin s
// of an atom at index 2 o + s inside its block, blocks in the graph's order. An
// owned spinor entry is therefore at 2 r + s, with r the spatial row, and
//   - a spinor DistVector is a spatial 2-column DistMultiVector, column s;
//   - a spinor DistMultiVector with stride ld is, in the same memory, a spatial
//     one with stride 2 ld: entry (2 r + s, c) sits at r (2 ld) + s ld + c.
// Multivectors are applied in place: their buffers are handed to spatial views
// and back, with nothing copied (the padding lanes, zero in the spinor vector,
// are zero lanes of the view, and stay zero). A single DistVector has no padded
// rows, so it is copied into a cached two-column view -- O(N), once per apply.

#include "vbcsr/core/block_csr.hpp"
#include "vbcsr/core/dist_graph.hpp"
#include "vbcsr/core/dist_multivector.hpp"
#include "vbcsr/core/dist_vector.hpp"

#include <array>
#include <cmath>
#include <mpi.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rsatb {
namespace calc {

template <typename T>
class SpinFactoredMatrix {
public:
    using Matrix = vbcsr::BlockSpMat<T>;
    using Vector = vbcsr::DistVector<T>;
    using MultiVector = vbcsr::DistMultiVector<T>;

    /// The basis this matrix acts on: the spinor graph when it is reduced.
    vbcsr::DistGraph* graph = nullptr;

    /// Takes a matrix to apply as it is.
    static SpinFactoredMatrix Owning(std::unique_ptr<Matrix> matrix) {
        SpinFactoredMatrix out;
        out.graph = matrix->graph;
        out.owned_ = std::move(matrix);
        out.stored_ = out.owned_.get();
        return out;
    }

    /// Applies a matrix owned elsewhere, which must outlive this.
    static SpinFactoredMatrix Borrowing(Matrix& matrix) {
        SpinFactoredMatrix out;
        out.graph = matrix.graph;
        out.stored_ = &matrix;
        return out;
    }

    /// Stores a spin-diagonal spinor matrix M_sp (x) I2 at spatial size.
    ///
    /// Args:
    ///   spinor: A matrix on a spinor graph, every block of which is
    ///     [M_sp]_ab at (2a + s, 2b + s) and zero between spins.
    /// Throws:
    ///   std::runtime_error naming the block if the matrix couples the spins or
    ///   its two spin copies differ: then it is not S_sp (x) I2, and storing it
    ///   reduced would change it.
    static SpinFactoredMatrix FromSpinDiagonal(const Matrix& spinor) {
        SpinFactoredMatrix out;
        out.graph = spinor.graph;
        out.components_ = 2;
        out.reduced_graph_ = ReducedGraph(*spinor.graph);
        out.owned_ = std::make_unique<Matrix>(out.reduced_graph_.get());
        out.stored_ = out.owned_.get();
        out.Reduce(spinor);
        return out;
    }

    /// A matrix stored the same way as this one -- same basis, same spatial
    /// graph -- from its stored part: S^-1/2 computed from this S, say.
    SpinFactoredMatrix Derived(std::unique_ptr<Matrix> stored) const {
        SpinFactoredMatrix out;
        out.graph = graph;
        out.components_ = components_;
        out.reduced_graph_ = reduced_graph_;
        out.owned_ = std::move(stored);
        out.stored_ = out.owned_.get();
        return out;
    }

    SpinFactoredMatrix(SpinFactoredMatrix&&) noexcept = default;
    SpinFactoredMatrix& operator=(SpinFactoredMatrix&&) noexcept = default;
    SpinFactoredMatrix(const SpinFactoredMatrix&) = delete;
    SpinFactoredMatrix& operator=(const SpinFactoredMatrix&) = delete;

    /// 1, or 2 when stored at spatial size.
    int spin_components() const { return components_; }

    /// What is stored: the spatial matrix when reduced, else the matrix. For the
    /// algorithms that work on it directly (the S^-1/2 iteration); a block norm
    /// of it is 1/sqrt(spin_components()) times that of the full matrix.
    Matrix& stored() { return *stored_; }
    const Matrix& stored() const { return *stored_; }

    /// The matrix itself, for a caller that needs an explicit, unreduced one.
    ///
    /// Throws:
    ///   std::runtime_error when the matrix is stored reduced; such a caller
    ///   asks for Expanded() instead, and pays for it.
    Matrix& plain() {
        if (components_ != 1) {
            throw std::runtime_error(
                "This matrix is stored at spatial size for a spinor basis; this "
                "operation needs it explicitly and does not support a spinor basis.");
        }
        return *stored_;
    }

    /// The full matrix on `graph`, built explicitly: M_sp (x) I2 when reduced.
    /// Four times the storage of the reduced form; for small consumers only (a
    /// dense fallback, a dump).
    Matrix Expanded() const {
        if (components_ == 1) return stored_->duplicate(true);
        Matrix out(graph);
        const vbcsr::DistGraph& small = *reduced_graph_;
        const int n_owned = static_cast<int>(small.owned_global_indices.size());
        const auto& row_ptr = stored_->row_ptr();
        const auto& col_ind = stored_->col_ind();
        std::vector<T> block;
        for (int row = 0; row < n_owned; ++row) {
            const int n = small.block_sizes[row];
            for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
                const int col = col_ind[k];
                const int m = small.block_sizes[col];
                const T* data = stored_->block_data(k);
                if (data == nullptr) continue;
                block.assign(static_cast<size_t>(4) * n * m, T(0));
                for (int a = 0; a < n; ++a) {
                    for (int b = 0; b < m; ++b) {
                        const T value = data[static_cast<size_t>(a) * m + b];
                        for (int s = 0; s < 2; ++s) {
                            block[static_cast<size_t>(2 * a + s) * (2 * m) + 2 * b + s] = value;
                        }
                    }
                }
                out.update_local_block(row, LocalIn(*graph, small.get_global_index(col)), block.data(),
                                       2 * n, 2 * m, vbcsr::AssemblyMode::ADD,
                                       vbcsr::kCanonicalBlockLayout);
            }
        }
        out.assemble();
        return out;
    }

    /// The full matrix on `graph` for a caller that needs one explicitly: the
    /// stored matrix itself when it is not reduced -- nothing is copied -- and
    /// otherwise Expanded(), kept in `holder`, which must outlive the result.
    Matrix& Explicit(std::unique_ptr<Matrix>& holder) {
        if (components_ == 1) return *stored_;
        holder = std::make_unique<Matrix>(Expanded());
        return *holder;
    }

    void mult(Vector& x, Vector& y) {
        if (components_ == 1) return stored_->mult(x, y);
        ApplyToVector(x, y, false);
    }

    void mult_optimized(Vector& x, Vector& y) {
        if (components_ == 1) return stored_->mult_optimized(x, y);
        ApplyToVector(x, y, false);
    }

    void mult_adjoint(Vector& x, Vector& y) {
        if (components_ == 1) return stored_->mult_adjoint(x, y);
        ApplyToVector(x, y, true);
    }

    void mult_dense(MultiVector& X, MultiVector& Y) {
        if (components_ == 1) return stored_->mult_dense(X, Y);
        ApplyInPlace(X, Y, false);
    }

    void mult_dense_adjoint(MultiVector& X, MultiVector& Y) {
        if (components_ == 1) return stored_->mult_dense_adjoint(X, Y);
        ApplyInPlace(X, Y, true);
    }

private:
    SpinFactoredMatrix() = default;

    /// The spinor graph's atoms, partition and adjacency, with half-size blocks.
    static std::shared_ptr<vbcsr::DistGraph> ReducedGraph(const vbcsr::DistGraph& spinor) {
        const int n_owned = static_cast<int>(spinor.owned_global_indices.size());
        std::vector<int> sizes(static_cast<size_t>(n_owned));
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n_owned));
        std::vector<int> row_ptr, col_ind;
        spinor.get_matrix_structure(row_ptr, col_ind);
        for (int row = 0; row < n_owned; ++row) {
            if (spinor.block_sizes[row] % 2 != 0) {
                throw std::runtime_error("A spinor block has an odd number of orbitals.");
            }
            sizes[static_cast<size_t>(row)] = spinor.block_sizes[row] / 2;
            for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
                adjacency[static_cast<size_t>(row)].push_back(spinor.get_global_index(col_ind[k]));
            }
        }
        auto reduced = std::make_shared<vbcsr::DistGraph>(spinor.comm);
        reduced->construct_distributed(spinor.owned_global_indices, sizes, adjacency);
        return reduced;
    }

    static int LocalIn(const vbcsr::DistGraph& graph, int global_block) {
        auto it = graph.global_to_local.find(global_block);
        if (it == graph.global_to_local.end()) {
            throw std::runtime_error("A block column of the reduced matrix is not in the full graph.");
        }
        return it->second;
    }

    void Reduce(const Matrix& spinor) {
        const vbcsr::DistGraph& full = *spinor.graph;
        const int n_owned = static_cast<int>(full.owned_global_indices.size());
        const auto& row_ptr = spinor.row_ptr();
        const auto& col_ind = spinor.col_ind();
        std::vector<T> block;
        // Every rank checks its own rows, and all of them agree on the verdict
        // before any throws: one rank throwing alone would leave the others in
        // the collective assemble() below.
        double worst = 0.0;
        std::array<int, 2> worst_block{{-1, -1}};
        for (int row = 0; row < n_owned; ++row) {
            const int n = full.block_sizes[row] / 2;
            for (int k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
                const int col = col_ind[k];
                const int m = full.block_sizes[col] / 2;
                const T* data = spinor.block_data(k);
                if (data == nullptr) continue;
                block.assign(static_cast<size_t>(n) * m, T(0));
                double scale = 0.0, mismatch = 0.0;
                for (int i = 0; i < 2 * n; ++i) {
                    for (int j = 0; j < 2 * m; ++j) {
                        const T value = data[static_cast<size_t>(i) * (2 * m) + j];
                        scale = std::max(scale, static_cast<double>(std::abs(value)));
                        if (i % 2 != j % 2) {
                            mismatch = std::max(mismatch, static_cast<double>(std::abs(value)));
                        } else if (i % 2 == 0) {
                            block[static_cast<size_t>(i / 2) * m + j / 2] = value;
                        } else {
                            const T up = data[static_cast<size_t>(i - 1) * (2 * m) + j - 1];
                            mismatch = std::max(mismatch, static_cast<double>(std::abs(value - up)));
                        }
                    }
                }
                const double relative = mismatch / std::max(scale, 1e-300);
                if (relative > worst) {
                    worst = relative;
                    worst_block = {full.get_global_index(row), full.get_global_index(col)};
                }
                stored_->update_local_block(row, LocalIn(*reduced_graph_, full.get_global_index(col)),
                                            block.data(), n, m, vbcsr::AssemblyMode::ADD,
                                            vbcsr::kCanonicalBlockLayout);
            }
        }
        struct { double value; int rank; } local{worst, full.rank}, global{0.0, 0};
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, full.comm);
        if (global.value > 1e-12) {
            MPI_Bcast(worst_block.data(), 2, MPI_INT, global.rank, full.comm);
            throw std::runtime_error(
                "The overlap is not spin-diagonal in block (" + std::to_string(worst_block[0]) +
                ", " + std::to_string(worst_block[1]) + "): it differs from S (x) I2 by " +
                std::to_string(global.value) + " of its largest entry.");
        }
        stored_->assemble();
    }

    /// Lends a spinor multivector's buffer to a spatial view of it, and takes it
    /// back on destruction -- also when the apply throws.
    class Loan {
    public:
        Loan(MultiVector& spinor, vbcsr::DistGraph* reduced) : spinor_(spinor) {
            auto buffer = spinor.release_buffer();
            try {
                // The adopting constructor moves the buffer only once its checks pass.
                view_ = std::make_unique<MultiVector>(reduced, 2 * spinor.ld, 2 * spinor.ld,
                                                      std::move(buffer));
            } catch (...) {
                spinor.data = std::move(buffer);
                throw;
            }
        }
        ~Loan() { spinor_.data = view_->release_buffer(); }
        Loan(const Loan&) = delete;
        Loan& operator=(const Loan&) = delete;
        MultiVector& view() { return *view_; }

    private:
        MultiVector& spinor_;
        std::unique_ptr<MultiVector> view_;
    };

    void ApplyInPlace(MultiVector& X, MultiVector& Y, bool adjoint) {
        if (X.graph != graph || Y.graph != graph || X.ld != Y.ld || &X == &Y) {
            throw std::runtime_error(
                "A reduced spinor matrix applies to two distinct multivectors of its "
                "own graph and of the same width.");
        }
        Loan x(X, reduced_graph_.get());
        Loan y(Y, reduced_graph_.get());
        if (adjoint) {
            stored_->mult_dense_adjoint(x.view(), y.view());
        } else {
            stored_->mult_dense(x.view(), y.view());
        }
    }

    void ApplyToVector(Vector& x, Vector& y, bool adjoint) {
        if (!x_scratch_) {
            x_scratch_ = std::make_unique<MultiVector>(reduced_graph_.get(), 2);
            y_scratch_ = std::make_unique<MultiVector>(reduced_graph_.get(), 2);
        }
        const int rows = reduced_graph_->owned_scalar_rows();
        if (x.graph != graph || y.graph != graph || x.size() != 2 * rows || &x == &y) {
            throw std::runtime_error(
                "A reduced spinor matrix applies to two distinct vectors of its own graph.");
        }
        const T* in = x.local_data();
        for (int r = 0; r < rows; ++r) {
            T* row = x_scratch_->row_data(r);
            row[0] = in[2 * r];
            row[1] = in[2 * r + 1];
        }
        if (adjoint) {
            stored_->mult_dense_adjoint(*x_scratch_, *y_scratch_);
        } else {
            stored_->mult_dense(*x_scratch_, *y_scratch_);
        }
        T* out = y.local_data();
        for (int r = 0; r < rows; ++r) {
            const T* row = y_scratch_->row_data(r);
            out[2 * r] = row[0];
            out[2 * r + 1] = row[1];
        }
    }

    // Declared before the matrix that points at it, so it is destroyed after.
    std::shared_ptr<vbcsr::DistGraph> reduced_graph_;
    std::unique_ptr<Matrix> owned_;
    Matrix* stored_ = nullptr;
    int components_ = 1;
    std::unique_ptr<MultiVector> x_scratch_, y_scratch_;
};

}  // namespace calc
}  // namespace rsatb

#endif  // RSATB_CALC_SPIN_FACTORED_HPP
