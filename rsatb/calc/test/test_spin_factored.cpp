// SpinFactoredMatrix against the explicit spinor matrix it stands for.
//
// A random complex spatial matrix M_sp on a random block graph is written out as
// the spinor matrix M_sp (x) I2, interleaved (2 o + s), the way op2c and the file
// readers lay a spinor overlap out. Reduced, it must give back that matrix
// (Expanded), and its products with vectors and multivectors of several widths,
// and their adjoints, must equal the spinor matrix's own, to rounding. A matrix
// that couples the spins must be refused. Run it on several ranks too (mpirun
// -np 3): the reduced graph's ghosts are ordered independently of the spinor
// graph's, which is exactly what the in-place multivector apply must survive.

#include "spin_factored.hpp"

#include <gtest/gtest.h>
#include <mpi.h>

#include <complex>
#include <random>
#include <vector>

namespace {

using Scalar = std::complex<double>;
using Matrix = vbcsr::BlockSpMat<Scalar>;
using Factored = rsatb::calc::SpinFactoredMatrix<Scalar>;

int Rank() {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
}

struct Problem {
    int n_blocks = 9;
    std::vector<int> spatial_sizes{2, 5, 1, 3, 4, 2, 6, 1, 3};
    std::vector<std::vector<int>> adjacency;
    std::unique_ptr<vbcsr::DistGraph> graph;  // the spinor graph
    std::unique_ptr<Matrix> spinor;

    Problem(bool couple_spins = false) {
        std::mt19937 gen(42);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        adjacency.assign(n_blocks, {});
        for (int i = 0; i < n_blocks; ++i) adjacency[i].push_back(i);
        for (int i = 0; i < n_blocks; ++i)
            for (int j = i + 1; j < n_blocks; ++j)
                if (coin(gen) < 0.45) {
                    adjacency[i].push_back(j);
                    adjacency[j].push_back(i);
                }
        std::vector<int> spinor_sizes;
        for (int s : spatial_sizes) spinor_sizes.push_back(2 * s);
        graph = std::make_unique<vbcsr::DistGraph>(MPI_COMM_WORLD);
        graph->construct_serial(n_blocks, spinor_sizes, adjacency);

        spinor = std::make_unique<Matrix>(graph.get());
        std::normal_distribution<double> dist(0.0, 1.0);
        std::mt19937 values(7);  // the same values on every rank
        for (int i = 0; i < n_blocks; ++i) {
            for (int j : adjacency[i]) {
                const int n = spatial_sizes[i], m = spatial_sizes[j];
                std::vector<Scalar> block(static_cast<size_t>(4) * n * m, Scalar(0));
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < m; ++b) {
                        const Scalar v(dist(values), dist(values));
                        block[(2 * a) * (2 * m) + 2 * b] = v;
                        block[(2 * a + 1) * (2 * m) + 2 * b + 1] = v;
                    }
                if (couple_spins && i == 4 && j == 4) block[1] = Scalar(1e-3, 0.0);
                if (graph->find_owner(i) == graph->rank) {
                    spinor->add_block(i, j, block.data(), 2 * n, 2 * m);
                }
            }
        }
        spinor->assemble();
    }
};

double MaxDiff(const vbcsr::DistVector<Scalar>& a, const vbcsr::DistVector<Scalar>& b) {
    double local = 0.0;
    for (int i = 0; i < a.size(); ++i) local = std::max(local, std::abs(a.local_data()[i] - b.local_data()[i]));
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global;
}

double MaxDiff(const vbcsr::DistMultiVector<Scalar>& a, const vbcsr::DistMultiVector<Scalar>& b) {
    double local = 0.0;
    for (int r = 0; r < a.local_rows; ++r)
        for (int c = 0; c < a.num_vectors; ++c) local = std::max(local, std::abs(a(r, c) - b(r, c)));
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global;
}

TEST(SpinFactoredMatrix, StoresHalfTheBlocksAndExpandsBackExactly) {
    Problem p;
    Factored reduced = Factored::FromSpinDiagonal(*p.spinor);
    EXPECT_EQ(reduced.spin_components(), 2);
    EXPECT_EQ(reduced.graph, p.graph.get());
    Matrix expanded = reduced.Expanded();

    vbcsr::DistVector<Scalar> x(p.graph.get()), want(p.graph.get()), got(p.graph.get());
    x.set_random(11);
    p.spinor->mult(x, want);
    expanded.mult(x, got);
    EXPECT_LT(MaxDiff(want, got), 1e-13);
}

TEST(SpinFactoredMatrix, AppliesToVectorsAsTheSpinorMatrixDoes) {
    Problem p;
    Factored reduced = Factored::FromSpinDiagonal(*p.spinor);
    vbcsr::DistVector<Scalar> x(p.graph.get()), want(p.graph.get()), got(p.graph.get());
    x.set_random(3);
    p.spinor->mult(x, want);
    reduced.mult(x, got);
    EXPECT_LT(MaxDiff(want, got), 1e-12);
    reduced.mult_optimized(x, got);
    EXPECT_LT(MaxDiff(want, got), 1e-12);
    p.spinor->mult_adjoint(x, want);
    reduced.mult_adjoint(x, got);
    EXPECT_LT(MaxDiff(want, got), 1e-12);
}

TEST(SpinFactoredMatrix, AppliesToMultivectorsInPlace) {
    Problem p;
    Factored reduced = Factored::FromSpinDiagonal(*p.spinor);
    for (int width : {1, 3, 4, 5, 9}) {
        vbcsr::DistMultiVector<Scalar> X(p.graph.get(), width), want(p.graph.get(), width),
            got(p.graph.get(), width);
        X.set_random(17 + width);
        const Scalar* before = X.data.data();
        p.spinor->mult_dense(X, want);
        reduced.mult_dense(X, got);
        EXPECT_LT(MaxDiff(want, got), 1e-12) << "width " << width;
        EXPECT_EQ(X.data.data(), before) << "the buffer must come back, not a copy";
        EXPECT_TRUE(got.padding_is_zero()) << "width " << width;
        p.spinor->mult_dense_adjoint(X, want);
        reduced.mult_dense_adjoint(X, got);
        EXPECT_LT(MaxDiff(want, got), 1e-12) << "adjoint, width " << width;
    }
}

TEST(SpinFactoredMatrix, RefusesAMatrixThatCouplesTheSpins) {
    Problem p(/*couple_spins=*/true);
    EXPECT_THROW(Factored::FromSpinDiagonal(*p.spinor), std::runtime_error);
}

TEST(SpinFactoredMatrix, AnUnreducedMatrixIsTheMatrixItself) {
    Problem p;
    Factored plain = Factored::Borrowing(*p.spinor);
    EXPECT_EQ(plain.spin_components(), 1);
    EXPECT_EQ(&plain.plain(), p.spinor.get());
    Factored reduced = Factored::FromSpinDiagonal(*p.spinor);
    EXPECT_THROW(reduced.plain(), std::runtime_error);
}

TEST(SpinFactoredMatrix, ExplicitCopiesOnlyWhatIsReduced) {
    Problem p;
    std::unique_ptr<Matrix> holder;
    Factored plain = Factored::Borrowing(*p.spinor);
    EXPECT_EQ(&plain.Explicit(holder), p.spinor.get());
    EXPECT_EQ(holder, nullptr) << "an unreduced matrix must not be copied";

    Factored reduced = Factored::FromSpinDiagonal(*p.spinor);
    Matrix& full = reduced.Explicit(holder);
    EXPECT_EQ(&full, holder.get());
    vbcsr::DistVector<Scalar> x(p.graph.get()), want(p.graph.get()), got(p.graph.get());
    x.set_random(5);
    p.spinor->mult(x, want);
    full.mult(x, got);
    EXPECT_LT(MaxDiff(want, got), 1e-13);
}

TEST(DistMultiVector, AdoptedBuffersAreCheckedAndReturned) {
    Problem p;
    vbcsr::DistMultiVector<Scalar> X(p.graph.get(), 3);
    const Scalar* storage = X.data.data();
    auto buffer = X.release_buffer();
    EXPECT_EQ(buffer.data(), storage);
    EXPECT_THROW(vbcsr::DistMultiVector<Scalar>(p.graph.get(), 3, 3, std::move(buffer)),
                 std::invalid_argument);  // a stride of 3 complex is not a whole cache line
    EXPECT_EQ(buffer.data(), storage) << "a refused buffer stays with the caller";
    vbcsr::DistMultiVector<Scalar> again(p.graph.get(), 3, X.ld, std::move(buffer));
    EXPECT_EQ(again.data.data(), storage);
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    if (Rank() != 0) {
        delete ::testing::UnitTest::GetInstance()->listeners().Release(
            ::testing::UnitTest::GetInstance()->listeners().default_result_printer());
    }
    const int result = RUN_ALL_TESTS();
    int failed = result != 0, any = 0;
    MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return any;
}
