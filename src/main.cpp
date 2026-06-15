#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cstdlib>

// Matrix class using dynamically allocated 1D array for cache efficiency
class Matrix {
public:
    int rows, cols;
    double* data; // flat array: data[i*cols + j]

    Matrix(int r, int c) : rows(r), cols(c) {
        data = new double[(size_t)rows * (size_t)cols];
    }

    ~Matrix() {
        delete[] data;
    }

    // Disable copy constructor/assignment to avoid accidental deep copies
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    inline double& at(int i, int j) {
        return data[(size_t)i * cols + j];
    }

    inline double at(int i, int j) const {
        return data[(size_t)i * cols + j];
    }

    void fillRandom(unsigned seed) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        size_t total = (size_t)rows * cols;
        for (size_t idx = 0; idx < total; ++idx) {
            data[idx] = dist(gen);
        }
    }

    void fillZero() {
        size_t total = (size_t)rows * cols;
        for (size_t idx = 0; idx < total; ++idx) {
            data[idx] = 0.0;
        }
    }
};

// Cache-friendly matrix multiplication: C = A * B
// Loop order i-k-j improves cache locality for row-major storage
void multiply(const Matrix& A, const Matrix& B, Matrix& C) {
    int n = A.rows;
    int m = A.cols; // == B.rows
    int p = B.cols;

    C.fillZero();

    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < m; ++k) {
            double a_ik = A.at(i, k);
            if (a_ik == 0.0) continue; // skip multiply-by-zero work
            double* c_row = &C.data[(size_t)i * p];
            const double* b_row = &B.data[(size_t)k * p];
            for (int j = 0; j < p; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // Default to a small size for quick testing; pass a size as argv[1]
    // for the full 10000x10000 run (requires ~2.4GB RAM per matrix).
    int N = 500;
    if (argc > 1) {
        N = std::atoi(argv[1]);
    }

    std::cout << "Matrix Engine starting with N = " << N << std::endl;
    std::cout << "Allocating matrices..." << std::endl;

    Matrix A(N, N);
    Matrix B(N, N);
    Matrix C(N, N);

    A.fillRandom(42);
    B.fillRandom(7);

    std::cout << "Multiplying " << N << "x" << N << " matrices..." << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    multiply(A, B, C);
    auto end = std::chrono::high_resolution_clock::now();

    double elapsed = std::chrono::duration<double>(end - start).count();
    std::cout << "Multiplication completed in " << elapsed << " seconds." << std::endl;

    // Print a small checksum so the result isn't optimized away and to verify correctness
    double checksum = 0.0;
    for (int i = 0; i < N; i += std::max(1, N / 10)) {
        checksum += C.at(i, i);
    }
    std::cout << "Checksum (sampled diagonal sum): " << checksum << std::endl;

    // Matrices A, B, C are automatically deallocated here via destructors (RAII)
    return 0;
}
