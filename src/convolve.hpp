#pragma once

#include "image.hpp"

#include <string>
#include <vector>

// A square convolution kernel with an odd side length (3x3, 5x5, ...),
// stored row by row.
struct Kernel {
    std::string name;
    int size = 0;
    std::vector<float> weights;

    float at(int row, int col) const { return weights[row * size + col]; }
};

Kernel edge_kernel();    // 3x3 Laplacian edge detector
Kernel blur_kernel();    // 5x5 Gaussian blur
Kernel sharpen_kernel(); // 3x3 sharpen

// Accepts "edge", "blur" or "sharpen". Throws std::invalid_argument otherwise.
Kernel kernel_by_name(const std::string& name);

// For each output pixel, the kernel is centred on the matching input pixel and
// the weighted sum of the neighbourhood is taken, separately for R, G and B.
// Pixels outside the image are replaced by the nearest edge pixel
// ("clamp to edge"), and results are rounded and clamped to 0..255.

// Sequential baseline: one thread computes every row in order.
Image convolve_sequential(const Image& input, const Kernel& kernel);

// How OpenMP divides the rows among the threads.
enum class Schedule { Static, Dynamic, Guided };
const char* schedule_name(Schedule s);

// OpenMP version: the rows are divided among `num_threads` threads.
// The result is byte-for-byte identical to convolve_sequential.
Image convolve_parallel(const Image& input, const Kernel& kernel,
                        int num_threads, Schedule schedule = Schedule::Static);
