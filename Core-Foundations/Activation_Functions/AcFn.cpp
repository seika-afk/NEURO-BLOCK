#include "AcFn.h"

// RELU implementations
float AcFn::ReLU(float num) {
    return std::max(0.0f, num);
}

std::vector<float> AcFn::ReLU(const std::vector<float>& v) {
    std::vector<float> result = v;
    for (auto &x : result) x = std::max(0.0f, x);
    return result;
}

std::vector<std::vector<float>> AcFn::ReLU(const std::vector<std::vector<float>>& m) {
    std::vector<std::vector<float>> result = m;
    for (auto& row : result)
        for (auto& x : row)
            x = std::max(0.0f, x);
    return result;
}

// SIGMOID implementations
float AcFn::sigmoid(float num) {
    double res = 1.0 / (1.0 + std::exp(-num));
    return std::round(res * 1e6) / 1e6;
}

std::vector<float> AcFn::sigmoid(const std::vector<float>& v) {
    std::vector<float> result = v;
    for (auto &x : result)
        x = std::round((1.0 / (1.0 + std::exp(-x))) * 1e6) / 1e6;
    return result;
}

std::vector<std::vector<float>> AcFn::sigmoid(const std::vector<std::vector<float>>& m) {
    std::vector<std::vector<float>> result = m;
    for (auto& row : result)
        for (auto& x : row)
            x = std::round((1.0 / (1.0 + std::exp(-x))) * 1e6) / 1e6;
    return result;
}

