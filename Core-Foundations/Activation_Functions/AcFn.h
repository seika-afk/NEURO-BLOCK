#ifndef ACFN_H
#define ACFN_H

#include <vector>
#include <cmath>
#include <algorithm>

class AcFn {
public:
    // RELU
    float ReLU(float num);
    std::vector<float> ReLU(const std::vector<float>& v);
    std::vector<std::vector<float>> ReLU(const std::vector<std::vector<float>>& m);

    // SIGMOID
    float sigmoid(float num);
    std::vector<float> sigmoid(const std::vector<float>& v);
    std::vector<std::vector<float>> sigmoid(const std::vector<std::vector<float>>& m);
};

#endif

