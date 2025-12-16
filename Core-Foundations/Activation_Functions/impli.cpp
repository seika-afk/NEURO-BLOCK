#include <iostream>
#include "AcFn.h"
#include "../TensorClass/neuroBlock.h"

int main() {
    std::vector<std::vector<float>> neuros = {{10, -20, 30}, {-40, 50, -60}};
    neuroBlock nb(neuros);
    nb.printBlock();

    AcFn ac;
    auto activated = ac.sigmoid(neuros);

    std::cout << "After Sigmoid:\n";
    for (auto& row : activated) {
        for (auto& x : row) std::cout << x << " ";
        std::cout << "\n";
    }

    return 0;
}

