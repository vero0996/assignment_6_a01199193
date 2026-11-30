#ifndef MODEL_HPP
#define MODEL_HPP

#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdlib>
#include <iterator>

constexpr int INPUT = 784;
constexpr int HIDDEN1 = 256;
constexpr int HIDDEN2 = 128;
constexpr int OUTPUT = 10;
constexpr int SAMPLES = 10000;
constexpr int REPEATS = 7;

template <typename T>
std::vector<T> load_binary(
    const std::string& path,
    size_t count
) {
    std::vector<T> data(count);

    std::ifstream file(path, std::ios::binary);

    if (!file) {
        std::cerr << "Error opening: " << path << std::endl;
        std::exit(1);
    }

    file.read(
        reinterpret_cast<char*>(data.data()),
        count * sizeof(T)
    );

    if (!file) {
        std::cerr << "Error reading: " << path << std::endl;
        std::exit(1);
    }

    return data;
}

inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

inline int predict(
    const float* input,
    const std::vector<float>& w1,
    const std::vector<float>& b1,
    const std::vector<float>& w2,
    const std::vector<float>& b2,
    const std::vector<float>& w3,
    const std::vector<float>& b3
) {

    std::array<float, HIDDEN1> h1{};
    std::array<float, HIDDEN2> h2{};
    std::array<float, OUTPUT> output{};

    for (int i = 0; i < HIDDEN1; i++) {

        float sum = b1[i];

        for (int j = 0; j < INPUT; j++) {
            sum += w1[i * INPUT + j] * input[j];
        }

        h1[i] = relu(sum);
    }

    for (int i = 0; i < HIDDEN2; i++) {

        float sum = b2[i];

        for (int j = 0; j < HIDDEN1; j++) {
            sum += w2[i * HIDDEN1 + j] * h1[j];
        }

        h2[i] = relu(sum);
    }

    for (int i = 0; i < OUTPUT; i++) {

        float sum = b3[i];

        for (int j = 0; j < HIDDEN2; j++) {
            sum += w3[i * HIDDEN2 + j] * h2[j];
        }

        output[i] = sum;
    }

    return std::distance(
        output.begin(),
        std::max_element(output.begin(), output.end())
    );
}

#endif
