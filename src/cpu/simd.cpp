#include "model.hpp"

#include <immintrin.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <filesystem>

using namespace std;

// AVX2 dot product
inline float dot_product_avx2(
    const float* weights,
    const float* input,
    int size
) {

    __m256 accumulator = _mm256_setzero_ps();

    for (int j = 0; j < size; j += 8) {

        __m256 w = _mm256_loadu_ps(weights + j);
        __m256 x = _mm256_loadu_ps(input + j);

        accumulator = _mm256_fmadd_ps(
            w,
            x,
            accumulator
        );
    }

    // Horizontal reduction
    alignas(32) float values[8];

    _mm256_store_ps(values, accumulator);

    float sum = 0.0f;

    for (int i = 0; i < 8; i++) {
        sum += values[i];
    }

    return sum;
}

// SIMD inference
int predict_simd(
    const float* input,
    const vector<float>& w1,
    const vector<float>& b1,
    const vector<float>& w2,
    const vector<float>& b2,
    const vector<float>& w3,
    const vector<float>& b3
) {

    array<float, HIDDEN1> h1{};
    array<float, HIDDEN2> h2{};
    array<float, OUTPUT> output{};

    // Layer 1
    for (int i = 0; i < HIDDEN1; i++) {

        float sum = b1[i];

        sum += dot_product_avx2(
            &w1[i * INPUT],
            input,
            INPUT
        );

        h1[i] = relu(sum);
    }

    // Layer 2
    for (int i = 0; i < HIDDEN2; i++) {

        float sum = b2[i];

        sum += dot_product_avx2(
            &w2[i * HIDDEN1],
            h1.data(),
            HIDDEN1
        );

        h2[i] = relu(sum);
    }

    // Layer 3
    for (int i = 0; i < OUTPUT; i++) {

        float sum = b3[i];

        sum += dot_product_avx2(
            &w3[i * HIDDEN2],
            h2.data(),
            HIDDEN2
        );

        output[i] = sum;
    }

    return distance(
        output.begin(),
        max_element(output.begin(), output.end())
    );
}

int main() {

    cout << "Loading Fashion-MNIST data..." << endl;

    auto images = load_binary<float>(
        "data/cpp/validation_images.bin",
        SAMPLES * INPUT
    );

    auto labels = load_binary<uint8_t>(
        "data/cpp/validation_labels.bin",
        SAMPLES
    );

    auto w1 = load_binary<float>("data/cpp/w1.bin", HIDDEN1 * INPUT);
    auto b1 = load_binary<float>("data/cpp/b1.bin", HIDDEN1);

    auto w2 = load_binary<float>("data/cpp/w2.bin", HIDDEN2 * HIDDEN1);
    auto b2 = load_binary<float>("data/cpp/b2.bin", HIDDEN2);

    auto w3 = load_binary<float>("data/cpp/w3.bin", OUTPUT * HIDDEN2);
    auto b3 = load_binary<float>("data/cpp/b3.bin", OUTPUT);

    cout << "Implementation: AVX2 SIMD" << endl;
    cout << "Samples: " << SAMPLES << endl;

    vector<double> times;

    int correct = 0;

    // Warm-up
    for (int i = 0; i < 100; i++) {

        predict_simd(
            images.data() + i * INPUT,
            w1, b1, w2, b2, w3, b3
        );
    }

    // Benchmark
    for (int r = 0; r < REPEATS; r++) {

        int current_correct = 0;

        auto start = chrono::steady_clock::now();

        for (int i = 0; i < SAMPLES; i++) {

            int prediction = predict_simd(
                images.data() + i * INPUT,
                w1, b1, w2, b2, w3, b3
            );

            current_correct += (prediction == labels[i]);
        }

        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double>(end - start).count();

        times.push_back(elapsed);

        correct = current_correct;

        cout << "Run " << r + 1
             << ": " << elapsed << " seconds"
             << endl;
    }

    sort(times.begin(), times.end());

    double median_time = times[REPEATS / 2];

    double accuracy =
        100.0 * correct / SAMPLES;

    double throughput =
        SAMPLES / median_time;

    double latency =
        median_time * 1000.0 / SAMPLES;

    cout << fixed << setprecision(4);

    cout << "\n========== SIMD RESULTS ==========" << endl;

    cout << "Accuracy: " << accuracy << "%" << endl;
    cout << "Median execution time: " << median_time << " s" << endl;
    cout << "Throughput: " << throughput << " images/sec" << endl;
    cout << "Average image latency: " << latency << " ms" << endl;

    filesystem::create_directories("results/cpu");

    ofstream result("results/cpu/simd.json");

    result << fixed << setprecision(6);

    result << "{\n";
    result << "  \"implementation\": \"AVX2 SIMD\",\n";
    result << "  \"samples\": " << SAMPLES << ",\n";
    result << "  \"accuracy\": " << accuracy << ",\n";
    result << "  \"median_time_seconds\": " << median_time << ",\n";
    result << "  \"throughput_images_per_second\": " << throughput << ",\n";
    result << "  \"average_image_latency_ms\": " << latency << "\n";
    result << "}\n";

    cout << "\nResults saved to results/cpu/simd.json" << endl;

    return 0;
}
