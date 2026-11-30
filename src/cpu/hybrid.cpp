#include "model.hpp"
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <filesystem>

float dot_product_avx2(
    const float* weights,
    const float* input,
    int size
) {
    __m256 sum = _mm256_setzero_ps();

    for (int i = 0; i < size; i += 8) {
        __m256 w = _mm256_loadu_ps(weights + i);
        __m256 x = _mm256_loadu_ps(input + i);

        sum = _mm256_fmadd_ps(w, x, sum);
    }

    alignas(32) float temp[8];
    _mm256_store_ps(temp, sum);

    float result = 0.0f;

    for (int i = 0; i < 8; i++) {
        result += temp[i];
    }

    return result;
}

void predict_hybrid(
    const float* image,
    const std::vector<float>& w1,
    const std::vector<float>& b1,
    const std::vector<float>& w2,
    const std::vector<float>& b2,
    const std::vector<float>& w3,
    const std::vector<float>& b3,
    int& prediction
) {
    float h1[HIDDEN1];
    float h2[HIDDEN2];
    float output[OUTPUT];

    for (int i = 0; i < HIDDEN1; i++) {
        h1[i] = std::max(
            0.0f,
            dot_product_avx2(
                &w1[i * INPUT],
                image,
                INPUT
            ) + b1[i]
        );
    }

    for (int i = 0; i < HIDDEN2; i++) {
        h2[i] = std::max(
            0.0f,
            dot_product_avx2(
                &w2[i * HIDDEN1],
                h1,
                HIDDEN1
            ) + b2[i]
        );
    }

    for (int i = 0; i < OUTPUT; i++) {
        output[i] =
            dot_product_avx2(
                &w3[i * HIDDEN2],
                h2,
                HIDDEN2
            ) + b3[i];
    }

    prediction = std::distance(
        output,
        std::max_element(output, output + OUTPUT)
    );
}

int main() {
    std::cout << "Loading Fashion-MNIST data...\n";

    auto images = load_binary<float>(
        "data/cpp/validation_images.bin",
        SAMPLES * INPUT
    );

    auto labels = load_binary<unsigned char>(
        "data/cpp/validation_labels.bin",
        SAMPLES
    );

    auto w1 = load_binary<float>("data/cpp/w1.bin", HIDDEN1 * INPUT);
    auto b1 = load_binary<float>("data/cpp/b1.bin", HIDDEN1);
    auto w2 = load_binary<float>("data/cpp/w2.bin", HIDDEN2 * HIDDEN1);
    auto b2 = load_binary<float>("data/cpp/b2.bin", HIDDEN2);
    auto w3 = load_binary<float>("data/cpp/w3.bin", OUTPUT * HIDDEN2);
    auto b3 = load_binary<float>("data/cpp/b3.bin", OUTPUT);

    omp_set_dynamic(0);

    std::vector<int> thread_counts = {1, 2, 4, 8, 12};

    const int warmup = 100;
    const int repeats = 7;

    std::cout << "Implementation: Hybrid OpenMP + AVX2\n";
    std::cout << "Samples: " << SAMPLES << "\n\n";

    std::ofstream json("results/cpu/hybrid.json");

    json << std::fixed << std::setprecision(6);
    json << "{\n  \"implementation\": \"Hybrid OpenMP + AVX2\",\n";
    json << "  \"results\": [\n";

    bool first = true;

    for (int threads : thread_counts) {
        omp_set_num_threads(threads);

        int correct = 0;

        #pragma omp parallel for reduction(+:correct) schedule(static)
        for (int i = 0; i < warmup; i++) {
            int prediction;

            predict_hybrid(
                &images[i * INPUT],
                w1, b1, w2, b2, w3, b3,
                prediction
            );
        }

        std::vector<double> times;

        for (int run = 0; run < repeats; run++) {
            correct = 0;

            auto start = std::chrono::high_resolution_clock::now();

            #pragma omp parallel for reduction(+:correct) schedule(static)
            for (int i = 0; i < SAMPLES; i++) {
                int prediction;

                predict_hybrid(
                    &images[i * INPUT],
                    w1, b1, w2, b2, w3, b3,
                    prediction
                );

                if (prediction == labels[i]) {
                    correct++;
                }
            }

            auto end = std::chrono::high_resolution_clock::now();

            double elapsed =
                std::chrono::duration<double>(end - start).count();

            times.push_back(elapsed);

            std::cout
                << "Threads: " << threads
                << " | Run " << run + 1
                << ": " << elapsed << " seconds\n";
        }

        std::sort(times.begin(), times.end());

        double median = times[times.size() / 2];
        double throughput = SAMPLES / median;
        double latency = median * 1000.0 / SAMPLES;
        double accuracy = 100.0 * correct / SAMPLES;

        std::cout << "\n========== HYBRID RESULTS ==========\n";
        std::cout << "Threads: " << threads << "\n";
        std::cout << "Accuracy: " << accuracy << "%\n";
        std::cout << "Median execution time: " << median << " s\n";
        std::cout << "Throughput: " << throughput << " images/sec\n";
        std::cout << "Average image latency: " << latency << " ms\n\n";

        if (!first) json << ",\n";
        first = false;

        json << "    {\n";
        json << "      \"threads\": " << threads << ",\n";
        json << "      \"accuracy\": " << accuracy << ",\n";
        json << "      \"median_time\": " << median << ",\n";
        json << "      \"throughput\": " << throughput << ",\n";
        json << "      \"latency_ms\": " << latency << "\n";
        json << "    }";
    }

    json << "\n  ]\n}\n";
    json.close();

    std::cout << "Results saved to results/cpu/hybrid.json\n";

    return 0;
}
