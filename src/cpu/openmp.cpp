#include "model.hpp"

#include <omp.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <filesystem>

using namespace std;

int main() {

    omp_set_dynamic(0);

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

    vector<int> thread_counts = {1, 2, 4, 8, 12};

    filesystem::create_directories("results/cpu");

    ofstream result("results/cpu/openmp.json");

    result << fixed << setprecision(6);

    result << "{\n";
    result << "  \"implementation\": \"OpenMP C++\",\n";
    result << "  \"samples\": " << SAMPLES << ",\n";
    result << "  \"thread_results\": {\n";

    for (size_t t = 0; t < thread_counts.size(); t++) {

        int threads = thread_counts[t];

        omp_set_num_threads(threads);

        cout << "\n========== THREADS: "
             << threads << " ==========" << endl;

        // Warm-up
        int warmup_correct = 0;

        #pragma omp parallel for reduction(+:warmup_correct) schedule(static)
        for (int i = 0; i < 100; i++) {

            int prediction = predict(
                images.data() + i * INPUT,
                w1, b1, w2, b2, w3, b3
            );

            warmup_correct += (prediction == labels[i]);
        }

        vector<double> times;
        int correct = 0;

        for (int r = 0; r < REPEATS; r++) {

            int current_correct = 0;

            auto start = chrono::steady_clock::now();

            #pragma omp parallel for reduction(+:current_correct) schedule(static)
            for (int i = 0; i < SAMPLES; i++) {

                int prediction = predict(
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

        cout << "Accuracy: " << accuracy << "%" << endl;
        cout << "Median time: " << median_time << " s" << endl;
        cout << "Throughput: " << throughput << " images/sec" << endl;

        result << "    \"" << threads << "\": {\n";
        result << "      \"accuracy\": " << accuracy << ",\n";
        result << "      \"median_time_seconds\": " << median_time << ",\n";
        result << "      \"throughput_images_per_second\": " << throughput << ",\n";
        result << "      \"average_image_latency_ms\": " << latency << "\n";
        result << "    }";

        if (t + 1 < thread_counts.size()) {
            result << ",";
        }

        result << "\n";
    }

    result << "  }\n";
    result << "}\n";

    cout << "\nResults saved to results/cpu/openmp.json" << endl;

    return 0;
}
