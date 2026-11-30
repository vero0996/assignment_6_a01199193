#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <iomanip>

using namespace std;

constexpr int INPUT = 784;
constexpr int HIDDEN1 = 256;
constexpr int HIDDEN2 = 128;
constexpr int OUTPUT = 10;
constexpr int SAMPLES = 10000;
constexpr int REPEATS = 7;

// Load binary files
template <typename T>
vector<T> load_binary(const string& path, size_t count) {

    vector<T> data(count);

    ifstream file(path, ios::binary);

    if (!file) {
        cerr << "Error opening: " << path << endl;
        exit(1);
    }

    file.read(
        reinterpret_cast<char*>(data.data()),
        count * sizeof(T)
    );

    if (!file) {
        cerr << "Error reading: " << path << endl;
        exit(1);
    }

    return data;
}

// ReLU activation
inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

// Sequential inference for one image
int predict(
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

    // Layer 1: 784 -> 256 + ReLU
    for (int i = 0; i < HIDDEN1; i++) {

        float sum = b1[i];

        for (int j = 0; j < INPUT; j++) {
            sum += w1[i * INPUT + j] * input[j];
        }

        h1[i] = relu(sum);
    }

    // Layer 2: 256 -> 128 + ReLU
    for (int i = 0; i < HIDDEN2; i++) {

        float sum = b2[i];

        for (int j = 0; j < HIDDEN1; j++) {
            sum += w2[i * HIDDEN1 + j] * h1[j];
        }

        h2[i] = relu(sum);
    }

    // Layer 3: 128 -> 10
    for (int i = 0; i < OUTPUT; i++) {

        float sum = b3[i];

        for (int j = 0; j < HIDDEN2; j++) {
            sum += w3[i * HIDDEN2 + j] * h2[j];
        }

        output[i] = sum;
    }

    // Argmax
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

    cout << "Samples: " << SAMPLES << endl;
    cout << "Model: Flat Fashion-MNIST" << endl;

    vector<double> times;
    int correct = 0;

    // Warm-up
    for (int i = 0; i < 100; i++) {

        predict(
            images.data() + i * INPUT,
            w1, b1, w2, b2, w3, b3
        );
    }

    // Benchmark
    for (int r = 0; r < REPEATS; r++) {

        int current_correct = 0;

        auto start = chrono::high_resolution_clock::now();

        for (int i = 0; i < SAMPLES; i++) {

            int prediction = predict(
                images.data() + i * INPUT,
                w1, b1, w2, b2, w3, b3
            );

            if (prediction == labels[i]) {
                current_correct++;
            }
        }

        auto end = chrono::high_resolution_clock::now();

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

    cout << "\n========== SEQUENTIAL RESULTS ==========" << endl;

    cout << fixed << setprecision(4);

    cout << "Accuracy: " << accuracy << "%" << endl;
    cout << "Median execution time: " << median_time << " s" << endl;
    cout << "Throughput: " << throughput << " images/sec" << endl;
    cout << "Average image latency: " << latency << " ms" << endl;

    filesystem::create_directories("results/cpu");

    ofstream result("results/cpu/sequential.json");

    result << fixed << setprecision(6);

    result << "{\n";
    result << "  \"implementation\": \"Sequential C++\",\n";
    result << "  \"samples\": " << SAMPLES << ",\n";
    result << "  \"accuracy\": " << accuracy << ",\n";
    result << "  \"median_time_seconds\": " << median_time << ",\n";
    result << "  \"throughput_images_per_second\": " << throughput << ",\n";
    result << "  \"average_image_latency_ms\": " << latency << "\n";
    result << "}\n";

    cout << "\nResults saved to results/cpu/sequential.json" << endl;

    return 0;
}
