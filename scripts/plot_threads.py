import json
import matplotlib.pyplot as plt

with open("results/thread_benchmark.json") as f:
    results = json.load(f)

threads = [1, 2, 4]

for model in ["flat", "cnn"]:
    throughput = [
        results[model][str(t)]["throughput_images_per_second"]
        for t in threads
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(threads, throughput, marker="o")
    plt.xticks(threads)
    plt.xlabel("Number of CPU Threads")
    plt.ylabel("Throughput (images/second)")
    plt.title(f"{model.upper()} - CPU Parallelization")
    plt.grid(True)
    plt.savefig(f"results/{model}_thread_comparison.png", dpi=300)
    plt.close()

print("Thread comparison graphs generated!")
