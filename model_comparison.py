
import os
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("results/graphs", exist_ok=True)


traditional_results = pd.read_csv(
    "results/model_comparison.csv"
)

neural_network_results = pd.read_csv(
    "results/neural_network_results.csv"
)


all_results = pd.concat(
    [traditional_results, neural_network_results],
    ignore_index=True
)

# Keep a consistent column order
all_results = all_results[
    ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
]

# Sort by F1 score, highest first
all_results = all_results.sort_values(
    by="F1 Score",
    ascending=False
)

# Save combined results
all_results.to_csv(
    "results/three_model_comparison.csv",
    index=False
)

print("\n========== THREE MODEL COMPARISON ==========")
print(all_results.to_string(index=False))


metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

plot_data = all_results.set_index("Model")[metrics]

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 7),
    width=0.75
)

plt.title(
    "Comparison of Three Intrusion Detection Models",
    fontsize=15
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Performance (%)")

plt.ylim(0, 110)
plt.xticks(rotation=15, ha="right")
plt.legend(title="Performance Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "results/graphs/three_model_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison completed successfully!")
print("CSV saved: results/three_model_comparison.csv")
print("Graph saved: results/graphs/three_model_comparison.png")
