import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

if not (PROJECT_DIR / "datasets").exists():
    PROJECT_DIR = PROJECT_DIR.parent

DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"
GRAPH_DIR = RESULTS_DIR / "graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)



print("\n========== TRAINING DATASET ==========")

train_data = pd.read_csv(DATASET_DIR / "Train.csv")

print("\n========== TESTING DATASET ==========")

test_data = pd.read_csv(DATASET_DIR / "Test.csv")



print("\nTraining dataset shape:")
print(train_data.shape)

print("\nTesting dataset shape:")
print(test_data.shape)




print("\nFirst five training records:")
print(train_data.head())

print("\nFirst five testing records:")
print(test_data.head())




print("\nTraining dataset columns:")
print(train_data.columns.tolist())

print("\nTraining dataset information:")
train_data.info()




print("\nMissing values in training dataset:")
print(train_data.isnull().sum())

print("\nMissing values in testing dataset:")
print(test_data.isnull().sum())

print("\nDuplicate training records:")
print(train_data.duplicated().sum())

print("\nDuplicate testing records:")
print(test_data.duplicated().sum())




print("\nPossible target/label columns:")

for column in train_data.columns:

    if any(word in column.lower() for word in
           ["label", "attack", "class", "target"]):

        print("\nColumn:", column)
        print(train_data[column].value_counts().head(20))



print("\n========== DESCRIPTIVE STATISTICS ==========")

# Get an overview of numerical and categorical columns
statistics = train_data.describe(include="all")

print(statistics)

# Keep a copy of the statistics for later reference
statistics.to_csv(
    RESULTS_DIR / "descriptive_statistics.csv"
)

print("\nDescriptive statistics saved successfully.")




print("\n========== TRAFFIC DISTRIBUTION ==========")

# In our dataset, 0 means normal traffic and 1 means attack traffic
traffic_counts = train_data["label"].value_counts().reindex(
    [0, 1], fill_value=0
)

normal_count = traffic_counts[0]
attack_count = traffic_counts[1]

total_records = len(train_data)

# Calculate how much of the dataset belongs to each class
normal_percentage = (normal_count / total_records) * 100
attack_percentage = (attack_count / total_records) * 100

print("Total records:", total_records)
print("Normal records (0):", normal_count)
print("Attack records (1):", attack_count)

print("Normal percentage:", round(normal_percentage, 2), "%")
print("Attack percentage:", round(attack_percentage, 2), "%")




print("\n========== TRAINING VS TESTING GRAPH ==========")

train_counts = train_data["label"].value_counts().reindex(
    [0, 1], fill_value=0
)

test_counts = test_data["label"].value_counts().reindex(
    [0, 1], fill_value=0
)

labels = ["0 (Normal)", "1 (Attack)"]

x = range(len(labels))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    [i - width / 2 for i in x],
    train_counts.values,
    width,
    label="Training Dataset"
)

plt.bar(
    [i + width / 2 for i in x],
    test_counts.values,
    width,
    label="Testing Dataset"
)

plt.xticks(list(x), labels)

plt.xlabel("Traffic Label (0 = Normal, 1 = Attack)")
plt.ylabel("Number of Records")

plt.title("Normal vs Attack Traffic: Training and Testing")

plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "traffic_distribution.png",
    dpi=300
)

plt.show()
plt.close()



print("\n========== CORRELATION HEATMAP ==========")

feature_data = train_data.drop(
    columns=["label", "attack_type"]
)


feature_data = pd.get_dummies(
    feature_data,
    drop_first=True,
    dtype=int
)

# Check how strongly the features are related to each other
correlation = feature_data.corr()

plt.figure(
    figsize=(
        max(14, len(correlation.columns) * 0.18),
        max(10, len(correlation.columns) * 0.15)
    )
)

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    linewidths=0.1
)

plt.title("Correlation Heatmap of Network Features")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "correlation_heatmap.png",
    dpi=300
)

plt.show()
plt.close()




print("\n========== ATTACK CATEGORY ANALYSIS ==========")

# Keep only attack records and exclude normal traffic
attack_data = train_data[
    train_data["attack_type"].astype(str).str.lower() != "normal"
]

attack_counts = attack_data["attack_type"].value_counts()

attack_percentages = (
    attack_counts / attack_counts.sum()
) * 100

print("\nAttack category counts:")
print(attack_counts)

print("\nAttack category percentages:")
print(attack_percentages.round(2))

attack_summary = pd.DataFrame({
    "Attack Count": attack_counts,
    "Percentage": attack_percentages
})

attack_summary.to_csv(
    RESULTS_DIR / "attack_category_statistics.csv"
)



plt.figure(figsize=(14, 7))

sns.barplot(
    x=attack_percentages.index,
    y=attack_percentages.values,
    color="steelblue"
)

plt.xlabel("Attack Category")
plt.ylabel("Percentage (%)")

plt.title("Percentage Distribution of Network Attack Categories")

plt.xticks(rotation=75)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "attack_categories.png",
    dpi=300
)

plt.show()
plt.close()




print("\n========== PART 1 ANALYSIS COMPLETED ==========")

print("All graphs and statistics have been generated.")
