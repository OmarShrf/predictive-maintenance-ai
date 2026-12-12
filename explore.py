import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/ai4i2020.csv")

print(df.head())
print("Dataset dimensions:", df.shape)
print("Column names:", df.columns.tolist())

print("\n--- Dataset Information ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Machine Failure Distribution ---")
print(df["Machine failure"].value_counts())

print("\n--- Machine Failure Percentages ---")
print(df["Machine failure"].value_counts(normalize=True) * 100)

sns.countplot(data=df, x="Machine failure")

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Observations")

plt.show()

plt.figure()

sns.boxplot(data=df, x="Machine failure", y="Torque [Nm]")

plt.title("Torque vs Machine Failure")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Torque (Nm)")

plt.show()

print("\n--- Feature Comparison ---")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print(df.groupby("Machine failure")[features].median().T)