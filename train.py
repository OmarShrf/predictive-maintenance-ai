import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv("data/ai4i2020.csv")

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

print("Features dimensions:", X.shape)
print("Target dimensions:", y.shape)

X = pd.get_dummies(X, columns=["Type"], dtype=int)

print("\n--- Encoded Features ---")
print(X.head())

print("New dimensions:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n--- Training and Testing Sets ---")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

print("\n--- Training Model ---")

model.fit(X_train, y_train)

print("Model trained successfully!")

print("\n--- Model Predictions ---")

y_pred = model.predict(X_test)

print("Predicted values:", y_pred[:20])
print("Actual values:", y_test.values[:20])

print("\n--- Model Evaluation ---")

print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "models/random_forest.pkl")

print("\nModel saved successfully!")