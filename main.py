"""
Vitamin D Deficiency Risk Prediction
Educational project using a synthetic dataset. This is not a medical diagnosis.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
data = pd.read_csv("vitamin_d_risk_prediction_1000_records.csv")

print(data.head())
print("\nMissing values:")
print(data.isnull().sum())

# 2. Remove duplicates
data = data.drop_duplicates()

# Remove rows without a target label
data = data.dropna(subset=["Vitamin_D_Risk"])

# Remove patient ID
data = data.drop(columns=["Patient_ID"], errors="ignore")

# 3. Separate input and output
X = data.drop("Vitamin_D_Risk", axis=1)
y = data["Vitamin_D_Risk"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Handle missing numerical values
num_cols = X_train.select_dtypes(include="number").columns

for col in num_cols:
    median = X_train[col].median()
    X_train[col] = X_train[col].fillna(median)
    X_test[col] = X_test[col].fillna(median)

# 6. Handle missing categorical values
cat_cols = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns

for col in cat_cols:
    mode = X_train[col].mode()[0]
    X_train[col] = X_train[col].fillna(mode)
    X_test[col] = X_test[col].fillna(mode)

# 7. Convert text into numeric columns
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

# Keep the same columns in training and testing
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 8. Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 9. Predict test data
predictions = model.predict(X_test)

# 10. Evaluate the model
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# 11. Save confusion matrix
labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=labels)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=labels, yticklabels=labels
)
plt.xlabel("Predicted Risk")
plt.ylabel("Actual Risk")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# 12. Save feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

importance.to_csv("feature_importance.csv", index=False)

top = importance.head(15).sort_values(by="Importance")

plt.figure(figsize=(9, 6))
plt.barh(top["Feature"], top["Importance"])
plt.title("Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# 13. Save classification report
with open("classification_report.txt", "w") as f:
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write(classification_report(
        y_test, predictions, zero_division=0
    ))

print("\nAll results saved successfully!")
print("Check confusion_matrix.png")
print("Check feature_importance.png")
print("Check feature_importance.csv")
print("Check classification_report.txt")


# 15. Predict risk for a new patient

print("\n===== ENTER NEW PATIENT DETAILS =====")

patient = {}

for column in X.columns:
    value = input(f"Enter {column}: ").strip()

    if value == "":
        patient[column] = None

    elif column in num_cols:
        try:
            patient[column] = float(value)
        except ValueError:
            print("Invalid number. Using missing value.")
            patient[column] = None

    else:
        patient[column] = value

# Convert input into DataFrame
patient_data = pd.DataFrame([patient])

# Fill missing values BEFORE encoding
for column in num_cols:
    patient_data[column] = pd.to_numeric(
        patient_data[column], errors="coerce"
    )
    patient_data[column] = patient_data[column].fillna(
        X_train[column].median()
    )

for column in cat_cols:
    patient_data[column] = patient_data[column].fillna(
        X[column].mode()[0]
    )

# Convert categorical values into numeric columns
patient_data = pd.get_dummies(patient_data)

# Match training columns
patient_data = patient_data.reindex(
    columns=X_train.columns,
    fill_value=0
)

# Predict patient risk
prediction = model.predict(patient_data)[0]

print("\n===== PATIENT RISK RESULT =====")
print("Predicted Vitamin D Risk:", prediction)

# Display probabilities
probabilities = model.predict_proba(patient_data)[0]

print("\nModel probabilities:")
for risk, probability in zip(model.classes_, probabilities):
    print(f"{risk}: {probability * 100:.2f}%")

print("\nNote: This educational model is not a medical diagnosis.")
