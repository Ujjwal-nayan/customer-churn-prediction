import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, 
                             recall_score, f1_score, 
                             confusion_matrix, roc_curve, auc)
from xgboost import XGBClassifier

# ── 1. LOAD ──────────────────────────────────────────────
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Original shape:", df.shape)

# ── 2. CLEAN ─────────────────────────────────────────────
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])
print("After cleaning:", df.shape)

# ── 3. ENCODE ─────────────────────────────────────────────
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})

df = pd.get_dummies(df, columns=[
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
])
print("Final shape:", df.shape)

# ── 4. SPLIT ─────────────────────────────────────────────
X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 5. TRAIN MODELS ───────────────────────────────────────
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

xgb = XGBClassifier(random_state=42, eval_metric="logloss")
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

# ── 6. EVALUATE ───────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    print(f"\n=== {name} ===")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred):.4f}")

evaluate("Logistic Regression", y_test, y_pred_lr)
evaluate("Random Forest", y_test, y_pred_rf)
evaluate("XGBoost", y_test, y_pred_xgb)

# ── 7. CONFUSION MATRICES ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, pred) in zip(axes, [
    ("Logistic Regression", y_pred_lr),
    ("Random Forest", y_pred_rf),
    ("XGBoost", y_pred_xgb)
]):
    sns.heatmap(confusion_matrix(y_test, pred), 
                annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png")
print("\nSaved confusion_matrices.png")

# ── 8. MODEL COMPARISON ───────────────────────────────────
model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
accuracies = [accuracy_score(y_test, y_pred_lr),
              accuracy_score(y_test, y_pred_rf),
              accuracy_score(y_test, y_pred_xgb)]
f1_scores = [f1_score(y_test, y_pred_lr),
             f1_score(y_test, y_pred_rf),
             f1_score(y_test, y_pred_xgb)]

x = range(len(model_names))
width = 0.35
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar([i - width/2 for i in x], accuracies, width, label="Accuracy", color="steelblue")
ax.bar([i + width/2 for i in x], f1_scores, width, label="F1 Score", color="coral")
ax.set_xlabel("Model")
ax.set_ylabel("Score")
ax.set_title("Model Comparison: Accuracy vs F1 Score")
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("model_comparison.png")
print("Saved model_comparison.png")

# ── 9. FEATURE IMPORTANCE ─────────────────────────────────
importances = rf.feature_importances_
indices = np.argsort(importances)[-15:]
feature_names = df.drop(columns=["Churn"]).columns

plt.figure(figsize=(10, 6))
plt.barh(range(15), importances[indices], color="steelblue")
plt.yticks(range(15), [feature_names[i] for i in indices])
plt.xlabel("Importance Score")
plt.title("Top 15 Most Important Features (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Saved feature_importance.png")

# ── 10. ROC CURVE ─────────────────────────────────────────
plt.figure(figsize=(8, 6))
for name, model, color in [
    ("Logistic Regression", lr, "blue"),
    ("Random Forest", rf, "green"),
    ("XGBoost", xgb, "red")
]:
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, color=color, 
             label=f"{name} (AUC = {auc(fpr, tpr):.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
print("Saved roc_curve.png")

print("\nAll done.")
