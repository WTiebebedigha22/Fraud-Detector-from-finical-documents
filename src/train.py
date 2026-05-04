import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import load_data, preprocess_data, split_and_balance

from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

os.makedirs("outputs", exist_ok=True)


# 1. LOAD DATA
data_path = "data/onlinefraud.csv"
df = load_data(data_path)


# 2. PREPROCESS
df = preprocess_data(df)


# OPTIONAL: reduce dataset size for speed (recommended on laptop)
df = df.sample(n=300000, random_state=42)


# 3. SPLIT + BALANCE
X_train, X_test, y_train, y_test = split_and_balance(df, target_column="isFraud")


# 4. MODEL (XGBOOST)
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",   # faster training
    eval_metric="logloss",
    random_state=42
)


# 5. TRAIN
model.fit(X_train, y_train)


# 6. PREDICTIONS
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.5).astype(int)


# 7. EVALUATION
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

roc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {roc:.4f}")


# 8. CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix (XGBoost)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.close()


# 9. ROC CURVE
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc:.3f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (XGBoost)")
plt.legend()
plt.savefig("outputs/roc_curve.png")
plt.close()


# 10. FEATURE IMPORTANCE
plt.figure()
sns.barplot(
    x=model.feature_importances_,
    y=X_train.columns
)
plt.title("Feature Importance (XGBoost)")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.close()


# 11. SAVE MODEL
model.save_model("outputs/xgboost_model.json")

print("\nTraining complete. Outputs saved in /outputs folder.")