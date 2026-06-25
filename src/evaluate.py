import pandas as pd, numpy as np, joblib, os, sys
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.append(os.path.dirname(__file__))
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from preprocess import load_data, preprocess

df = load_data("data/Crop_recommendation.csv")
X_train, X_test, y_train, y_test, scaler, le = preprocess(df)

svm = joblib.load("results/best_svm_model.pkl")
y_pred = svm.predict(X_test)

print("=" * 60)
print("SVM Classification Report")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=le.classes_))

acc = svm.score(X_test, y_test) * 100
f1 = f1_score(y_test, y_pred, average='weighted') * 100
precision = precision_score(y_test, y_pred, average='weighted') * 100
recall = recall_score(y_test, y_pred, average='weighted') * 100
print(f"Accuracy  : {acc:.2f}%")
print(f"F1-Score  : {f1:.2f}%")
print(f"Precision : {precision:.2f}%")
print(f"Recall    : {recall:.2f}%")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(14, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('SVM Confusion Matrix — Crop Recommendation')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=150)
print("Confusion matrix saved to results/confusion_matrix.png")
