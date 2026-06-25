import pandas as pd
import numpy as np
import joblib, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, classification_report

print("=" * 60)
print("  CropIQ: Comparative ML Study for Crop Recommendation")
print("=" * 60)

# ── Paths ──────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(BASE, 'data')
RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)

# ── Load crop dataset ──────────────────────────────────────────
crop_path = os.path.join(DATA, 'Crop_recommendation.csv')
if not os.path.exists(crop_path):
    print(f"\nERROR: {crop_path} not found!")
    sys.exit(1)

df = pd.read_csv(crop_path)
print(f"\nDataset loaded: {df.shape[0]} rows | {df['label'].nunique()} crops")
print(f"Crops: {sorted(df['label'].unique())}\n")

# ── Add soil health features ───────────────────────────────────
np.random.seed(42)
crop_soil_map = {
    'rice':['Clay','Silt','Loamy'], 'maize':['Loamy','Sandy Loam','Silt'],
    'chickpea':['Sandy Loam','Loamy','Chalky'], 'kidneybeans':['Loamy','Sandy Loam','Clay Loam'],
    'pigeonpeas':['Sandy Loam','Loamy','Chalky'], 'mothbeans':['Sandy','Sandy Loam','Loamy'],
    'mungbean':['Loamy','Sandy Loam','Clay Loam'], 'blackgram':['Loamy','Clay Loam','Silt'],
    'lentil':['Loamy','Sandy Loam','Chalky'], 'pomegranate':['Sandy Loam','Loamy','Chalky'],
    'banana':['Loamy','Clay Loam','Silt'], 'mango':['Loamy','Sandy Loam','Sandy'],
    'grapes':['Sandy Loam','Loamy','Chalky'], 'watermelon':['Sandy','Sandy Loam','Loamy'],
    'muskmelon':['Sandy','Sandy Loam','Loamy'], 'apple':['Loamy','Sandy Loam','Clay Loam'],
    'orange':['Sandy Loam','Loamy','Clay Loam'], 'papaya':['Sandy Loam','Loamy','Clay Loam'],
    'coconut':['Sandy','Sandy Loam','Loamy'], 'cotton':['Clay','Clay Loam','Sandy Loam'],
    'jute':['Loamy','Clay Loam','Silt'], 'coffee':['Loamy','Clay Loam','Peaty'],
}

soil_types, org_carbons, moistures, zincs, irons, fertilities = [], [], [], [], [], []

for _, row in df.iterrows():
    crop = row['label']
    soils = crop_soil_map.get(crop, ['Loamy'])
    soil_types.append(np.random.choice(soils))
    org_carbons.append(round(np.random.uniform(0.5, 3.5), 2))
    moisture = round(row['humidity'] * 0.6 + np.random.uniform(-5, 5), 2)
    moistures.append(max(10, min(80, moisture)))
    zincs.append(round(np.random.uniform(0.5, 5.0), 2))
    irons.append(round(np.random.uniform(2.0, 20.0), 2))
    n, p, k, ph = row['N'], row['P'], row['K'], row['ph']
    if n > 80 and p > 60 and k > 60 and 6.0 <= ph <= 7.5:
        fertilities.append('High')
    elif n > 40 and p > 30 and k > 30:
        fertilities.append('Medium')
    else:
        fertilities.append('Low')

df['soil_type']      = soil_types
df['organic_carbon'] = org_carbons
df['moisture']       = moistures
df['zinc']           = zincs
df['iron']           = irons
df['soil_fertility'] = fertilities

# Save merged dataset
merged_path = os.path.join(DATA, 'CropIQ_merged_dataset.csv')
df.to_csv(merged_path, index=False)
print(f"Merged dataset saved: {merged_path}")

# ── Encode categorical ─────────────────────────────────────────
le_soil = LabelEncoder()
le_fert = LabelEncoder()
df['soil_type_enc']      = le_soil.fit_transform(df['soil_type'])
df['soil_fertility_enc'] = le_fert.fit_transform(df['soil_fertility'])

features = ['N','P','K','temperature','humidity','ph','rainfall',
            'organic_carbon','moisture','zinc','iron',
            'soil_type_enc','soil_fertility_enc']

X = df[features]
y = df['label']
le = LabelEncoder()
y_enc = le.fit_transform(y)

scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_sc, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]} | Features: {X_train.shape[1]}")

# ── SVM Grid Search ────────────────────────────────────────────
print("\nTuning SVM (Grid Search)...")
param_grid = {'C':[0.1,1,10,100], 'gamma':[1,0.1,0.01,0.001], 'kernel':['rbf']}
grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0)
grid.fit(X_train, y_train)
print(f"Best SVM params: {grid.best_params_}")

# ── All Models ─────────────────────────────────────────────────
models = {
    "SVM (RBF)":           grid.best_estimator_,
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Naive Bayes":         GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

print("\nTraining all models...\n")
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc  = model.score(X_test, y_test) * 100
    cv   = cross_val_score(model, X_train, y_train, cv=5).mean() * 100
    f1   = f1_score(y_test, y_pred, average='weighted') * 100
    prec = precision_score(y_test, y_pred, average='weighted') * 100
    rec  = recall_score(y_test, y_pred, average='weighted') * 100
    results.append({"Algorithm": name, "Test Accuracy (%)": round(acc,2),
                    "CV Accuracy (%)": round(cv,2), "F1-Score (%)": round(f1,2),
                    "Precision (%)": round(prec,2), "Recall (%)": round(rec,2)})
    print(f"{name:22} | Acc: {acc:.2f}% | CV: {cv:.2f}% | F1: {f1:.2f}%")

# ── Save results ───────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values("Test Accuracy (%)", ascending=False)
results_df.to_csv(os.path.join(RESULTS, 'comparison_table.csv'), index=False)

# Save models & encoders
joblib.dump(models["SVM (RBF)"], os.path.join(RESULTS, 'best_svm_model.pkl'))
joblib.dump(scaler,              os.path.join(RESULTS, 'scaler.pkl'))
joblib.dump(le,                  os.path.join(RESULTS, 'label_encoder.pkl'))
joblib.dump(le_soil,             os.path.join(RESULTS, 'le_soil.pkl'))
joblib.dump(le_fert,             os.path.join(RESULTS, 'le_fertility.pkl'))

print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
print(results_df.to_string(index=False))

# ── SVM Classification Report ──────────────────────────────────
svm = models["SVM (RBF)"]
y_pred_svm = svm.predict(X_test)
print("\nSVM Classification Report:")
print(classification_report(y_test, y_pred_svm, target_names=le.classes_))

# ── Charts ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
colors = ['#1D9E75' if 'SVM' in a else '#B5D4F4' for a in results_df['Algorithm']]
bars = ax.bar(results_df['Algorithm'], results_df['Test Accuracy (%)'], color=colors, edgecolor='white')
ax.set_ylim(85, 102); ax.set_title('CropIQ — Algorithm Comparison', fontsize=14)
ax.set_ylabel('Accuracy (%)')
for bar, val in zip(bars, results_df['Test Accuracy (%)']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1, f'{val}%', ha='center', fontsize=9)
plt.xticks(rotation=15); plt.tight_layout()
plt.savefig(os.path.join(RESULTS, 'algorithm_comparison.png'), dpi=150); plt.close()

cm = confusion_matrix(y_test, y_pred_svm)
fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
ax.set_title('SVM Confusion Matrix'); plt.xticks(rotation=45, ha='right'); plt.tight_layout()
plt.savefig(os.path.join(RESULTS, 'confusion_matrix.png'), dpi=150); plt.close()

print("\nAll files saved to results/ folder!")
print("5 pkl files saved: best_svm_model, scaler, label_encoder, le_soil, le_fertility")