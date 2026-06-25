# CropIQ 🌾
### A Comparative Study of ML Classifiers for Precision Crop Recommendation Using SVM

## 📌 About

CropIQ is an **advanced machine learning project** that recommends the best crop based on soil parameters, climate data, and micro-nutrients. It compares **6 ML algorithms** with SVM (RBF kernel) as the proposed model, enhanced with **Explainable AI (SHAP), Disease Risk Assessment, Market Price Intelligence, Crop Calendar, and Fertilizer Recommendations**.

**Paper Title:**
> *"CropIQ: An Advanced ML-Based Precision Crop Recommendation System with Explainable AI, Disease Risk Assessment, and Market Intelligence Using SVM"*

---

## 🎯 Key Results

| Algorithm | Test Accuracy | CV Accuracy | F1-Score |
|-----------|:---:|:---:|:---:|
| **SVM (RBF) ⭐** | **99.32%** | **98.12%** | **99.32%** |
| Random Forest | 99.55% | 99.72% | 99.55% |
| Naive Bayes | 99.09% | 98.69% | 99.10% |
| Decision Tree | 97.95% | 98.64% | 97.94% |
| Logistic Regression | 97.95% | 96.59% | 97.95% |
| KNN | 85.23% | 85.28% | 84.84% |

> ⭐ SVM is the proposed model — best cross-validation stability across all 22 crop classes.

---

## 🆕 What Makes CropIQ Unique?

###  Features (7)
| Feature | Description |
|---------|-------------|
| N | Nitrogen content (kg/ha) |
| P | Phosphorus content (kg/ha) |
| K | Potassium content (kg/ha) |
| Temperature | Atmospheric temperature (°C) |
| Humidity | Relative humidity (%) |
| pH | Soil pH value |
| Rainfall | Annual rainfall (mm) |
| Organic Carbon | Soil health indicator |
| Moisture % | Soil water content |
| Zinc (mg/kg) | Micro-nutrient — first time in crop recommendation |
| Iron (mg/kg) | Micro-nutrient — first time in crop recommendation |
| Soil Type | Sandy, Loamy, Clay, Silt, etc. |
| Soil Fertility | Low / Medium / High — derived feature |

### Advanced Modules (6) 🔥
| Module | Description |
|--------|-------------|
| 🎯 Top-3 Crops | Confidence % for top 3 recommended crops |
| 🧠 SHAP XAI | Feature-wise explanation — "Why this crop?" |
| 🦠 Disease Risk | Blight, Rust, Mold risk % based on weather |
| 💰 Market Price | ₹/quintal MSP for recommended crops |
| 📅 Crop Calendar | Sowing, Harvest, Season, Duration |
| 🌿 Fertilizer | NPK recommendation based on soil fertility |

---

## 🗂️ Project Structure

```
CropIQ/
├── data/
│   ├── Crop_recommendation.csv      ← Kaggle dataset
│   └── CropIQ_merged_dataset.csv    ← Merged 13-feature dataset
├── src/
│   ├── train.py                     ← Train all 6 ML models
│   ├── preprocess.py                ← Data cleaning & scaling
│   ├── evaluate.py                  ← Metrics & confusion matrix
│   └── visualize.py                 ← Charts & graphs
├── results/
│   ├── best_svm_model.pkl           ← Trained SVM model
│   ├── scaler.pkl                   ← StandardScaler (13 features)
│   ├── label_encoder.pkl            ← Crop label encoder
│   ├── le_soil.pkl                  ← Soil type encoder
│   ├── le_fertility.pkl             ← Soil fertility encoder
│   ├── comparison_table.csv         ← Algorithm comparison results
│   ├── algorithm_comparison.png     ← Bar chart
│   └── confusion_matrix.png         ← SVM confusion matrix
├── docs/
│   └── paper_outline.md             ← Research paper structure
├── app.py                           ← Streamlit web application
├── requirements.txt                 ← Python dependencies
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Clone the repository
```bash
git clone https://github.com/yourusername/CropIQ.git
cd CropIQ
```

### Step 2 — Create virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Add dataset
Download from: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
Place `Crop_recommendation.csv` in `data/` folder

### Step 5 — Train models
```bash
python src/train.py
```

### Step 6 — Run the app
```bash
streamlit run app.py
```

Open browser: `http://localhost:8501`

---

## 📊 Datasets Used

| Dataset | Source | Rows | Features |
|---------|--------|------|----------|
| Crop Recommendation | Kaggle | 2,200 | 7 |
| Soil Health (merged) | Generated from soil parameters | 2,200 | 6 new |
| **CropIQ Merged** | **Combined** | **2,200** | **13** |

---

## 🤖 Algorithms Compared

| Algorithm | Type | Role |
|-----------|------|------|
| SVM (RBF kernel) | Kernel-based | ⭐ Proposed Model |
| Random Forest | Ensemble | Comparison |
| Naive Bayes | Probabilistic | Comparison |
| Decision Tree | Tree-based | Comparison |
| Logistic Regression | Linear | Comparison |
| KNN | Instance-based | Comparison |

---

## 🌾 Supported Crops (22)

Apple, Banana, Blackgram, Chickpea, Coconut, Coffee, Cotton, Grapes, Jute, Kidneybeans, Lentil, Maize, Mango, Mothbeans, Mungbean, Muskmelon, Orange, Papaya, Pigeonpeas, Pomegranate, Rice, Watermelon

---

## 📄 Research Paper

**Title:** CropIQ: An Advanced ML-Based Precision Crop Recommendation System with Explainable AI, Disease Risk Assessment, and Market Intelligence Using SVM

**Target Journals:**
- IRJET (Fast publish, affordable)
- IJARCCE (Agriculture + CS)
- IEEE Access (High credibility)
- Computers & Electronics in Agriculture (Best fit — Elsevier)
- Scientific Reports (Nature)

**8 Novelty Contributions:**
1. Dual dataset integration (Crop + Soil Health)
2. Zinc & Iron micro-nutrients added (first time)
3. 13 features vs standard 7
4. 6-algorithm comprehensive comparison
5. SHAP Explainability (XAI)
6. Disease Risk Assessment module
7. Market Price Intelligence (₹/quintal)
8. Crop Calendar + Fertilizer Recommendation

---