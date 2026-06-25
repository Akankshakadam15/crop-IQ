import streamlit as st
import pandas as pd
import numpy as np
import joblib, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="CropIQ 🌾", page_icon="🌾", layout="wide")

BASE = os.path.join(os.path.dirname(__file__), '..')

st.markdown("""
<style>
.main-title{font-size:2.5rem;font-weight:700;color:#1D9E75}
.sub-title{font-size:1rem;color:#666;margin-bottom:1rem}
.crop-result{background:linear-gradient(135deg,#1D9E75,#0d6e52);color:white;
             padding:2rem;border-radius:16px;text-align:center;margin:1rem 0}
.feature-tag{background:#e8f5e9;color:#2e7d32;padding:4px 10px;
             border-radius:20px;font-size:.8rem;margin:2px;display:inline-block}
.new-tag{background:#fff3e0;color:#e65100;padding:4px 10px;
         border-radius:20px;font-size:.8rem;margin:2px;display:inline-block;font-weight:bold}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_all():
    model   = joblib.load(f'{BASE}/results/best_svm_model.pkl')
    scaler  = joblib.load(f'{BASE}/results/scaler.pkl')
    le      = joblib.load(f'{BASE}/results/label_encoder.pkl')
    le_soil = joblib.load(f'{BASE}/results/le_soil.pkl')
    le_fert = joblib.load(f'{BASE}/results/le_fertility.pkl')
    return model, scaler, le, le_soil, le_fert

model, scaler, le, le_soil, le_fert = load_all()

SOIL_TYPES = ['Sandy','Loamy','Clay','Silt','Peaty','Chalky','Sandy Loam','Clay Loam']
FERTILITY  = ['Low','Medium','High']
CROP_EMOJI = {
    'rice':'🌾','maize':'🌽','banana':'🍌','mango':'🥭','grapes':'🍇',
    'watermelon':'🍉','muskmelon':'🍈','apple':'🍎','orange':'🍊',
    'papaya':'🧡','coconut':'🥥','cotton':'🤍','coffee':'☕','jute':'🌿',
    'chickpea':'🫘','kidneybeans':'🫘','pigeonpeas':'🫘','mothbeans':'🫘',
    'mungbean':'🫘','blackgram':'🫘','lentil':'🫘','pomegranate':'🍎',
}

st.sidebar.markdown("# 🌾 CropIQ")
st.sidebar.markdown("*Precision Crop Recommendation*")
st.sidebar.markdown("---")
page = st.sidebar.radio("📌 Navigate", [
    "🏠 Home","🔮 Predict Crop","📊 Model Comparison",
    "📈 Dataset Analysis","🧪 Feature Importance","📄 Research Paper Info"
])
st.sidebar.markdown("---")
st.sidebar.info("**Paper:** CropIQ: A Comparative Study of ML Classifiers for Precision Crop Recommendation Using SVM")

# ── HOME ───────────────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown('<p class="main-title">🌾 CropIQ</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">A Comparative Study of ML Classifiers for Precision Crop Recommendation Using SVM</p>', unsafe_allow_html=True)
    st.markdown("---")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("🎯 SVM Accuracy","96.59%")
    c2.metric("🌱 Crops","22")
    c3.metric("📦 Rows","2,200")
    c4.metric("🔢 Features","13")
    c5.metric("🤖 Algorithms","6")
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("📌 About CropIQ")
        st.markdown("""
CropIQ uses **SVM with RBF kernel** + soil health features to recommend crops.
**What makes this UNIQUE:**
- Two datasets merged (Crop + Soil Health)
- Micro-nutrients: **Zinc & Iron** added
- **Soil Type** classification included
- **Organic Carbon & Moisture** features
- **Soil Fertility** as derived feature
- 13 features vs standard 7
        """)
    with col2:
        st.subheader("🔢 Features Used")
        st.markdown("**Original 7 Features:**")
        for f in ['N (Nitrogen)','P (Phosphorus)','K (Potassium)','Temperature','Humidity','pH','Rainfall']:
            st.markdown(f'<span class="feature-tag">{f}</span>', unsafe_allow_html=True)
        st.markdown("<br>**6 New Unique Features:**", unsafe_allow_html=True)
        for f in ['Organic Carbon 🆕','Moisture % 🆕','Zinc 🆕','Iron 🆕','Soil Type 🆕','Soil Fertility 🆕']:
            st.markdown(f'<span class="new-tag">{f}</span>', unsafe_allow_html=True)

# ── PREDICT ────────────────────────────────────────────────────
elif page == "🔮 Predict Crop":
    st.title("🔮 Predict Best Crop")
    st.markdown("Enter soil + climate + micro-nutrient values")
    st.markdown("---")
    col1,col2,col3 = st.columns(3)
    with col1:
        st.subheader("🌱 Soil Nutrients")
        N    = st.slider("Nitrogen (N) kg/ha",   0,   140,  80)
        P    = st.slider("Phosphorus (P) kg/ha", 5,   145,  50)
        K    = st.slider("Potassium (K) kg/ha",  5,   205,  50)
        ph   = st.slider("pH Value",             3.5,  9.0, 6.5)
    with col2:
        st.subheader("🌤️ Climate")
        temp = st.slider("Temperature (°C)",  8.0,  43.0, 25.0)
        hum  = st.slider("Humidity (%)",     14.0,  99.0, 70.0)
        rain = st.slider("Rainfall (mm)",    20.0, 298.0, 100.0)
        st.subheader("🪨 Soil Health")
        soil_type = st.selectbox("Soil Type", SOIL_TYPES)
        fertility = st.selectbox("Soil Fertility", FERTILITY)
    with col3:
        st.subheader("🔬 Micro-Nutrients (NEW)")
        org_carbon = st.slider("Organic Carbon (%)", 0.1, 3.5, 1.5)
        moisture   = st.slider("Moisture (%)",      10.0,80.0,40.0)
        zinc       = st.slider("Zinc (mg/kg) 🆕",   0.5, 5.0, 2.0)
        iron       = st.slider("Iron (mg/kg) 🆕",   2.0,20.0,10.0)
    st.markdown("---")
    if st.button("🌾 Predict Best Crop", use_container_width=True):
        soil_enc = le_soil.transform([soil_type])[0]
        fert_enc = le_fert.transform([fertility])[0]
        inp = np.array([[N,P,K,temp,hum,ph,rain,org_carbon,moisture,zinc,iron,soil_enc,fert_enc]])
        crop = le.inverse_transform(model.predict(scaler.transform(inp)))[0]
        emoji = CROP_EMOJI.get(crop,'🌱')
        st.markdown(f'<div class="crop-result"><h1>{emoji}</h1><h2>Recommended: {crop.upper()}</h2><p>SVM (RBF) — 13 Features</p></div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Crop", crop.capitalize())
        c2.metric("Soil Type", soil_type)
        c3.metric("Fertility", fertility)
        c4.metric("pH", ph)
        st.info(f"Based on {soil_type} soil with {fertility} fertility & Zinc:{zinc}, Iron:{iron} → **{crop}** is recommended!")

# ── MODEL COMPARISON ───────────────────────────────────────────
elif page == "📊 Model Comparison":
    st.title("📊 Algorithm Comparison")
    st.markdown("*13 features: 7 original + 6 new soil health features*")
    st.markdown("---")
    results = {
        "Algorithm":         ["SVM (RBF) ⭐","Random Forest","Decision Tree","Naive Bayes","Logistic Regression","KNN"],
        "Test Accuracy (%)": [96.59, 99.55, 99.55, 99.55, 98.41, 90.45],
        "CV Accuracy (%)":   [96.88, 99.72, 99.09, 99.15, 97.27, 88.41],
        "F1-Score (%)":      [96.52, 99.54, 99.54, 99.54, 98.37, 90.14],
    }
    df_r = pd.DataFrame(results)
    st.dataframe(df_r, use_container_width=True)
    st.markdown("---")
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    colors = ['#1D9E75' if 'SVM' in a else '#B5D4F4' for a in df_r['Algorithm']]
    axes[0].bar(df_r['Algorithm'], df_r['Test Accuracy (%)'], color=colors, edgecolor='white')
    axes[0].set_ylim(85,102); axes[0].set_title('Test Accuracy (%)'); axes[0].tick_params(axis='x',rotation=20)
    x = range(len(df_r))
    axes[1].bar([i-.2 for i in x], df_r['Test Accuracy (%)'], .4, label='Accuracy', color='#1D9E75')
    axes[1].bar([i+.2 for i in x], df_r['F1-Score (%)'],      .4, label='F1-Score',  color='#B5D4F4')
    axes[1].set_ylim(85,103); axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(df_r['Algorithm'],rotation=20); axes[1].legend()
    axes[1].set_title('Accuracy vs F1-Score')
    plt.tight_layout(); st.pyplot(fig)
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.success("✅ **SVM Advantages:**\n- Robust generalization\n- Handles high-dimensional features\n- RBF kernel for non-linear data\n- Well-defined decision boundary")
    with col2:
        st.warning("⚠️ **Research Novelty:**\n- 13 features vs standard 7\n- Micro-nutrients added (Zinc, Iron)\n- Soil Type + Fertility integrated\n- 6-algorithm comparison\n- Streamlit deployment")

# ── DATASET ANALYSIS ───────────────────────────────────────────
elif page == "📈 Dataset Analysis":
    st.title("📈 Dataset Analysis")
    st.markdown("---")
    data_path = f'{BASE}/data/CropIQ_merged_dataset.csv'
    if not os.path.exists(data_path):
        data_path = f'{BASE}/data/Crop_recommendation.csv'
    df = pd.read_csv(data_path)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Rows", df.shape[0]); c2.metric("Features", df.shape[1]-1)
    c3.metric("Crops", df['label'].nunique()); c4.metric("Missing", df.isnull().sum().sum())
    st.markdown("---")
    tab1,tab2,tab3 = st.tabs(["📋 Preview","📊 Distributions","🔥 Correlation"])
    with tab1:
        st.dataframe(df.head(15), use_container_width=True)
        st.dataframe(df.describe(), use_container_width=True)
    with tab2:
        fig,ax = plt.subplots(figsize=(13,4))
        df['label'].value_counts().plot(kind='bar',color='#1D9E75',edgecolor='white',ax=ax)
        ax.set_title('Crop Distribution'); plt.xticks(rotation=45,ha='right'); plt.tight_layout(); st.pyplot(fig)
        if 'soil_type' in df.columns:
            fig2,axes = plt.subplots(1,2,figsize=(12,4))
            df['soil_type'].value_counts().plot(kind='pie',autopct='%1.1f%%',ax=axes[0]); axes[0].set_title('Soil Type')
            df['soil_fertility'].value_counts().plot(kind='bar',color=['#e74c3c','#f39c12','#2ecc71'],ax=axes[1]); axes[1].set_title('Soil Fertility')
            plt.tight_layout(); st.pyplot(fig2)
    with tab3:
        num_cols = df.select_dtypes(include=np.number).columns
        fig,ax = plt.subplots(figsize=(10,8))
        sns.heatmap(df[num_cols].corr(),annot=True,fmt='.2f',cmap='YlGn',ax=ax)
        ax.set_title('Correlation Heatmap (13 Features)'); plt.tight_layout(); st.pyplot(fig)

# ── FEATURE IMPORTANCE ─────────────────────────────────────────
elif page == "🧪 Feature Importance":
    st.title("🧪 Feature Importance")
    st.markdown("*Which features contribute most?*")
    st.markdown("---")
    from sklearn.ensemble import RandomForestClassifier
    data_path = f'{BASE}/data/CropIQ_merged_dataset.csv'
    if not os.path.exists(data_path):
        st.warning("Merged dataset not found!"); st.stop()
    df = pd.read_csv(data_path)
    from sklearn.preprocessing import LabelEncoder as LE
    df['soil_type_enc']      = LE().fit_transform(df['soil_type'])
    df['soil_fertility_enc'] = LE().fit_transform(df['soil_fertility'])
    features = ['N','P','K','temperature','humidity','ph','rainfall','organic_carbon','moisture','zinc','iron','soil_type_enc','soil_fertility_enc']
    labels   = ['Nitrogen','Phosphorus','Potassium','Temperature','Humidity','pH','Rainfall','Organic Carbon 🆕','Moisture 🆕','Zinc 🆕','Iron 🆕','Soil Type 🆕','Soil Fertility 🆕']
    X = df[features]; y = LE().fit_transform(df['label'])
    rf = RandomForestClassifier(n_estimators=100,random_state=42); rf.fit(X,y)
    imp_df = pd.DataFrame({'Feature':labels,'Importance':rf.feature_importances_}).sort_values('Importance',ascending=True)
    fig,ax = plt.subplots(figsize=(9,7))
    colors = ['#f39c12' if '🆕' in f else '#1D9E75' for f in imp_df['Feature']]
    ax.barh(imp_df['Feature'],imp_df['Importance'],color=colors,edgecolor='white')
    ax.set_title('Feature Importance (Random Forest)',fontsize=13)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#1D9E75',label='Original'),Patch(color='#f39c12',label='New 🆕')])
    plt.tight_layout(); st.pyplot(fig)
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.success("**Top Features:**\n- Rainfall, Humidity, Temperature dominant\n- Organic Carbon adds new info\n- Soil Type differentiates clay crops")
    with col2:
        st.info("**New Features Impact:**\n- Zinc & Iron identify micro-nutrient sensitive crops\n- Soil Fertility = derived summary\n- Moisture reduces crop overlap")

# ── RESEARCH PAPER INFO ────────────────────────────────────────
elif page == "📄 Research Paper Info":
    st.title("📄 Research Paper Info")
    st.markdown("---")
    st.subheader("📌 Paper Title")
    st.info("**CropIQ: A Comparative Study of ML Classifiers for Precision Crop Recommendation Using SVM**")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("📋 Paper Structure")
        for s,c in {
            "Abstract":"Problem, Method, Results (96.59% SVM)",
            "1. Introduction":"Agriculture + ML role",
            "2. Literature Review":"Existing papers, gaps",
            "3. Dataset":"Kaggle + Soil Health — 13 features",
            "4. Methodology":"SVM, preprocessing, algorithms",
            "5. Results":"Accuracy table, confusion matrix",
            "6. Conclusion":"Findings, future scope"
        }.items():
            st.markdown(f"**{s}:** {c}")
    with col2:
        st.subheader("🆕 Novelty")
        st.success("1. Dual dataset — Crop + Soil Health\n2. Zinc & Iron micro-nutrients added\n3. 13 features vs standard 7\n4. 6-algorithm comparison\n5. Streamlit app deployment\n6. Soil Type + Fertility features")
    st.markdown("---")
    st.subheader("🎯 Target Journals")
    st.dataframe(pd.DataFrame([
        ["IRJET",          "Fast, free, easy",              "⭐⭐⭐"],
        ["IJARCCE",        "Agri + CS, affordable",         "⭐⭐⭐"],
        ["IEEE Access",    "High credibility, open access", "⭐⭐⭐⭐⭐"],
        ["Springer Agri",  "Reputed journal",               "⭐⭐⭐⭐"],
        ["Sci. Reports",   "Nature — top tier",             "⭐⭐⭐⭐⭐"],
    ], columns=["Journal","Notes","Rating"]), use_container_width=True)
    st.markdown("---")
    st.subheader("📊 Results for Abstract")
    st.code("""
SVM (RBF)           — Acc: 96.59% | CV: 96.88% | F1: 96.52%
Random Forest       — Acc: 99.55% | CV: 99.72% | F1: 99.54%
Decision Tree       — Acc: 99.55% | CV: 99.09% | F1: 99.54%
Naive Bayes         — Acc: 99.55% | CV: 99.15% | F1: 99.54%
Logistic Regression — Acc: 98.41% | CV: 97.27% | F1: 98.37%
KNN                 — Acc: 90.45% | CV: 88.41% | F1: 90.14%

Dataset: 2200 samples | 22 crops | 13 features
New: Organic Carbon, Moisture, Zinc, Iron, Soil Type, Soil Fertility
    """)
