import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/Crop_recommendation.csv")
results = pd.read_csv("results/comparison_table.csv")

# 1. Algorithm Comparison Bar Chart
plt.figure(figsize=(10, 5))
colors = ['#1D9E75' if 'SVM' in a else '#B5D4F4' for a in results['Algorithm']]
bars = plt.bar(results['Algorithm'], results['Test Accuracy (%)'], color=colors, edgecolor='white')
plt.ylim(80, 100)
plt.title('Algorithm Comparison — Test Accuracy (%)', fontsize=14)
plt.ylabel('Accuracy (%)')
plt.xticks(rotation=15)
for bar, val in zip(bars, results['Test Accuracy (%)']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('results/algorithm_comparison.png', dpi=150)
print("Algorithm comparison chart saved")

# 2. Correlation Heatmap
plt.figure(figsize=(9, 7))
corr = df.drop('label', axis=1).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='YlGn', square=True)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('results/correlation_heatmap.png', dpi=150)
print("Correlation heatmap saved")

# 3. Crop Distribution
plt.figure(figsize=(12, 5))
df['label'].value_counts().plot(kind='bar', color='#1D9E75', edgecolor='white')
plt.title('Crop Class Distribution')
plt.xlabel('Crop')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('results/crop_distribution.png', dpi=150)
print("Crop distribution chart saved")
