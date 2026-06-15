# =============================================================================
# COGNIFYZ ML INTERNSHIP - TASK 3: Cuisine Classification
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             classification_report, confusion_matrix)

warnings.filterwarnings('ignore')

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_PATH  = 'zomato.csv'
OUTPUT_FOLDER = 'outputs_task3'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =============================================================================
# STEP 1: LOAD DATASET
# =============================================================================
print("="*60)
print("STEP 1: Loading Dataset")
print("="*60)

df = pd.read_csv(DATASET_PATH, encoding='latin-1')
print(f"✅ Loaded! Shape: {df.shape[0]} rows × {df.shape[1]} columns")

# =============================================================================
# STEP 2: PREPROCESSING
# =============================================================================
print("\n" + "="*60)
print("STEP 2: Preprocessing")
print("="*60)

# Fill missing values
df['Cuisines'].fillna('Unknown', inplace=True)
df.dropna(inplace=True)

# Remove unrated restaurants
df = df[df['Aggregate rating'] > 0].copy()
df.reset_index(drop=True, inplace=True)
print(f"✅ After cleaning: {len(df)} restaurants")

# Keep only the FIRST cuisine (some have multiple like 'Indian, Chinese')
df['Primary_Cuisine'] = df['Cuisines'].apply(lambda x: x.split(',')[0].strip())

# Keep top 10 cuisines only (for better classification)
top_cuisines = df['Primary_Cuisine'].value_counts().head(10).index
df = df[df['Primary_Cuisine'].isin(top_cuisines)].copy()
df.reset_index(drop=True, inplace=True)
print(f"✅ Keeping Top 10 Cuisines. Remaining rows: {len(df)}")
print(f"   Cuisines: {list(top_cuisines)}")

# =============================================================================
# STEP 3: FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*60)
print("STEP 3: Feature Engineering")
print("="*60)

le_city   = LabelEncoder()
le_table  = LabelEncoder()
le_online = LabelEncoder()
le_target = LabelEncoder()

df['City_encoded']   = le_city.fit_transform(df['City'].astype(str))
df['Table_encoded']  = le_table.fit_transform(df['Has Table booking'].astype(str))
df['Online_encoded'] = le_online.fit_transform(df['Has Online delivery'].astype(str))

# Target variable
df['Cuisine_label'] = le_target.fit_transform(df['Primary_Cuisine'])

# Features
FEATURES = [
    'City_encoded',
    'Price range',
    'Aggregate rating',
    'Votes',
    'Average Cost for two',
    'Table_encoded',
    'Online_encoded'
]
TARGET = 'Cuisine_label'

X = df[FEATURES]
y = df[TARGET]

print(f"✅ Features: {FEATURES}")
print(f"✅ Target classes: {list(le_target.classes_)}")

# =============================================================================
# STEP 4: TRAIN/TEST SPLIT
# =============================================================================
print("\n" + "="*60)
print("STEP 4: Train/Test Split")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Training samples : {X_train.shape[0]}")
print(f"✅ Testing  samples : {X_test.shape[0]}")

# =============================================================================
# STEP 5: TRAIN MODELS
# =============================================================================
print("\n" + "="*60)
print("STEP 5: Training Models")
print("="*60)

models = {
    'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree'       : DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest'       : RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n🔄 Training: {name} ...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    results[name] = {
        'Accuracy'  : round(acc,  4),
        'Precision' : round(prec, 4),
        'Recall'    : round(rec,  4),
        'F1 Score'  : round(f1,   4)
    }

    print(f"   ✅ Accuracy  : {acc:.4f}")
    print(f"   ✅ Precision : {prec:.4f}")
    print(f"   ✅ Recall    : {rec:.4f}")
    print(f"   ✅ F1 Score  : {f1:.4f}")

# =============================================================================
# STEP 6: COMPARE MODELS
# =============================================================================
print("\n" + "="*60)
print("STEP 6: Model Comparison")
print("="*60)

results_df = pd.DataFrame(results).T
print("\n📊 Model Performance Summary:")
print(results_df.to_string())

best_model_name = results_df['Accuracy'].idxmax()
print(f"\n🏆 Best Model: {best_model_name} (Accuracy = {results_df.loc[best_model_name,'Accuracy']})")

# Plot: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

bars1 = axes[0].bar(results_df.index, results_df['Accuracy'],
                    color=colors, edgecolor='black', width=0.5)
axes[0].set_title('Model Comparison – Accuracy', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0, 1.1)
for bar, val in zip(bars1, results_df['Accuracy']):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')

bars2 = axes[1].bar(results_df.index, results_df['F1 Score'],
                    color=colors, edgecolor='black', width=0.5)
axes[1].set_title('Model Comparison – F1 Score', fontsize=13, fontweight='bold')
axes[1].set_ylabel('F1 Score')
axes[1].set_ylim(0, 1.1)
for bar, val in zip(bars2, results_df['F1 Score']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_FOLDER}/model_comparison.png', dpi=150)
plt.show()
print(f"✅ Saved → {OUTPUT_FOLDER}/model_comparison.png")

# =============================================================================
# STEP 7: CONFUSION MATRIX
# =============================================================================
print("\n" + "="*60)
print("STEP 7: Confusion Matrix (Best Model)")
print("="*60)

best_model  = models[best_model_name]
y_pred_best = best_model.predict(X_test)
cm          = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_target.classes_,
            yticklabels=le_target.classes_)
plt.title(f'Confusion Matrix – {best_model_name}', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Cuisine')
plt.ylabel('Actual Cuisine')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{OUTPUT_FOLDER}/confusion_matrix.png', dpi=150)
plt.show()
print(f"✅ Saved → {OUTPUT_FOLDER}/confusion_matrix.png")

# =============================================================================
# STEP 8: CLASSIFICATION REPORT
# =============================================================================
print("\n" + "="*60)
print("STEP 8: Classification Report (Best Model)")
print("="*60)

report = classification_report(
    y_test, y_pred_best,
    target_names=le_target.classes_,
    zero_division=0
)
print(report)

# =============================================================================
# STEP 9: FEATURE IMPORTANCE
# =============================================================================
print("\n" + "="*60)
print("STEP 9: Feature Importance (Random Forest)")
print("="*60)

rf_model    = models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=FEATURES)
importances_sorted = importances.sort_values(ascending=True)

plt.figure(figsize=(9, 5))
colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(importances_sorted)))
importances_sorted.plot(kind='barh', color=colors_fi)
plt.title('Feature Importance – Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig(f'{OUTPUT_FOLDER}/feature_importance.png', dpi=150)
plt.show()
print(f"✅ Saved → {OUTPUT_FOLDER}/feature_importance.png")

# =============================================================================
# STEP 10: CUISINE DISTRIBUTION
# =============================================================================
print("\n" + "="*60)
print("STEP 10: Cuisine Distribution")
print("="*60)

# Plot: Top 10 Cuisine Count
plt.figure(figsize=(12, 5))
cuisine_counts = df['Primary_Cuisine'].value_counts()
sns.barplot(x=cuisine_counts.values, y=cuisine_counts.index, palette='viridis')
plt.title('Top 10 Cuisines – Restaurant Count', fontsize=14, fontweight='bold')
plt.xlabel('Number of Restaurants')
plt.tight_layout()
plt.savefig(f'{OUTPUT_FOLDER}/cuisine_distribution.png', dpi=150)
plt.show()
print(f"✅ Saved → {OUTPUT_FOLDER}/cuisine_distribution.png")

# Plot: Average Rating per Cuisine
plt.figure(figsize=(12, 5))
cuisine_rating = df.groupby('Primary_Cuisine')['Aggregate rating'].mean().sort_values(ascending=False)
sns.barplot(x=cuisine_rating.values, y=cuisine_rating.index, palette='RdYlGn')
plt.title('Average Rating per Cuisine', fontsize=14, fontweight='bold')
plt.xlabel('Average Rating')
plt.tight_layout()
plt.savefig(f'{OUTPUT_FOLDER}/cuisine_avg_rating.png', dpi=150)
plt.show()
print(f"✅ Saved → {OUTPUT_FOLDER}/cuisine_avg_rating.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "="*60)
print("✅ TASK 3 COMPLETE – FINAL SUMMARY")
print("="*60)
print(f"  Dataset          : {DATASET_PATH}")
print(f"  Total Restaurants: {len(df)}")
print(f"  Cuisines         : {list(le_target.classes_)}")
print(f"  Best Model       : {best_model_name}")
print(f"  Accuracy         : {results[best_model_name]['Accuracy']}")
print(f"  F1 Score         : {results[best_model_name]['F1 Score']}")
print(f"  Precision        : {results[best_model_name]['Precision']}")
print(f"  Recall           : {results[best_model_name]['Recall']}")
print(f"\n  📁 All plots saved in → ./{OUTPUT_FOLDER}/")
print("="*60)