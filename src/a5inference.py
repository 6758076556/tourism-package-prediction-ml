import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ===========================================
# 0. Define the same custom loss used in training
# ===========================================
def weighted_binary_crossentropy(y_true, y_pred, pos_weight=1.5):
    """
    Weighted binary crossentropy loss for imbalanced datasets.
    Applies higher weight to positive class errors.

    pos_weight > 1.0 = ให้ความสำคัญกับ class 1 (ProdTaken=1) มากขึ้น
    """
    y_true = tf.cast(y_true, tf.float32)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    weights = y_true * (pos_weight - 1.0) + 1.0  # y=1 -> pos_weight, y=0 -> 1
    weighted_bce = bce * weights
    return tf.reduce_mean(weighted_bce)

# ===========================================
# 1. Prepare output directory
# ===========================================
os.makedirs('data/output', exist_ok=True)

# ===========================================
# 2. Load trained model (with custom loss)
# ===========================================
print("Loading trained tourism model...")
model = keras.models.load_model(
    'examples/tourism_classification_model.h5',
    custom_objects={'weighted_binary_crossentropy': weighted_binary_crossentropy}
)
print("Model loaded successfully!\n")
model.summary()

# ===========================================
# 3. Load data for inference (use full dataset here)
# ===========================================
print("\nLoading tourism data for inference...")
df_test = pd.read_csv('data/tourism_data_clean.csv')  # ใช้ file เดิมเป็นตัวอย่าง test

print(f"Test dataset shape: {df_test.shape}")
print(f"\nTarget distribution (ProdTaken):\n{df_test['ProdTaken'].value_counts()}")

X_test = df_test.drop('ProdTaken', axis=1)
y_test = df_test['ProdTaken'].values  # already 0/1

# ===========================================
# 4. One-hot encode categorical features (must match training preprocessing)
# ===========================================
categorical_columns = X_test.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns: {categorical_columns}")

X_test_encoded = pd.get_dummies(X_test, columns=categorical_columns, drop_first=True)
print(f"Features after encoding (test): {X_test_encoded.shape[1]}")

# NOTE:
# ถ้าใน training มีการ save รายชื่อ columns ไว้ (เช่น tourism_feature_columns.json)
# ที่นี่ควร reindex ให้ column order ตรงกันเป๊ะ
# ตัวอย่าง:
#   with open('examples/tourism_feature_columns.json') as f:
#       train_cols = json.load(f)
#   X_test_encoded = X_test_encoded.reindex(columns=train_cols, fill_value=0)

# ===========================================
# 5. Standardize features
# ===========================================
# NOTE: ใน production ควรโหลด scaler จาก training แทนที่จะ fit ใหม่
# ตัวอย่าง (ถ้าเคย save):
#   scaler = joblib.load('examples/tourism_scaler.pkl')
#   X_test_scaled = scaler.transform(X_test_encoded)
# ที่นี่เพื่อความง่าย ใช้ fit ใหม่บน test set
scaler = StandardScaler()
X_test_scaled = scaler.fit_transform(X_test_encoded)

# ===========================================
# 6. Make predictions
# ===========================================
print("\nMaking predictions...")
y_pred_proba = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

# ===========================================
# 7. Calculate metrics
# ===========================================
print("\n" + "="*60)
print("INFERENCE RESULTS - TOURISM MODEL")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

try:
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC Score: {auc_score:.4f}")
except Exception as e:
    print(f"AUC Score: Could not calculate ({e})")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['NotTaken', 'Taken']))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# ===========================================
# 8. Plot confusion matrix (counts)
# ===========================================
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['NotTaken', 'Taken'],
    yticklabels=['NotTaken', 'Taken'],
    cbar_kws={'label': 'Count'}
)
plt.title('Confusion Matrix - Tourism Classification Model')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

tn, fp, fn, tp = cm.ravel()
stats_text = (
    f'TN: {tn}\nFP: {fp}\nFN: {fn}\nTP: {tp}\n\n'
    f'Accuracy: {accuracy:.4f}'
)
plt.text(2.5, 0.5, stats_text, fontsize=10,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
         verticalalignment='center')

plt.tight_layout()
output_path = 'data/output/tourism_confusion_matrix.jpg'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nConfusion matrix plot saved to: {output_path}")

# ===========================================
# 9. Normalized confusion matrix
# ===========================================
plt.figure(figsize=(8, 6))
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(
    cm_normalized, annot=True, fmt='.2%', cmap='Greens',
    xticklabels=['NotTaken', 'Taken'],
    yticklabels=['NotTaken', 'Taken'],
    cbar_kws={'label': 'Percentage'}
)
plt.title('Normalized Confusion Matrix - Tourism Classification Model')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.tight_layout()
output_path_normalized = 'data/output/tourism_confusion_matrix_normalized.jpg'
plt.savefig(output_path_normalized, dpi=300, bbox_inches='tight')
print(f"Normalized confusion matrix plot saved to: {output_path_normalized}")

# ===========================================
# 10. Save predictions to CSV
# ===========================================
results_df = df_test.copy()
results_df['predicted_label'] = y_pred
results_df['prediction_probability'] = y_pred_proba.flatten()
results_df['correct_prediction'] = (results_df['ProdTaken'] == results_df['predicted_label'])

output_csv_path = 'data/output/tourism_predictions.csv'
results_df.to_csv(output_csv_path, index=False)
print(f"\nPredictions saved to: {output_csv_path}")

print("\n" + "="*60)
print("Inference completed successfully!")
print("="*60)
