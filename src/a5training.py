import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# ===========================================
# 1. Load the data
# ===========================================
print("Loading tourism data...")
df = pd.read_csv('data/tourism_data_clean.csv')  # <- เปลี่ยน path ตามจริงถ้าจำเป็น

print(f"Dataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nTarget distribution (ProdTaken):\n{df['ProdTaken'].value_counts()}")

# ===========================================
# 2. Separate features and target
# ===========================================
X = df.drop('ProdTaken', axis=1)
y = df['ProdTaken'].values  # already 0 / 1

# ===========================================
# 3. Handle categorical variables using one-hot encoding
# ===========================================
categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns: {categorical_columns}")

X_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
print(f"Features after encoding: {X_encoded.shape[1]}")

# ===========================================
# 4. Train–test split (80–20)
# ===========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining size: {X_train.shape[0]}")
print(f"Testing size: {X_test.shape[0]}")

# ===========================================
# 5. Standardize features
# ===========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# (Optional) ถ้าอยาก save scaler ไปใช้ใน inference ก็ทำแบบนี้:
# import joblib, os
# os.makedirs('examples', exist_ok=True)
# joblib.dump(scaler, 'examples/tourism_scaler.pkl')

# ===========================================
# 6. Define custom weighted loss
# ===========================================
def weighted_binary_crossentropy(y_true, y_pred, pos_weight=2.0):
    """
    Weighted binary crossentropy loss for imbalanced datasets.
    Applies higher weight to positive class errors.

    pos_weight > 1.0 จะทำให้ class 1 (positive) สำคัญขึ้น
    """
    y_true = tf.cast(y_true, tf.float32)
    # Keras binary crossentropy already does: - (y*log(p) + (1-y)*log(1-p))
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    # ถ้า y_true = 1 -> weight = pos_weight, ถ้า y_true = 0 -> weight = 1
    weights = y_true * (pos_weight - 1.0) + 1.0
    weighted_bce = bce * weights
    return tf.reduce_mean(weighted_bce)

# ===========================================
# 7. Build neural network model
# ===========================================
print("\nBuilding neural network model...")

model = keras.Sequential([
    keras.layers.Dense(256, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    keras.layers.Dropout(0.3),

    keras.layers.Dense(128, activation='tanh'),
    keras.layers.Dropout(0.3),

    keras.layers.Dense(1, activation='sigmoid')  # binary classification
])

# Compile the model (ใช้ custom loss)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=weighted_binary_crossentropy,  # <--- ใช้ฟังก์ชันที่เราสร้าง
    metrics=['accuracy', keras.metrics.AUC(name='auc')]
)

model.summary()

# ===========================================
# 8. Train the model
# ===========================================
print("\nTraining the model...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ]
)

# ===========================================
# 9. Evaluate on test set
# ===========================================
print("\nEvaluating the model on test set...")
test_loss, test_accuracy, test_auc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test AUC: {test_auc:.4f}")

# Predict on test for report
y_pred_proba = model.predict(X_test_scaled)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['NotTaken', 'Taken']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ===========================================
# 10. Save model
# ===========================================
model.save('examples/tourism_classification_model.h5')
print("\nModel saved to examples/tourism_classification_model.h5")

# (Optional) save column names for inference (ถ้าจะใช้)
# import json
# with open('examples/tourism_feature_columns.json', 'w') as f:
#     json.dump(X_encoded.columns.tolist(), f)
# print("Feature column names saved to examples/tourism_feature_columns.json")
