import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ========== 1. Загрузка данных ==========
with open('Ирисы фишера.json', 'r', encoding='utf-8-sig') as f:
    data = json.load(f)

print(f"Всего записей: {len(data)}")

# ========== 2. Подготовка признаков и меток ==========
X = np.array([[
    float(row['sepal_length']),
    float(row['sepal_width']),
    float(row['petal_length']),
    float(row['petal_width'])
] for row in data], dtype=np.float32)

y_labels = [row['species'] for row in data]

# Кодируем строковые метки в числа
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_labels)
print("Классы:", label_encoder.classes_)

# Нормализация признаков
scaler = StandardScaler()
X = scaler.fit_transform(X).astype(np.float32)

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ========== 3. Построение модели ==========
model = keras.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(16, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(8, activation='relu'),
    layers.Dense(3, activation='softmax')  # 3 класса
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ========== 4. Обучение ==========
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=20, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# ========== 5. Оценка ==========
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nТочность на тесте: {test_acc:.4f}")

y_pred = np.argmax(model.predict(X_test), axis=1)
print("\nОтчёт по классам:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

print("Матрица ошибок:")
print(confusion_matrix(y_test, y_pred))

# ========== 6. Графики обучения ==========
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['loss'], label='train')
axes[0].plot(history.history['val_loss'], label='val')
axes[0].set_title('Loss')
axes[0].set_xlabel('Эпоха')
axes[0].legend()

axes[1].plot(history.history['accuracy'], label='train')
axes[1].plot(history.history['val_accuracy'], label='val')
axes[1].set_title('Accuracy')
axes[1].set_xlabel('Эпоха')
axes[1].legend()

plt.tight_layout()
plt.savefig('training_history.png', dpi=100)
plt.show()

# ========== 7. Пример предсказания ==========
def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    """Предсказание вида ириса по 4 признакам."""
    sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]],
                      dtype=np.float32)
    sample = scaler.transform(sample).astype(np.float32)
    probs = model.predict(sample, verbose=0)[0]
    idx = np.argmax(probs)
    species = label_encoder.inverse_transform([idx])[0]
    return species, dict(zip(label_encoder.classes_, probs.round(4)))

species, probs = predict_iris(5.1, 3.5, 1.4, 0.2)
print(f"\nПример: [5.1, 3.5, 1.4, 0.2] → {species}")
print(f"Вероятности: {probs}")
