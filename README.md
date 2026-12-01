import tensorflow as tf
import keras
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from PIL import Image

# ============================================================
# 1. Путь к локальному датасету
# ============================================================
# Структура: <data_root>/Cat/*.jpg  и  <data_root>/Dog/*.jpg
# При необходимости поменяйте путь под свою архитектуру
data_root = 'PetImages'

assert os.path.isdir(os.path.join(data_root, 'Cat')), \
    f"Не найдена папка Cat в {data_root}"
assert os.path.isdir(os.path.join(data_root, 'Dog')), \
    f"Не найдена папка Dog в {data_root}"

# ============================================================
# 2. Проверка и удаление битых изображений
# ============================================================
def check_image(fn):
    """Проверяет, открывается ли файл как изображение."""
    try:
        im = Image.open(fn)
        im.verify()
        return True
    except (IOError, SyntaxError, Image.DecompressionBombError):
        return False

def check_image_dir(dir_path):
    """Удаляет битые изображения из директории."""
    for fn in glob.glob(dir_path):
        if not check_image(fn):
            print(f"Удалён битый файл: {fn}")
            os.remove(fn)

print("Проверка изображений кошек...")
check_image_dir(os.path.join(data_root, 'Cat', '*.jpg'))
print("Проверка изображений собак...")
check_image_dir(os.path.join(data_root, 'Dog', '*.jpg'))

# ============================================================
# 3. Загрузка и подготовка данных
# ============================================================
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42

# Обучающая выборка (80%)
train_ds = keras.utils.image_dataset_from_directory(
    data_root,
    validation_split=0.2,
    subset='training',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'  # 0 — Cat, 1 — Dog
)

# Валидационная выборка (20%)
val_ds = keras.utils.image_dataset_from_directory(
    data_root,
    validation_split=0.2,
    subset='validation',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

class_names = train_ds.class_names
print(f"Классы: {class_names}")  # Ожидается: ['Cat', 'Dog']

# Нормализация и кэширование
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)

val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

# ============================================================
# 4. Создание нейронной сети
# ============================================================
model = tf.keras.Sequential([
    # Аугментация данных
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),

    # Свёрточные слои
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),

    # Полносвязная часть
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# 5. Обучение
# ============================================================
EPOCHS = 10

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ============================================================
# 6. Оценка на невиданных данных
# ============================================================
val_loss, val_acc = model.evaluate(val_ds)
print(f"\nТочность на валидационных данных: {val_acc:.4f}")

# ============================================================
# 7. Визуализация предсказаний
# ============================================================
for images, labels in val_ds.take(1):
    predictions = model.predict(images)
    pred_labels = (predictions > 0.5).astype(int).flatten()
    true_labels = labels.numpy().flatten().astype(int)

    plt.figure(figsize=(12, 8))
    for i in range(min(8, len(images))):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i].numpy())
        true_name = class_names[true_labels[i]]
        pred_name = class_names[pred_labels[i]]
        color = 'green' if true_labels[i] == pred_labels[i] else 'red'
        plt.title(f"Истина: {true_name}\nПредсказано: {pred_name}", color=color)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
    break

print("\nГотово.")
