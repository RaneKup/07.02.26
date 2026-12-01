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
data_root = '.'

assert os.path.isdir(os.path.join(data_root, 'Cat')), \
    f"Не найдена папка Cat в {os.path.abspath(data_root)}"
assert os.path.isdir(os.path.join(data_root, 'Dog')), \
    f"Не найдена папка Dog в {os.path.abspath(data_root)}"

print(f"Данные найдены в: {os.path.abspath(data_root)}")

# ============================================================
# 2. УДАЛЕНИЕ БИТЫХ И НЕКОРРЕКТНЫХ ИЗОБРАЖЕНИЙ (до загрузки!)
# ============================================================
def check_image(fn):
    """Проверяет, что файл открывается и имеет 1, 3 или 4 канала."""
    try:
        with Image.open(fn) as img:
            img.verify()
        with Image.open(fn) as img:
            # Допустимые режимы: L (1 канал), RGB (3), RGBA (4)
            if img.mode not in ('L', 'RGB', 'RGBA'):
                return False
            # Принудительно конвертируем в RGB на всякий случай
            img.convert('RGB')
        return True
    except Exception:
        return False

def check_image_dir(dir_path, ext='*.jpg'):
    bad_files = 0
    total = 0
    for fn in glob.glob(os.path.join(dir_path, ext)):
        total += 1
        if not check_image(fn):
            print(f"Удалён битый/некорректный файл: {fn}")
            os.remove(fn)
            bad_files += 1
    print(f"В {dir_path}: проверено {total}, удалено {bad_files}")

print("Проверка изображений кошек...")
check_image_dir(os.path.join(data_root, 'Cat', '*.jpg'))
print("Проверка изображений собак...")
check_image_dir(os.path.join(data_root, 'Dog', '*.jpg'))

# ============================================================
# 3. Загрузка и подготовка данных (после очистки!)
# ============================================================
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42

train_ds = keras.utils.image_dataset_from_directory(
    data_root,
    validation_split=0.2,
    subset='training',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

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
print(f"Классы: {class_names}")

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
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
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
