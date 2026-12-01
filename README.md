import os
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# ==========================================
# 1. НАСТРОЙКА ПУТЕЙ И ПАРАМЕТРОВ
# ==========================================
# Путь к папке с проектом (там, где лежат папки Cat и Dog)
base_dir = os.path.dirname(os.path.abspath(__file__)) 

# Размер, к которому мы приведем все картинки
IMG_SIZE = (150, 150) 
BATCH_SIZE = 32
EPOCHS = 15 # Количество эпох обучения (можно увеличить)

# ==========================================
# 2. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
# Используем генератор для масштабирования пикселей (от 0 до 1)
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2 # 20% фото отдадим на проверку (валидацию)
)

# Обучающая выборка
train_generator = datagen.flow_from_directory(
    base_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary', # 2 класса: кошка и собака
    subset='training'
)

# Проверочная выборка
val_generator = datagen.flow_from_directory(
    base_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

print("Классы:", train_generator.class_indices) 
# Должно вывести: {'Cat': 0, 'Dog': 1} (или наоборот, зависит от алфавита)

# ==========================================
# 3. СОЗДАНИЕ СВЕРТОЧНОЙ НЕЙРОСЕТИ (CNN)
# ==========================================
model = models.Sequential([
    # Первый сверточный блок
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    layers.MaxPooling2D(2, 2),
    
    # Второй сверточный блок
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Третий сверточный блок
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Превращаем в плоский вектор
    layers.Flatten(),
    
    # Полносвязные слои
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5), # Защита от переобучения
    layers.Dense(1, activation='sigmoid') # Выход: 0 - Кошка, 1 - Собака
])

# Компиляция модели
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================================
# 4. ОБУЧЕНИЕ МОДЕЛИ
# ==========================================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# Сохраняем обученную модель
model.save('cat_dog_model.h5')
print("Модель сохранена как cat_dog_model.h5")

# ==========================================
# 5. ГРАФИК ОБУЧЕНИЯ (как у вас на скрине)
# ==========================================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(len(acc))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Точность на обучении')
plt.plot(epochs_range, val_acc, label='Точность на проверке')
plt.legend(loc='lower right')
plt.title('Точность (Accuracy)')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Ошибка на обучении')
plt.plot(epochs_range, val_loss, label='Ошибка на проверке')
plt.legend(loc='upper right')
plt.title('Ошибка (Loss)')

plt.savefig('training_history.png') # Сохранит график в папку с проектом
plt.show()
