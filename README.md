import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# ==========================================
# 1. ЗАГРУЗКА ОБУЧЕННОЙ МОДЕЛИ
# ==========================================
MODEL_PATH = 'cat_dog_model.h5'

if not os.path.exists(MODEL_PATH):
    print(f"❌ Ошибка: Файл модели '{MODEL_PATH}' не найден!")
    print("Убедитесь, что вы сначала запустили скрипт обучения.")
    exit()

print("⏳ Загрузка модели...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Модель успешно загружена!")

# Словарь для расшифровки ответов нейросети
# В Keras при алфавитном порядке папок: Cat = 0, Dog = 1
class_names = {0: "КОШКА 🐱", 1: "СОБАКА 🐶"}

# ==========================================
# 2. ФУНКЦИЯ ДЛЯ ПРОВЕРКИ ОДНОЙ КАРТИНКИ
# ==========================================
def predict_single_image(img_path):
    if not os.path.exists(img_path):
        print(f"❌ Файл {img_path} не найден.")
        return

    # Загружаем и подготавливаем картинку (150х150, как при обучении)
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Добавляем размерность батча
    img_array /= 255.0 # Нормализация (как при обучении)

    # Делаем предсказание
    prediction = model.predict(img_array)[0][0]

    # Определяем класс
    if prediction > 0.5:
        predicted_class = 1
        confidence = prediction * 100
    else:
        predicted_class = 0
        confidence = (1 - prediction) * 100

    # Выводим результат в консоль
    print(f"\n🖼️ Анализ фото: {img_path}")
    print(f"🤖 Вердикт: {class_names[predicted_class]}")
    print(f"📊 Уверенность сети: {confidence:.2f}%")

    # Показываем картинку с результатом
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Это {class_names[predicted_class]} ({confidence:.1f}%)")
    plt.show()

# ==========================================
# 3. ФУНКЦИЯ ДЛЯ ПРОВЕРКИ ЦЕЛОЙ ПАПКИ
# ==========================================
def evaluate_folder(folder_path, expected_class_index):
    if not os.path.exists(folder_path):
        print(f"❌ Папка {folder_path} не найдена.")
        return

    # Получаем список всех jpg файлов в папке
    files = [f for f in os.listdir(folder_path) if f.endswith('.jpg') or f.endswith('.png')]
    
    if not files:
        print(f"В папке {folder_path} нет картинок.")
        return

    correct_count = 0
    total_count = len(files)

    print(f"\n🚀 Начинаем массовую проверку папки '{folder_path}' ({total_count} фото)...")

    for file_name in files:
        img_path = os.path.join(folder_path, file_name)
        
        # Подготовка картинки
        img = image.load_img(img_path, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # Предсказание
        prediction = model.predict(img_array, verbose=0)[0][0]
        predicted_class = 1 if prediction > 0.5 else 0

        if predicted_class == expected_class_index:
            correct_count += 1
        else:
            print(f"  ❌ Ошибка на фото {file_name}: сеть думает, что это {class_names[predicted_class]}")

    # Итоги
    accuracy = (correct_count / total_count) * 100
    print(f"\n📈 РЕЗУЛЬТАТ ДЛЯ ПАПКИ '{folder_path}':")
    print(f"Правильно распознано: {correct_count} из {total_count}")
    print(f"Точность: {accuracy:.2f}%")

# ==========================================
# 4. ЗАПУСК ПРОВЕРКИ
# ==========================================

# --- Режим 1: Проверка одной картинки ---
# Замените путь на актуальный файл в вашей папке
test_image_path = 'Cat/0.jpg' # Или 'Dog/1.jpg'
predict_single_image(test_image_path)

# --- Режим 2: Проверка всей папки (раскомментируйте, если нужно) ---
# Проверяем, насколько хорошо сеть распознает кошек (индекс 0)
# evaluate_folder('Cat', expected_class_index=0)

# Проверяем, насколько хорошо сеть распознает собак (индекс 1)
# evaluate_folder('Dog', expected_class_index=1)
