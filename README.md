import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ======================= 1. ЗАГРУЗКА И ПОДГОТОВКА =======================
with open("Ирисы фишера.json", encoding="utf-8-sig") as f:
    data = json.load(f)

X = np.array([[float(r["sepal_length"]), float(r["sepal_width"]),
               float(r["petal_length"]), float(r["petal_width"])] for r in data])
y_labels = np.array([r["species"] for r in data])

le = LabelEncoder()
y = le.fit_transform(y_labels)
y_onehot = np.eye(3)[y]

# Запоминаем границы ДО нормализации — они нужны для новых входов
X_min, X_max = X.min(axis=0), X.max(axis=0)
X_norm = (X - X_min) / (X_max - X_min)

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y_onehot, test_size=0.2, random_state=42, stratify=y)

# ======================= 2. MLP С НУЛЯ =======================
def sigmoid(x):        return 1 / (1 + np.exp(-x))
def sigmoid_deriv(x):  s = sigmoid(x); return s * (1 - s)
def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

np.random.seed(42)
n_in, n_h1, n_h2, n_out = 4, 8, 8, 3
W1 = np.random.randn(n_in, n_h1) * 0.1; b1 = np.zeros(n_h1)
W2 = np.random.randn(n_h1, n_h2) * 0.1; b2 = np.zeros(n_h2)
W3 = np.random.randn(n_h2, n_out) * 0.1; b3 = np.zeros(n_out)

lr, epochs = 0.5, 2000
for epoch in range(epochs):
    # forward
    a1 = sigmoid(X_train @ W1 + b1)
    a2 = sigmoid(a1 @ W2 + b2)
    out = softmax(a2 @ W3 + b3)

    # backward
    d_out = (out - y_train) / len(X_train)
    dW3 = a2.T @ d_out; db3 = d_out.sum(0)
    d_z2 = (d_out @ W3.T) * sigmoid_deriv(a2 @ W2 + b2)
    dW2 = a1.T @ d_z2;  db2 = d_z2.sum(0)
    d_z1 = (d_z2 @ W2.T) * sigmoid_deriv(X_train @ W1 + b1)
    dW1 = X_train.T @ d_z1; db1 = d_z1.sum(0)

    W1 -= lr*dW1; b1 -= lr*db1
    W2 -= lr*dW2; b2 -= lr*db2
    W3 -= lr*dW3; b3 -= lr*db3

# ======================= 3. ФУНКЦИЯ ПРЕДСКАЗАНИЯ =======================
def predict_proba(x_raw):
    """x_raw — массив из 4 чисел в исходных единицах (см)."""
    x = (np.asarray(x_raw, dtype=float) - X_min) / (X_max - X_min)
    a1 = sigmoid(x @ W1 + b1)
    a2 = sigmoid(a1 @ W2 + b2)
    return softmax(a2 @ W3 + b3)          # вероятности [setosa, versicolor, virginica]

def evaluate():
    Xte = X_test
    a1 = sigmoid(Xte @ W1 + b1)
    a2 = sigmoid(a1 @ W2 + b2)
    pred = softmax(a2 @ W3 + b3).argmax(1)
    print(f"Точность на тесте: {(pred == y_test.argmax(1)).mean():.3f}\n")

# ======================= 4. ДИАЛОГ С ПОЛЬЗОВАТЕЛЕМ =======================
print("Модель обучена. Введите параметры цветка в сантиметрах.")
print("Формат: sepal_length sepal_width petal_length petal_width")
print("Пример: 5.1 3.5 1.4 0.2   (пустая строка — выход)\n")
evaluate()

while True:
    s = input("Параметры: ").strip()
    if not s:
        print("Выход.")
        break
    try:
        vals = [float(v.replace(",", ".")) for v in s.split()]
        if len(vals) != 4:
            raise ValueError
    except ValueError:
        print("  ⚠ Нужно 4 числа через пробел, например: 6.3 2.9 5.6 1.8\n")
        continue

    probs = predict_proba(vals)
    idx = probs.argmax()
    name = le.inverse_transform([idx])[0]

    print(f"  → Вид: {name}")
    for cls, p in zip(le.classes_, probs):
        bar = "█" * int(p * 30)
        print(f"     {cls:<11} {p*100:5.1f}%  {bar}")
    print()
