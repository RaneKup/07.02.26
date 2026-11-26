import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ---------- 1. Загрузка данных ----------
with open("Ирисы фишера.json", encoding="utf-8-sig") as f:
    data = json.load(f)

X = np.array([[float(row["sepal_length"]),
               float(row["sepal_width"]),
               float(row["petal_length"]),
               float(row["petal_width"])] for row in data])
y_labels = np.array([row["species"] for row in data])

# Кодируем метки: setosa=0, versicolor=1, virginica=2
le = LabelEncoder()
y = le.fit_transform(y_labels)
y_onehot = np.eye(3)[y]

# Нормализация (как в презентации: X_norm = (X - X_min)/(X_max - X_min))
X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y_onehot, test_size=0.2, random_state=42, stratify=y)

# ---------- 2. MLP с нуля ----------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

np.random.seed(42)
n_in, n_h1, n_h2, n_out = 4, 8, 8, 3
W1 = np.random.randn(n_in, n_h1) * 0.1
b1 = np.zeros(n_h1)
W2 = np.random.randn(n_h1, n_h2) * 0.1
b2 = np.zeros(n_h2)
W3 = np.random.randn(n_h2, n_out) * 0.1
b3 = np.zeros(n_out)

lr = 0.5
epochs = 2000
losses = []

for epoch in range(epochs):
    # forward
    z1 = X_train @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    z3 = a2 @ W3 + b3
    out = softmax(z3)

    # loss (cross-entropy)
    loss = -np.mean(np.sum(y_train * np.log(out + 1e-9), axis=1))
    losses.append(loss)

    # backward
    d_out = (out - y_train) / len(X_train)
    dW3 = a2.T @ d_out
    db3 = d_out.sum(axis=0)

    d_a2 = d_out @ W3.T
    d_z2 = d_a2 * sigmoid_deriv(z2)
    dW2 = a1.T @ d_z2
    db2 = d_z2.sum(axis=0)

    d_a1 = d_z2 @ W2.T
    d_z1 = d_a1 * sigmoid_deriv(z1)
    dW1 = X_train.T @ d_z1
    db1 = d_z1.sum(axis=0)

    # update
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2
    W3 -= lr * dW3; b3 -= lr * db3

    if epoch % 200 == 0:
        print(f"epoch {epoch:4d}  loss {loss:.4f}")

# ---------- 3. Оценка ----------
def predict(X):
    a1 = sigmoid(X @ W1 + b1)
    a2 = sigmoid(a1 @ W2 + b2)
    return softmax(a2 @ W3 + b3)

y_pred = predict(X_test).argmax(axis=1)
y_true = y_test.argmax(axis=1)
acc = (y_pred == y_true).mean()
print(f"\nAccuracy on test: {acc:.3f}")
print("Classes:", le.classes_)
