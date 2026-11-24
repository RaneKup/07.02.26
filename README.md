"""
Полная реализация задания:
1. Простой нейрон (перцептрон)
2. Нейронная сеть "как в примере" (1 скрытый слой)
3. Сеть определения типа кузова автомобиля
4. Добавление незначащего параметра (лошадиные силы)
5. Обогащение вторым скрытым слоем (итоговая сеть 4 -> 4 -> 3 -> 3)
"""

import numpy as np

# Отключаем научную нотацию для читаемости
np.set_printoptions(precision=4, suppress=True)


# ============================================================
# Общие функции активации
# ============================================================
def sigmoid(x):
    # Ограничиваем x, чтобы избежать overflow в exp
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv_from_out(a):
    """Производная сигмоиды, если уже есть её выход a = sigmoid(x)."""
    return a * (1.0 - a)


# ============================================================
# ЧАСТЬ 1. ПРОСТОЙ НЕЙРОН (перцептрон)
# ============================================================
def part1_simple_neuron():
    print("=" * 60)
    print("ЧАСТЬ 1. Простой нейрон (2 входа -> 1 выход)")
    print("=" * 60)

    np.random.seed(0)
    w = np.random.randn(2) * 0.5
    b = np.random.randn() * 0.5

    # Обучающая выборка (логическая функция И)
    X = np.array([[0.2, 0.8],
                  [0.6, 0.4],
                  [0.9, 0.9],
                  [0.1, 0.2]])
    y = np.array([1.0, 1.0, 1.0, 0.0])

    lr = 0.5
    for epoch in range(2000):
        for xi, yi in zip(X, y):
            z = np.dot(xi, w) + b
            a = sigmoid(z)
            error = a - yi
            grad = error * sigmoid_deriv_from_out(a)
            w -= lr * grad * xi
            b -= lr * grad

    print(f"  Обученные веса:   {w}")
    print(f"  Смещение (bias):  {b:.4f}")
    preds = (sigmoid(X @ w + b) > 0.5).astype(int)
    print(f"  Предсказания:     {preds}")
    print(f"  Истина:           {y.astype(int)}")
    print()


# ============================================================
# ЧАСТЬ 2. НЕЙРОННАЯ СЕТЬ "КАК В ПРИМЕРЕ" (1 скрытый слой)
# ============================================================
class NeuralNet1Hidden:
    """Полносвязная сеть: вход -> 1 скрытый слой -> выход."""

    def __init__(self, n_in, n_hidden, n_out, lr=0.5, seed=1):
        np.random.seed(seed)
        # Инициализация малыми случайными весами
        self.W1 = np.random.randn(n_in, n_hidden) * 0.5
        self.b1 = np.zeros(n_hidden)
        self.W2 = np.random.randn(n_hidden, n_out) * 0.5
        self.b2 = np.zeros(n_out)
        self.lr = lr

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def train(self, X, y, epochs=10000):
        for _ in range(epochs):
            out = self.forward(X)

            # Обратное распространение ошибки
            d2 = (out - y) * sigmoid_deriv_from_out(out)
            dW2 = self.a1.T @ d2
            db2 = d2.sum(axis=0)

            d1 = (d2 @ self.W2.T) * sigmoid_deriv_from_out(self.a1)
            dW1 = X.T @ d1
            db1 = d1.sum(axis=0)

            # Градиентный спуск
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)


def part2_net_like_example():
    print("=" * 60)
    print("ЧАСТЬ 2. Нейронная сеть 'как в примере' (XOR)")
    print("=" * 60)

    # Классическая задача XOR
    X = np.array([[0.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 0.0],
                  [1.0, 1.0]])
    y = np.array([[0.0],
                  [1.0],
                  [1.0],
                  [0.0]])

    net = NeuralNet1Hidden(n_in=2, n_hidden=3, n_out=1, lr=0.5, seed=1)
    net.train(X, y, epochs=10000)

    preds = net.predict(X).ravel()
    print(f"  Предсказания: {preds}")
    print(f"  Истина:       {y.ravel().astype(int)}")
    print(f"  Вероятности:  {net.predict_proba(X).ravel()}")
    print()


# ============================================================
# ЧАСТЬ 3. СЕТЬ ОПРЕДЕЛЕНИЯ ТИПА КУЗОВА (1 скрытый слой)
# ============================================================
# Признаки (нормированы к ~0..1):
#   0: клиренс (мм / 300)
#   1: объём двигателя (л / 4)
#   2: объём багажника (л / 600)
# Классы:
#   0 - седан, 1 - хэтчбек, 2 - внедорожник
# ============================================================
def build_base_dataset():
    X = np.array([
        # --- Седаны ---
        [0.30, 0.30, 0.60],
        [0.35, 0.35, 0.55],
        [0.40, 0.30, 0.50],
        # --- Хэтчбеки ---
        [0.35, 0.25, 0.35],
        [0.40, 0.20, 0.30],
        [0.45, 0.30, 0.40],
        # --- Внедорожники ---
        [0.80, 0.60, 0.90],
        [0.85, 0.70, 0.95],
        [0.75, 0.55, 0.85],
    ])
    y = np.array([
        [1, 0, 0], [1, 0, 0], [1, 0, 0],   # седан
        [0, 1, 0], [0, 1, 0], [0, 1, 0],   # хэтчбек
        [0, 0, 1], [0, 0, 1], [0, 0, 1],   # внедорожник
    ], dtype=float)
    class_names = ["седан", "хэтчбек", "внедорожник"]
    return X, y, class_names


class NeuralNetMultiClass1Hidden(NeuralNet1Hidden):
    """Та же сеть, но с argmax-предсказанием (для многоклассовой задачи)."""

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


def part3_body_type():
    print("=" * 60)
    print("ЧАСТЬ 3. Определение типа кузова (3 входа, 1 скрытый слой)")
    print("=" * 60)

    X, y, names = build_base_dataset()

    net = NeuralNetMultiClass1Hidden(n_in=3, n_hidden=4, n_out=3,
                                     lr=0.5, seed=42)
    net.train(X, y, epochs=10000)

    preds = net.predict(X)
    true = np.argmax(y, axis=1)
    print(f"  Предсказания: {preds}")
    print(f"  Истина:       {true}")
    print(f"  Точность:     {np.mean(preds == true) * 100:.1f}%")

    print("\n  Проверка на новых данных:")
    new_samples = np.array([
        [0.32, 0.32, 0.58],   # седан
        [0.42, 0.22, 0.32],   # хэтчбек
        [0.82, 0.65, 0.92],   # внедорожник
    ])
    for s, p in zip(new_samples, net.predict(new_samples)):
        print(f"    {s} -> {names[p]}")
    print()


# ============================================================
# ЧАСТЬ 4. ДОБАВЛЕНИЕ НЕЗНАЧАЩЕГО ПРИЗНАКА (лошадиные силы)
# ============================================================
def add_insignificant_feature(X):
    """
    Добавляем лошадиные силы, но масштабируем их в крошечный диапазон
    (~0.01 - 0.03), чтобы сеть почти не использовала этот признак.
    """
    hp_raw = np.array([150, 180, 120, 110, 90, 140, 250, 300, 220], dtype=float)
    hp_scaled = hp_raw / 10000.0  # ~ 0.009 ... 0.030
    return np.hstack([X, hp_scaled.reshape(-1, 1)]), hp_scaled


def part4_with_insignificant():
    print("=" * 60)
    print("ЧАСТЬ 4. Добавление незначащего признака (лошадиные силы)")
    print("=" * 60)

    X, y, names = build_base_dataset()
    X_hp, hp_scaled = add_insignificant_feature(X)

    net = NeuralNetMultiClass1Hidden(n_in=4, n_hidden=4, n_out=3,
                                     lr=0.5, seed=42)
    net.train(X_hp, y, epochs=15000)

    preds = net.predict(X_hp)
    true = np.argmax(y, axis=1)
    print(f"  Предсказания: {preds}")
    print(f"  Истина:       {true}")
    print(f"  Точность:     {np.mean(preds == true) * 100:.1f}%")

    # Сравниваем веса: значимые признаки vs незначащий
    w_hp = np.abs(net.W1[3])
    w_significant = np.mean(np.abs(net.W1[:3]))
    print(f"\n  Средний |вес| значимых признаков: {w_significant:.4f}")
    print(f"  Веса незначащего (hp) по нейронам: {w_hp}")
    print(f"  Средний |вес| hp:                  {np.mean(w_hp):.4f}")
    print("  => hp влияет слабее, как и задумано (из-за малого масштаба).")
    print()


# ============================================================
# ЧАСТЬ 5. ИТОГОВАЯ СЕТЬ С ДВУМЯ СКРЫТЫМИ СЛОЯМИ
# ============================================================
class NeuralNet2Hidden:
    """
    Полносвязная сеть с двумя скрытыми слоями.
    Архитектура: n_in -> h1 -> h2 -> n_out
    Активация: sigmoid везде.
    """

    def __init__(self, n_in, h1, h2, n_out, lr=0.5, seed=42):
        np.random.seed(seed)
        self.W1 = np.random.randn(n_in, h1) * 0.5
        self.b1 = np.zeros(h1)
        self.W2 = np.random.randn(h1, h2) * 0.5
        self.b2 = np.zeros(h2)
        self.W3 = np.random.randn(h2, n_out) * 0.5
        self.b3 = np.zeros(n_out)
        self.lr = lr

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = sigmoid(self.z3)
        return self.a3

    def train(self, X, y, epochs=20000):
        for _ in range(epochs):
            out = self.forward(X)

            # Слой 3 (выходной)
            d3 = (out - y) * sigmoid_deriv_from_out(out)
            dW3 = self.a2.T @ d3
            db3 = d3.sum(axis=0)

            # Слой 2 (второй скрытый)
            d2 = (d3 @ self.W3.T) * sigmoid_deriv_from_out(self.a2)
            dW2 = self.a1.T @ d2
            db2 = d2.sum(axis=0)

            # Слой 1 (первый скрытый)
            d1 = (d2 @ self.W2.T) * sigmoid_deriv_from_out(self.a1)
            dW1 = X.T @ d1
            db1 = d1.sum(axis=0)

            # Обновление весов
            self.W3 -= self.lr * dW3
            self.b3 -= self.lr * db3
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


def part5_final_network():
    print("=" * 60)
    print("ЧАСТЬ 5. ИТОГОВАЯ СЕТЬ: 4 входа -> 4 -> 3 -> 3 выхода")
    print("=" * 60)

    X, y, names = build_base_dataset()
    X_hp, _ = add_insignificant_feature(X)

    net = NeuralNet2Hidden(n_in=4, h1=4, h2=3, n_out=3,
                           lr=0.5, seed=42)
    net.train(X_hp, y, epochs=25000)

    preds = net.predict(X_hp)
    true = np.argmax(y, axis=1)
    print(f"  Предсказания: {preds}")
    print(f"  Истина:       {true}")
    print(f"  Точность:     {np.mean(preds == true) * 100:.1f}%")

    print("\n  Проверка на новых данных:")
    new_samples = np.array([
        # клиренс, движок, багажник, hp/10000
        [0.32, 0.32, 0.58, 170 / 10000],   # ожидаем седан
        [0.42, 0.22, 0.32, 100 / 10000],   # ожидаем хэтчбек
        [0.82, 0.65, 0.92, 280 / 10000],   # ожидаем внедорожник
        [0.38, 0.28, 0.45, 130 / 10000],   # ожидаем седан/хэтчбек
        [0.78, 0.58, 0.88, 240 / 10000],   # ожидаем внедорожник
    ])
    proba = net.predict_proba(new_samples)
    preds_new = net.predict(new_samples)
    for s, p, pr in zip(new_samples, preds_new, proba):
        print(f"    [{s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f}] -> "
              f"{names[p]:<12s} | вероятности: "
              f"[{pr[0]:.3f}, {pr[1]:.3f}, {pr[2]:.3f}]")
    print()


# ============================================================
# ЗАПУСК ВСЕХ ЧАСТЕЙ
# ============================================================
if __name__ == "__main__":
    part1_simple_neuron()
    part2_net_like_example()
    part3_body_type()
    part4_with_insignificant()
    part5_final_network()
    print("=" * 60)
    print("ВСЕ ЧАСТИ ВЫПОЛНЕНЫ УСПЕШНО.")
    print("=" * 60)
