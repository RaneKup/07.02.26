import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Архитектура нейронной сети
class DigitCNN(nn.Module):

    def __init__(self):
        super(DigitCNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# Устройство
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Устройство:", device)


# Подготовка данных
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# Загрузка MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1000,
    shuffle=False
)


# Создание модели
model = DigitCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# Обучение
epochs = 5

for epoch in range(epochs):

    model.train()
    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Эпоха {epoch + 1}/{epochs}, "
        f"Ошибка: {running_loss / len(train_loader):.4f}"
    )


# Тестирование
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (predictions == labels).sum().item()


accuracy = 100 * correct / total

print(f"Точность модели: {accuracy:.2f}%")


# Сохранение модели
torch.save(model.state_dict(), "digit_model.pth")

print("Модель сохранена!")












import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageOps
from torchvision import transforms


# Архитектура нейронной сети
class DigitCNN(nn.Module):

    def __init__(self):
        super(DigitCNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# Устройство
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Загрузка модели
model = DigitCNN().to(device)

model.load_state_dict(
    torch.load(
        "digit_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()


# Обработка изображения
def preprocess_image(image_path):

    image = Image.open(image_path).convert("L")

    image = ImageOps.autocontrast(image)

    # Инверсия белого фона
    if image.resize((1, 1)).getpixel((0, 0)) > 127:
        image = ImageOps.invert(image)

    # Поиск цифры
    mask = image.point(
        lambda p: 255 if p > 30 else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        raise ValueError("Цифра не найдена!")

    image = image.crop(bbox)

    # Изменение размера
    image.thumbnail((20, 20))

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    tensor = transform(canvas)

    return tensor.unsqueeze(0)


# Распознавание цифры
def predict_digit(image_path):

    image = preprocess_image(image_path).to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = F.softmax(output, dim=1)

        confidence, prediction = probabilities.max(dim=1)

    digit = prediction.item()

    probability = confidence.item() * 100

    print("Распознанная цифра:", digit)

    print(
        f"Вероятность: {probability:.2f}%"
    )

    print("\nВероятности всех классов:")

    for i, p in enumerate(probabilities[0]):

        print(f"Цифра {i}: {p.item() * 100:.2f}%")


# Пример использования
predict_digit("my_digit.png")
