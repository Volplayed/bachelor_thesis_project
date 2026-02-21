import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# 1. Генерація гетерогенних даних (Суміш двох функцій) [7, 8]
def generate_data(n=1000):
    x = torch.linspace(-5, 5, n).view(-1, 1)
    # Половина точок - синусоїда, половина - лінійна функція
    y = torch.zeros_like(x)
    y[:n//2] = torch.sin(x[:n//2] * 2) 
    y[n//2:] = x[n//2:] * 0.5
    # Додаємо трохи шуму
    y += torch.randn_like(y) * 0.1
    return x, y

x_train, y_train = generate_data()

# 2. Проста щільна модель (Simple Dense Model) [9, 10]
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

# 3. MoE Модель (2 експерти + маршрутизатор) [11-13]
class MoEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([SimpleModel() for _ in range(2)])
        self.router = nn.Linear(1, 2) # Маршрутизатор визначає ваги експертів [13, 14]
        
    def forward(self, x):
        # Отримуємо ймовірності вибору експертів через softmax [14, 15]
        gate_logits = self.router(x)
        weights = torch.softmax(gate_logits, dim=-1)
        
        # Обчислюємо виходи кожного експерта
        exp1_out = self.experts[0](x)
        exp2_out = self.experts[1](x)
        
        # Зважена сума (Weighted Aggregation) [13, 17]
        out = weights[:, 0:1] * exp1_out + weights[:, 1:2] * exp2_out
        return out, weights

# Навчання моделей
def train(model, x, y, epochs=500):
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(x)[0] if isinstance(model(x), tuple) else model(x)
        loss = criterion(output if isinstance(output, tuple) else output, y)
        loss.backward()
        optimizer.step()

simple_net = SimpleModel()
moe_net = MoEModel()

train(simple_net, x_train, y_train)
train(moe_net, x_train, y_train)

# Візуалізація результатів [18, 19]
with torch.no_grad():
    simple_pred = simple_net(x_train)
    moe_pred, weights = moe_net(x_train)

plt.figure(figsize=(12, 5))

# Графік апроксимації
plt.subplot(1, 2, 1)
plt.scatter(x_train.numpy(), y_train.numpy(), alpha=0.3, label="Дані", color="gray")
plt.plot(x_train.numpy(), simple_pred.numpy(), label="Проста модель", color="red", linewidth=2)
plt.plot(x_train.numpy(), moe_pred.numpy(), label="MoE модель", color="blue", linewidth=2, linestyle="--")
plt.title("Порівняння апроксимації")
plt.legend()

# Графік розподілу експертів
plt.subplot(1, 2, 2)
plt.plot(x_train.numpy(), weights[:, 0].numpy(), label="Експерт 1", color="green")
plt.plot(x_train.numpy(), weights[:, 1].numpy(), label="Експерт 2", color="orange")
plt.title("Розподіл навантаження між експертами")
plt.xlabel("Вхід x")
plt.ylabel("Ймовірність вибору (Gate Weight)")
plt.legend()

plt.tight_layout()
plt.show()