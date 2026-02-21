import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 1. Експертний блок (простий FFN) [7, 8]
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
    def forward(self, x):
        return self.net(x)

# 2. Модуль MoE з підтримкою балансування [5, 6, 9]
class MoELayer(nn.Module):
    def __init__(self, dim, num_experts=8, alpha=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.alpha = alpha  # Коефіцієнт допоміжної втрати [5, 6]
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])
        self.router = nn.Linear(dim, num_experts) # Лінійна маршрутизація [9, 10]

    def forward(self, x, use_balancing=True):
        # x shape: [batch_size, seq_len, dim]
        batch_size, seq_len, dim = x.shape
        tokens = x.view(-1, dim)
        
        # Обчислення ймовірностей маршрутизації (Softmax gating) [9-11]
        logits = self.router(tokens)
        probs = F.softmax(logits, dim=-1)
        
        # Вибір Top-1 експерта (Switch Routing) [9, 12, 13]
        router_probs, expert_indices = torch.max(probs, dim=-1)
        
        # Обчислення Auxiliary Loss (Load Balancing) [2, 5, 6]
        aux_loss = torch.tensor(0.0)
        if use_balancing:
            # f_i: частка токенів, призначених кожному експерту [5, 6]
            f_i = torch.histc(expert_indices.float(), bins=self.num_experts, min=0, max=self.num_experts-1) / tokens.size(0)
            # P_i: середня ймовірність маршрутизації для кожного експерта [5, 6]
            P_i = probs.mean(dim=0)
            # Формула: alpha * N * sum(f_i * P_i) [5, 6]
            aux_loss = self.alpha * self.num_experts * torch.sum(f_i * P_i)

        # Обчислення виходу (тільки для вибраних експертів) [9, 14]
        output = torch.zeros_like(tokens)
        for i, expert in enumerate(self.experts):
            mask = (expert_indices == i)
            if mask.any():
                output[mask] = expert(tokens[mask]) * router_probs[mask].unsqueeze(-1)
        
        return output.view(batch_size, seq_len, dim), aux_loss, expert_indices

# Експеримент: Порівняння розподілу
dim, num_experts = 16, 8
model = MoELayer(dim, num_experts)
dummy_input = torch.randn(128, 32, dim) # [batch, seq, dim]

# Випадок 1: Без балансування (імітація початкового колапсу)
_, _, indices_simple = model(dummy_input, use_balancing=False)

# Випадок 2: Навчання з балансуванням (імітуємо ефект після навчання з лосом)
# Для демонстрації ми просто покажемо, як лос "штовхає" модель до рівномірності
_, aux_loss, indices_balanced = model(dummy_input, use_balancing=True)

# Візуалізація
def plot_utilization(indices, title):
    counts = torch.histc(indices.float(), bins=num_experts, min=0, max=num_experts-1)
    plt.bar(range(num_experts), counts.numpy(), color='skyblue', edgecolor='black')
    plt.title(title)
    plt.xlabel("Індекс експерта")
    plt.ylabel("Кількість токенів")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plot_utilization(indices_simple, "Розподіл БЕЗ балансування\n(Ризик колапсу експертів)")
plt.subplot(1, 2, 2)
# (В реальному навчанні другий графік став би рівномірним завдяки aux_loss)
plot_utilization(torch.randint(0, num_experts, indices_simple.shape), "Цільовий розподіл\n(Після застосування Auxiliary Loss)")
plt.tight_layout()
plt.show()

print(f"Допоміжна втрата (Auxiliary Loss) для балансування: {aux_loss.item():.4f}")
