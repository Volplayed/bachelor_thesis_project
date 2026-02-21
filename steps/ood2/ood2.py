import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Reproducibility
# =========================
torch.manual_seed(0)
np.random.seed(0)

# =========================
# Task Distribution
# =========================
class SineWaveTask:
    def __init__(self, ood=False):
        if ood:
            self.amplitude = np.random.uniform(5.0, 7.0)
            self.phase = np.random.uniform(np.pi, 2 * np.pi)
        else:
            self.amplitude = np.random.uniform(0.5, 4.0)
            self.phase = np.random.uniform(0, np.pi)

    def sample(self, k):
        x = torch.rand(k, 1) * 10 - 5
        y = self.amplitude * torch.sin(x + self.phase)
        return x, y


# =========================
# Task Encoder
# =========================
class TaskEncoder(nn.Module):
    def __init__(self, hidden_dim=32, emb_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim)
        )

    def forward(self, x, y):
        h = self.net(torch.cat([x, y], dim=1))
        return h.mean(dim=0, keepdim=True)


# =========================
# Meta-MoE
# =========================
class MetaMoE(nn.Module):
    def __init__(self, num_experts=4, emb_dim=16):
        super().__init__()

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
            for _ in range(num_experts)
        ])

        self.encoder = TaskEncoder(emb_dim=emb_dim)

        self.router = nn.Sequential(
            nn.Linear(1 + emb_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts)
        )

    def forward(self, x_query, x_support, y_support):
        task_emb = self.encoder(x_support, y_support)
        task_emb = task_emb.expand(x_query.size(0), -1)

        router_input = torch.cat([x_query, task_emb], dim=1)
        weights = F.softmax(self.router(router_input), dim=1)

        out = torch.zeros_like(x_query)
        for i, expert in enumerate(self.experts):
            out += weights[:, i:i+1] * expert(x_query)

        return out, weights


# =========================
# Meta-Training
# =========================
model = MetaMoE(num_experts=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

meta_steps = 5000

for step in range(meta_steps):
    task = SineWaveTask(ood=False)

    xs, ys = task.sample(20)
    xq, yq = task.sample(20)

    pred, _ = model(xq, xs, ys)
    loss = F.mse_loss(pred, yq)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print(f"[Meta-train] step {step} | loss {loss.item():.4f}")


# =========================
# Evaluation over many tasks
# =========================
def evaluate_many(num_tasks=100, ood=False):
    losses = []

    for _ in range(num_tasks):
        task = SineWaveTask(ood=ood)
        xs, ys = task.sample(5)
        xq, yq = task.sample(50)

        with torch.no_grad():
            pred, _ = model(xq, xs, ys)
            loss = F.mse_loss(pred, yq)

        losses.append(loss.item())

    return np.array(losses)


# =========================
# Run ID vs OOD benchmark
# =========================
id_losses = evaluate_many(num_tasks=100, ood=False)
ood_losses = evaluate_many(num_tasks=100, ood=True)

print("\n===== Узагальненість =====")
print(f"Серодньоквадратична похибка в околі (ID):  {id_losses.mean():.4f} ± {id_losses.std():.4f}")
print(f"Серодньоквадратична похибка в околі (OOD): {ood_losses.mean():.4f} ± {ood_losses.std():.4f}")
print(f"Різниця середнього значення похибок:     {(ood_losses.mean() - id_losses.mean()):.4f}")


# =========================
# Visualization (Distribution of Errors)
# =========================
plt.figure(figsize=(8, 5))
plt.hist(id_losses, bins=20, alpha=0.7, label="ID")
plt.hist(ood_losses, bins=20, alpha=0.7, label="OOD")
plt.xlabel("Средньоквадратична похибка")
plt.ylabel("Кількість завдань")
plt.title("Різниця розподілу похибок між ID та OOD")
plt.legend()
plt.tight_layout()
plt.show()
