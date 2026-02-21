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
            # OOD: larger amplitude + shifted phase
            self.amplitude = np.random.uniform(5.0, 7.0)
            self.phase = np.random.uniform(np.pi, 2 * np.pi)
        else:
            # ID: training distribution
            self.amplitude = np.random.uniform(0.5, 4.0)
            self.phase = np.random.uniform(0, np.pi)

    def sample(self, k):
        x = torch.rand(k, 1) * 10 - 5
        y = self.amplitude * torch.sin(x + self.phase)
        return x, y


# =========================
# Task Encoder (Permutation Invariant)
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
# Meta-Learning Mixture of Experts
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

    xs, ys = task.sample(20)     # support set (few-shot)
    xq, yq = task.sample(20)    # query set

    pred, _ = model(xq, xs, ys)
    loss = F.mse_loss(pred, yq)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print(f"[Meta-train] step {step} | loss {loss.item():.4f}")


# =========================
# Evaluation Function
# =========================
def evaluate(ood=False):
    task = SineWaveTask(ood=ood)

    xs, ys = task.sample(5)

    x_test = torch.linspace(-5, 5, 200).unsqueeze(1)
    y_true = task.amplitude * torch.sin(x_test + task.phase)

    with torch.no_grad():
        pred, weights = model(x_test, xs, ys)

    return x_test, y_true, pred, weights


# =========================
# ID vs OOD Evaluation
# =========================
x_id, y_id, p_id, w_id = evaluate(ood=False)
x_ood, y_ood, p_ood, w_ood = evaluate(ood=True)


# =========================
# Visualization (THESIS FIGURES)
# =========================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(x_id.numpy(), y_id.numpy(), label="Цільова функція (ID)")
plt.plot(x_id.numpy(), p_id.numpy(), label="Результат моделі")
plt.title("Завдання у околі (ID)")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(x_ood.numpy(), y_ood.numpy(), label="Цільова функція (OOD)")
plt.plot(x_ood.numpy(), p_ood.numpy(), label="Результат моделі")
plt.title("Завдання за межами околу (OOD)")
plt.legend()

plt.tight_layout()
plt.show()


# =========================
# Router Behavior (Interpretability)
# =========================
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.bar(range(w_id.size(1)), w_id.mean(dim=0).numpy())
plt.title("Середні ваги експертів (ID)")

plt.subplot(1, 2, 2)
plt.bar(range(w_ood.size(1)), w_ood.mean(dim=0).numpy())
plt.title("Середні ваги експертів (OOD)")

plt.tight_layout()
plt.show()