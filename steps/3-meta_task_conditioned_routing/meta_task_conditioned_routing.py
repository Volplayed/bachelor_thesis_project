# Updated, thesis-ready experiment:
# Meta-trained MoE vs Non-meta MoE on UNSEEN sine task with visualization

from cProfile import label
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)

# -------------------------------
# Task distribution
# -------------------------------
class SineWaveTask:
    def __init__(self):
        self.amplitude = np.random.uniform(0.5, 4.0)
        self.phase = np.random.uniform(0, np.pi)

    def sample(self, k):
        x = torch.rand(k, 1) * 10 - 5
        y = self.amplitude * torch.sin(x + self.phase)
        return x, y


# -------------------------------
# Task Encoder
# -------------------------------
class TaskEncoder(nn.Module):
    def __init__(self, hidden=32, emb_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_dim)
        )

    def forward(self, x, y):
        h = self.net(torch.cat([x, y], dim=1))
        return h.mean(dim=0, keepdim=True)


# -------------------------------
# Meta-MoE
# -------------------------------
class MetaMoE(nn.Module):
    def __init__(self, num_experts=3, emb_dim=16):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1))
            for _ in range(num_experts)
        ])
        self.encoder = TaskEncoder(emb_dim=emb_dim)
        self.router = nn.Sequential(
            nn.Linear(1 + emb_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts)
        )

    def forward(self, xq, xs, ys):
        emb = self.encoder(xs, ys)
        emb = emb.expand(xq.size(0), -1)
        weights = F.softmax(self.router(torch.cat([xq, emb], dim=1)), dim=1)

        out = torch.zeros_like(xq)
        for i, expert in enumerate(self.experts):
            out += weights[:, i:i+1] * expert(xq)
        return out


# -------------------------------
# Non-meta MoE
# -------------------------------
class NonMetaMoE(nn.Module):
    def __init__(self, num_experts=3):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1))
            for _ in range(num_experts)
        ])
        self.router = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts)
        )

    def forward(self, x):
        w = F.softmax(self.router(x), dim=1)
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            out += w[:, i:i+1] * expert(x)
        return out


# -------------------------------
# Meta-training
# -------------------------------
meta_model = MetaMoE()
meta_opt = torch.optim.Adam(meta_model.parameters(), lr=1e-3)

for step in range(2000):
    task = SineWaveTask()
    xs, ys = task.sample(5)
    xq, yq = task.sample(20)

    pred = meta_model(xq, xs, ys)
    loss = F.mse_loss(pred, yq)

    meta_opt.zero_grad()
    loss.backward()
    meta_opt.step()


# -------------------------------
# Test on UNSEEN task
# -------------------------------
test_task = SineWaveTask()
support_x, support_y = test_task.sample(5)

x_test = torch.linspace(-5, 5, 200).unsqueeze(1)
y_true = test_task.amplitude * torch.sin(x_test + test_task.phase)

# Non-meta trained only on support
nonmeta = NonMetaMoE()
opt_nm = torch.optim.Adam(nonmeta.parameters(), lr=1e-3)

for _ in range(1000):
    pred = nonmeta(support_x)
    loss = F.mse_loss(pred, support_y)
    opt_nm.zero_grad()
    loss.backward()
    opt_nm.step()

with torch.no_grad():
    y_meta = meta_model(x_test, support_x, support_y)
    y_nonmeta = nonmeta(x_test)


# -------------------------------
# Visualization (thesis figures)
# -------------------------------

# Meta-MoE
plt.figure()
plt.scatter(support_x.numpy(), support_y.numpy(), label="Опорні точки (Support Set)")
plt.plot(x_test.numpy(), y_true.numpy(), label="Цільова функція")
plt.plot(x_test.numpy(), y_meta.numpy(), label="Мета-тренована модель")
plt.plot(x_test.numpy(), y_nonmeta.numpy(), label="Немета-тренована модель")
plt.legend()
plt.savefig("steps/3-meta_task_conditioned_routing/3-meta_vs_nonmeta_unseen.pdf", dpi=300)
plt.show()
