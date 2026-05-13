import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.func import functional_call
import copy

# =========================
# Reproducibility
# =========================
torch.manual_seed(0)
np.random.seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        x = torch.rand(k, 1).to(device) * 10 - 5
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
# Meta-MoE Model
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
            nn.Linear(emb_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts)
        )

    def forward(self, x_query, x_support, y_support):
        task_emb = self.encoder(x_support, y_support)
        task_emb = task_emb.expand(x_query.size(0), -1)

        routing_logits = self.router(task_emb)  # shape (1, num_experts)
        weights = F.softmax(routing_logits, dim=1)
        weights = weights.expand(x_query.size(0), -1)

        out = torch.zeros_like(x_query)
        for i, expert in enumerate(self.experts):
            out += weights[:, i:i+1] * expert(x_query)

        return out, weights


# =========================
# MAML Meta-Training
# =========================
model = MetaMoE(num_experts=4).to(device)

meta_steps = 5000
inner_steps = 5
inner_lr = 0.01
meta_lr = 0.001   # smaller than Reptile (important!)

meta_optimizer = torch.optim.Adam(model.parameters(), lr=meta_lr)

for step in range(meta_steps):

    # Sample task
    task = SineWaveTask(ood=False)
    xs, ys = task.sample(5)
    xq, yq = task.sample(20)

    # -------- Inner Loop --------
    fast_weights = dict(model.named_parameters())

    for _ in range(inner_steps):
        pred_support, _ = functional_call(model, fast_weights, (xs, xs, ys))
        loss_support = F.mse_loss(pred_support, ys)

        grads = torch.autograd.grad(
            loss_support,
            fast_weights.values(),
            create_graph=True
        )

        fast_weights = {
            name: param - inner_lr * grad
            for (name, param), grad in zip(fast_weights.items(), grads)
        }

    # -------- Meta Loss (Query Set) --------
    pred_query, _ = functional_call(model, fast_weights, (xq, xs, ys))
    loss_query = F.mse_loss(pred_query, yq)

    # -------- Meta Update --------
    meta_optimizer.zero_grad()
    loss_query.backward()
    meta_optimizer.step()

    if step % 500 == 0:
        print(f"[MAML] step {step} | Query loss: {loss_query.item():.4f}")



# =========================
# Evaluation (with adaptation)
# =========================
def evaluate_many(num_tasks=100, ood=False, adapt_steps=5):
    losses = []

    for _ in range(num_tasks):
        task = SineWaveTask(ood=ood)
        xs, ys = task.sample(20)
        xq, yq = task.sample(20)

        fast_model = copy.deepcopy(model)
        optimizer = torch.optim.SGD(fast_model.parameters(), lr=inner_lr)

        # Adapt at test time
        for _ in range(adapt_steps):
            pred_support, _ = fast_model(xs, xs, ys)
            loss_support = F.mse_loss(pred_support, ys)

            optimizer.zero_grad()
            loss_support.backward()
            optimizer.step()

        with torch.no_grad():
            pred_query, _ = fast_model(xq, xs, ys)
            loss_query = F.mse_loss(pred_query, yq)

        losses.append(loss_query.item())

    return np.array(losses)


# =========================
# Single Task Evaluation (with adaptation)
# =========================
def evaluate_single(ood=False, adapt_steps=5):
    task = SineWaveTask(ood=ood)

    xs, ys = task.sample(20)

    x_test = torch.linspace(-5, 5, 200).unsqueeze(1).to(device)
    y_true = task.amplitude * torch.sin(x_test + task.phase)

    # Clone model for adaptation
    fast_model = copy.deepcopy(model)
    optimizer = torch.optim.SGD(fast_model.parameters(), lr=inner_lr)

    # -------- Adapt on support set --------
    for _ in range(adapt_steps):
        pred_support, _ = fast_model(xs, xs, ys)
        loss_support = F.mse_loss(pred_support, ys)

        optimizer.zero_grad()
        loss_support.backward()
        optimizer.step()

    # -------- Evaluate on dense test grid --------
    with torch.no_grad():
        pred, weights = fast_model(x_test, xs, ys)

    return x_test.cpu(), y_true.cpu(), pred.cpu(), weights.cpu()


# =========================
# ID vs OOD Evaluation
# =========================
x_id, y_id, p_id, w_id = evaluate_single(ood=False)
x_ood, y_ood, p_ood, w_ood = evaluate_single(ood=True)


# =========================
# Visualization (Function Fit)
# =========================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(x_id.numpy(), y_id.numpy(), label="Цільова функція (ID)")
plt.plot(x_id.numpy(), p_id.numpy(), label="Результат моделі")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(x_ood.numpy(), y_ood.numpy(), label="Цільова функція (OOD)")
plt.plot(x_ood.numpy(), p_ood.numpy(), label="Результат моделі")
plt.legend()

plt.tight_layout()

plt.savefig("steps/7-1-task-level-routing/9-accuracy.pdf")
plt.show()



# =========================
# Router Behavior (Interpretability)
# =========================
plt.figure(figsize=(10, 4))

num_experts = w_id.size(1)
experts_x = range(num_experts)

# Графік розподілу для ID-завдань
plt.subplot(1, 2, 1)
plt.bar(experts_x, w_id.mean(dim=0).numpy(), color='#3498db', edgecolor='black')
plt.xlabel("Номер експерта")
plt.ylabel("Середня вага (Ймовірність вибору)")
plt.xticks(experts_x)
plt.ylim(0, 1.05)

# Графік розподілу для OOD-завдань
plt.subplot(1, 2, 2)
plt.bar(experts_x, w_ood.mean(dim=0).numpy(), color='#e74c3c', edgecolor='black')
plt.xlabel("Номер експерта")
plt.ylabel("Середня вага (Ймовірність вибору)")
plt.xticks(experts_x)
plt.ylim(0, 1.05)

plt.tight_layout()
plt.savefig("steps/7-1-task-level-routing/9-average_experts.pdf")
plt.show()

# =========================
# Run ID vs OOD Benchmark
# =========================
id_losses = evaluate_many(num_tasks=100, ood=False)
ood_losses = evaluate_many(num_tasks=100, ood=True)

print("\n===== Узагальненість (MaML)=====")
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
plt.legend()
plt.tight_layout()
plt.savefig("steps/7-1-task-level-routing/9-accuracy_hist.pdf")
plt.show()