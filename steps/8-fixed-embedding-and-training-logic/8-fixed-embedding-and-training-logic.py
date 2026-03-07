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
            nn.Linear(1 + emb_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_experts)
        )

    def forward(self, x_query, task_emb):
        # Pass the pre-calculated task_emb instead of raw support sets
        task_emb_expanded = task_emb.expand(x_query.size(0), -1)
        router_input = torch.cat([x_query, task_emb_expanded], dim=1)
        weights = F.softmax(self.router(router_input), dim=1)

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
meta_lr = 0.001

meta_optimizer = torch.optim.Adam(model.parameters(), lr=meta_lr)

for step in range(meta_steps):

    # Sample ONE task
    task = SineWaveTask(ood=False)
    xs, ys = task.sample(20)
    xq, yq = task.sample(20)

    # -------- Inner Loop --------
    fast_weights = dict(model.named_parameters())
    
    # Encoder is used to get task identity, but not adapted in inner loop
    with torch.no_grad(): 
        task_emb = model.encoder(xs, ys)

    for _ in range(inner_steps):
        pred_support, _ = functional_call(model, fast_weights, (xs, task_emb))
        loss_s = F.mse_loss(pred_support, ys)

        # allow_unused=True prevents the crash for encoder params
        grads = torch.autograd.grad(
            loss_s,
            fast_weights.values(),
            create_graph=True,
            allow_unused=True 
        )

        # Update only the params that actually produced a gradient (Experts/Router)
        fast_weights = {
            name: (param - inner_lr * grad if grad is not None else param)
            for (name, param), grad in zip(fast_weights.items(), grads)
        }

    # -------- Meta Loss (Query Set) --------
    pred_query, _ = functional_call(model, fast_weights, (xq, task_emb))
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
        # 1. Sample new task
        task = SineWaveTask(ood=ood)
        xs, ys = task.sample(20) # Support set
        xq, yq = task.sample(20) # Query set

        # 2. Prepare local copy for adaptation
        fast_model = copy.deepcopy(model)
        optimizer = torch.optim.SGD(fast_model.parameters(), lr=inner_lr)

        # 3. Extract Task Identity (Fixed for this task)
        with torch.no_grad():
            task_emb = fast_model.encoder(xs, ys)

        # 4. Adapt at test time using the support set
        for _ in range(adapt_steps):
            # Signature must match forward(x, task_emb)
            pred_support, _ = fast_model(xs, task_emb)
            loss_support = F.mse_loss(pred_support, ys)

            optimizer.zero_grad()
            loss_support.backward()
            optimizer.step()

        # 5. Evaluate on query set with the adapted weights
        with torch.no_grad():
            # Use the same task_emb for the query set
            pred_query, _ = fast_model(xq, task_emb)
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

    fast_model = copy.deepcopy(model)
    
    # 1. Get Task Embedding first
    with torch.no_grad():
        task_emb = fast_model.encoder(xs, ys)

    # 2. Setup Optimizer (only for experts/router ideally)
    optimizer = torch.optim.SGD(fast_model.parameters(), lr=inner_lr)

    # 3. Adapt on support set using the FIXED task_emb
    for _ in range(adapt_steps):
        # NEW SIGNATURE: (x, task_emb)
        pred_support, _ = fast_model(xs, task_emb) 
        loss_support = F.mse_loss(pred_support, ys)

        optimizer.zero_grad()
        loss_support.backward()
        optimizer.step()

    # 4. Evaluate on query set
    with torch.no_grad():
        pred, weights = fast_model(x_test, task_emb)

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
plt.title("Різниця розподілу похибок між ID та OOD")
plt.legend()
plt.tight_layout()
plt.show()