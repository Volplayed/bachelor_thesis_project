import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Geometry Task Generator
# ==========================================
class GeometryTaskGenerator:
    def __init__(self, mode='train'):
        self.mode = mode 
        
    def sample_task(self, num_samples=20):
        centers = torch.linspace(-4, 4, num_samples)
        widths  = torch.rand(num_samples) * 2.0 + 0.5
        x1 = centers - widths/2
        x2 = centers + widths/2
        
        if self.mode == 'train':
            if np.random.rand() > 0.5: 
                amp = np.random.uniform(1.0, 3.0)
                func = lambda x: amp * torch.sin(x + np.random.uniform(0, np.pi))
            else: 
                slope = np.random.uniform(0.5, 2.0)
                intercept = np.random.uniform(-2, 2)
                func = lambda x: slope * x + intercept
        elif self.mode == 'test':
            scale = np.random.uniform(0.15, 0.3)
            shift = np.random.uniform(-1, 1)
            func = lambda x: scale * (x - shift)**2

        y1, y2 = func(x1), func(x2)
        x_mid = (x1 + x2) / 2
        y_target = func(x_mid)
        
        inputs = torch.stack([x1, y1, x2, y2], dim=1)
        targets = y_target.unsqueeze(1)
        return inputs, targets

# ==========================================
# 2. Smooth Meta-MoE Model
# ==========================================
class SimpleExpert(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 1)
        )
    def functional_forward(self, x, params, prefix):
        x = F.linear(x, params[f'{prefix}.net.0.weight'], params[f'{prefix}.net.0.bias'])
        x = F.relu(x)
        x = F.linear(x, params[f'{prefix}.net.2.weight'], params[f'{prefix}.net.2.bias'])
        x = F.relu(x)
        x = F.linear(x, params[f'{prefix}.net.4.weight'], params[f'{prefix}.net.4.bias'])
        return x

class MetaMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 2
        self.gate_net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
        self.experts = nn.ModuleList([SimpleExpert(), SimpleExpert()])

    def forward(self, x, params=None, is_training=True):
        if params is None: params = dict(self.named_parameters())
        g = F.linear(x, params['gate_net.0.weight'], params['gate_net.0.bias'])
        logits = F.linear(torch.tanh(g), params['gate_net.2.weight'], params['gate_net.2.bias'])
        
        if is_training:
            weights = F.gumbel_softmax(logits, tau=1.0, hard=False, dim=-1)
        else:
            weights = F.softmax(logits, dim=-1) 
        
        expert_outputs = []
        for i in range(self.num_experts):
            out = self.experts[i].functional_forward(x, params, f'experts.{i}')
            expert_outputs.append(out)
        expert_outputs = torch.stack(expert_outputs, dim=-1).squeeze(-2)
        return torch.sum(weights * expert_outputs, dim=-1, keepdim=True), weights

# ==========================================
# 3. Meta-Training Loop
# ==========================================
def meta_train(model, steps=3000):
    gen = GeometryTaskGenerator(mode='train')
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    print("Pre-training Meta-Model...")
    
    for step in range(steps):
        inputs, targets = gen.sample_task(30)
        idx = torch.randperm(30)
        x_sup, y_sup = inputs[idx[:10]], targets[idx[:10]]
        x_qry, y_qry = inputs[idx[10:]], targets[idx[10:]]
        
        params = dict(model.named_parameters())
        for _ in range(2): 
            p, _ = model(x_sup, params, is_training=True)
            grads = torch.autograd.grad(F.mse_loss(p, y_sup), params.values(), create_graph=True)
            params = {n: p - 0.05 * g for (n, p), g in zip(params.items(), grads)}
        
        loss = F.mse_loss(model(x_qry, params, is_training=True)[0], y_qry)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

def train_scratch(x_sup, y_sup, balance_coef=0.0):
    model = MetaMoE()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    
    for _ in range(200): 
        preds, weights = model(x_sup, is_training=True)
        task_loss = F.mse_loss(preds, y_sup)
        
        if balance_coef > 0:
            usage = weights.mean(dim=0)
            target = torch.ones_like(usage) / 2
            loss = task_loss + (balance_coef * 2.0 * F.mse_loss(usage, target))
        else:
            loss = task_loss
        opt.zero_grad(); loss.backward(); opt.step()
    return model, dict(model.named_parameters())

# ==========================================
# 4. Strict Comparison Logic
# ==========================================
def run_full_comparison():
    gen = GeometryTaskGenerator(mode='test')
    
    # 1. Generate a large pool of points from ONE task
    # We sample 150 points total from the same parabola
    pool_inputs, pool_targets = gen.sample_task(150)
    
    # 2. Sort by X-axis to ensure we pick support points that span the space
    x_mids = (pool_inputs[:, 0] + pool_inputs[:, 2]) / 2
    sorted_idx = torch.argsort(x_mids)
    
    pool_inputs = pool_inputs[sorted_idx]
    pool_targets = pool_targets[sorted_idx]
    
    # 3. SPLIT: Support (10) vs Query (140)
    # We pick every 15th point as support to span the range evenly
    indices = np.arange(150)
    support_mask = np.zeros(150, dtype=bool)
    support_mask[::15] = True # Picks indices 0, 15, 30... (10 points total)
    
    # Create the disjoint sets
    x_sup = pool_inputs[support_mask]
    y_sup = pool_targets[support_mask]
    
    x_query = pool_inputs[~support_mask] # The other 140 points
    y_query = pool_targets[~support_mask]
    
    print("\nData Split:")
    print(f"  Support Set: {len(x_sup)} points (Used for Fine-Tuning)")
    print(f"  Query Set:   {len(x_query)} points (Used for Inference/Plotting)")
    
    # 1. Meta-MoE
    meta_model_init = meta_train(MetaMoE(), steps=3000)
    params_meta = dict(meta_model_init.named_parameters())
    # Adapt using ONLY x_sup
    for _ in range(5):
        p, _ = meta_model_init(x_sup, params_meta, is_training=True)
        grads = torch.autograd.grad(F.mse_loss(p, y_sup), params_meta.values())
        params_meta = {n: p - 0.05 * g for (n, p), g in zip(params_meta.items(), grads)}

    # 2. Scratch Models (Train on ONLY x_sup)
    model_nb, params_nb = train_scratch(x_sup, y_sup, balance_coef=0.0)
    model_b, params_b = train_scratch(x_sup, y_sup, balance_coef=1.0)

    # Plotting Data (Using x_query)
    # Recalculate x_mids for the query set for plotting
    x_plot = (x_query[:, 0] + x_query[:, 2]) / 2
    y_true = y_query
    
    models = [
        (meta_model_init, params_meta, "Meta-MoE (Ours)"),
        (model_nb, params_nb, "Standard MoE (No Bal)"),
        (model_b, params_b, "Standard MoE (Balanced)")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    
    for i, (model, params, title) in enumerate(models):
        with torch.no_grad():
            # INFERENCE on x_query (Unseen data)
            preds, weights = model(x_query, params, is_training=False)
            
        # Row 1: Predictions
        ax = axes[0, i]
        ax.set_title(title)
        ax.plot(x_plot, y_true, 'k--', label='True', alpha=0.5)
        ax.plot(x_plot, preds, 'b-', linewidth=2, label='Pred (Unseen)')
        # Show where the support points WERE (for reference)
        ax.scatter((x_sup[:,0]+x_sup[:,2])/2, y_sup, c='green', s=80, zorder=5, label='Support (Seen)')
        ax.set_ylim(-1, 8)
        if i==0: ax.legend()
        ax.grid(alpha=0.3)

        # Row 2: Gating
        ax = axes[1, i]
        ax.set_title("Expert Usage")
        ax.plot(x_plot, preds, 'b-', alpha=0.1) 
        ax.fill_between(x_plot.flatten(), -2, 10, color='red', alpha=0.3, 
                       where=(weights[:, 0] > 0.5), label='Exp A')
        ax.fill_between(x_plot.flatten(), -2, 10, color='blue', alpha=0.3, 
                       where=(weights[:, 1] > 0.5), label='Exp B')
        ax.set_ylim(-1, 8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_full_comparison()