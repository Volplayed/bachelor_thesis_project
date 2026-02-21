import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Geometry Task Generator & Composition Logic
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
        
        y1, y2 = func(x1), func(x2)
        x_mid = (x1 + x2) / 2
        y_target = func(x_mid)
        return torch.stack([x1, y1, x2, y2], dim=1), y_target.unsqueeze(1)

    def get_random_compositional_task(self):
        """
        Creates a scenario where the model must learn two primitives and compose them.
        """
        split_x = np.random.uniform(-1.5, 1.5)
        
        def get_primitive():
            choice = np.random.choice(['line', 'parabola', 'sine'])
            if choice == 'line':
                slope = np.random.uniform(0.5, 1.5) * (1 if np.random.rand()>0.5 else -1)
                intercept = np.random.uniform(-1, 1)
                name = "Line"
                func = lambda x: slope * x + intercept
            elif choice == 'parabola':
                scale = np.random.uniform(0.15, 0.3)
                shift = np.random.uniform(-2, 2)
                height = np.random.uniform(-1, 1)
                name = "Parabola"
                func = lambda x: scale * (x - shift)**2 + height
            elif choice == 'sine':
                amp = np.random.uniform(1.0, 2.0)
                freq = np.random.uniform(0.8, 1.2)
                phase = np.random.uniform(0, np.pi)
                name = "Sine"
                func = lambda x: amp * torch.sin(freq * x + phase)
            return func, name

        func_L, name_L = get_primitive()
        func_R, name_R = get_primitive()
        
        # Mixed Support Set (10 L, 10 R)
        x_L_sup = torch.linspace(-4, 4, 10) 
        x_R_sup = torch.linspace(-4, 4, 10)
        
        def build_inputs(x_centers, func):
            widths = torch.rand_like(x_centers) * 0.5 + 0.5
            x1 = x_centers - widths/2
            x2 = x_centers + widths/2
            y1, y2 = func(x1), func(x2)
            xm = (x1 + x2)/2
            yt = func(xm)
            return torch.stack([x1, y1, x2, y2], dim=1), yt.unsqueeze(1)

        sup_L_in, sup_L_tar = build_inputs(x_L_sup, func_L)
        sup_R_in, sup_R_tar = build_inputs(x_R_sup, func_R)
        
        x_comb = torch.cat([sup_L_in, sup_R_in], dim=0)
        y_comb = torch.cat([sup_L_tar, sup_R_tar], dim=0)
        idx = torch.randperm(20)
        x_sup = x_comb[idx]
        y_sup = y_comb[idx]
        
        # Query Set (Composite)
        x_q_centers = torch.linspace(-4, 4, 150)
        widths = torch.rand_like(x_q_centers) * 0.2 + 0.1
        x1q = x_q_centers - widths/2
        x2q = x_q_centers + widths/2
        
        y1q, y2q, ytq = [], [], []
        for i in range(len(x_q_centers)):
            xm = x_q_centers[i]
            f = func_L if xm < split_x else func_R
            y1q.append(f(x1q[i])); y2q.append(f(x2q[i])); ytq.append(f(xm))
            
        x_qry = torch.stack([x1q, torch.tensor(y1q), x2q, torch.tensor(y2q)], dim=1)
        y_qry = torch.tensor(ytq).unsqueeze(1)
        
        desc = f"{name_L} | {name_R}"
        return x_sup, y_sup, x_qry, y_qry, desc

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
        x = F.elu(x)
        x = F.linear(x, params[f'{prefix}.net.2.weight'], params[f'{prefix}.net.2.bias'])
        x = F.elu(x)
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
# 3. Training & Evaluation
# ==========================================
def meta_train(model, steps=3000):
    gen = GeometryTaskGenerator(mode='train')
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    print("Pre-training Meta-Model...")
    for step in range(steps):
        inputs, targets = gen.sample_task(1000)
        idx = torch.randperm(1000)
        x_sup, y_sup = inputs[idx[:900]], targets[idx[:900]]
        x_qry, y_qry = inputs[idx[900:]], targets[idx[900:]]
        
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

def run_5_compositional_tests():
    gen = GeometryTaskGenerator()
    meta_model = meta_train(MetaMoE(), steps=3000)
    initial_params = {k: v.clone() for k, v in meta_model.named_parameters()}
    
    print("\nStarting Evaluation on 5 Random Complex Tasks...")
    
    # 5 Rows (Tasks) x 3 Cols (Models)
    fig, axes = plt.subplots(5, 3, figsize=(10, 8))
    plt.subplots_adjust(hspace=0.4, wspace=0.2)
    
    for i in range(5):
        # 1. Get Data
        x_sup, y_sup, x_qry, y_qry, desc = gen.get_random_compositional_task()
        x_plot = (x_qry[:,0] + x_qry[:,2])/2
        
        # 2. Train Models
        # A. Meta-MoE (Adapt)
        params_meta = {k: v.clone().requires_grad_(True) for k, v in initial_params.items()}
        for _ in range(20):
            p, _ = meta_model(x_sup, params_meta, is_training=True)
            grads = torch.autograd.grad(F.mse_loss(p, y_sup), params_meta.values())
            params_meta = {n: p - 0.05 * g for (n, p), g in zip(params_meta.items(), grads)}
            
        # B. Scratch (No Bal)
        model_nb, params_nb = train_scratch(x_sup, y_sup, balance_coef=0.0)
        
        # C. Scratch (Balanced)
        model_b, params_b = train_scratch(x_sup, y_sup, balance_coef=1.0)
        
        # 3. Plotting
        models = [
            (meta_model, params_meta, "Meta-MoE"),
            (model_nb, params_nb, "Scratch (No Bal)"),
            (model_b, params_b, "Scratch (Balanced)")
        ]
        
        for col, (model, params, name) in enumerate(models):
            ax = axes[i, col]
            
            with torch.no_grad():
                preds, weights = model(x_qry, params, is_training=False)
            
            # Draw Expert Usage (Background)
            ax.fill_between(x_plot.flatten(), -10, 10, color='red', alpha=0.2, 
                           where=(weights[:, 0] > 0.5), label='Exp A')
            ax.fill_between(x_plot.flatten(), -10, 10, color='blue', alpha=0.2, 
                           where=(weights[:, 1] > 0.5), label='Exp B')
            
            # Draw Functions
            ax.plot(x_plot, y_qry, 'k--', label='True', alpha=0.6)
            ax.plot(x_plot, preds, 'b-', linewidth=2, label='Pred')
            
            # Formatting
            if col == 1: ax.set_title(f"Task {i+1}: {desc}\n{name}", fontsize=11, fontweight='bold')
            else: ax.set_title(name, fontsize=10)
            
            ax.set_ylim(y_qry.min()-1, y_qry.max()+1)
            ax.grid(alpha=0.3)
            
            if i == 0 and col == 0: ax.legend(loc='upper right', fontsize=8)

    plt.suptitle("Compositional Generalization: 5 Random Tasks x 3 Models", fontsize=16)
    plt.show()

if __name__ == "__main__":
    run_5_compositional_tests()