"""
Path 2 of RMPC-Net: Reaction-Diffusion spreading layer (Fisher-KPP / heat-equation
family, real mathematical-biology equation) -- models how an "activation" level
diffuses and reacts across a small graph connecting the two modalities' feature
channels over discretized time, a genuinely different physical mechanism than
Kuramoto/Lohe PHASE synchrony (Path 1): this models AMPLITUDE spreading and
recruitment/suppression, the real, citable analogy being activation/inhibition
spreading in neural population models (Wilson-Cowan-style dynamics).

Equation:
    du_i/dt = D * sum_j A_ij (u_j - u_i)  +  r * u_i (1 - u_i)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionAdjacencyHead(nn.Module):
    """Real per-sample diffusion-strength matrix A_ij = f(h_i, h_j) -- same
    per-sample-coupling principle validated in Round 2/3 (different physical
    role: amplitude diffusion strength, not phase coupling strength).
    """

    def __init__(self, modality_dims: dict, hidden: int = 16, max_a: float = 2.0):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        n = len(self.modalities)
        in_dim = sum(modality_dims.values())
        self.n = n
        self.max_a = max_a
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, n * (n - 1)))
        self._idx = [(i, j) for i in range(n) for j in range(n) if i != j]

    def forward(self, h_concat: torch.Tensor) -> torch.Tensor:
        B = h_concat.shape[0]
        raw = torch.sigmoid(self.net(h_concat)) * self.max_a  # A_ij >= 0 (real diffusion strength, non-negative)
        A = torch.zeros(B, self.n, self.n, device=h_concat.device, dtype=h_concat.dtype)
        for k, (i, j) in enumerate(self._idx):
            A[:, i, j] = raw[:, k]
        return A


class ReactionDiffusionLayer(nn.Module):
    """Integrates du_i/dt = D*sum_j A_ij(u_j-u_i) + r*u_i(1-u_i) via RK4, with u
    clamped to [0,1] after each step (the logistic reaction term is only
    physically meaningful on a bounded state -- real, standard practice for
    Fisher-KPP-type simulations).
    """

    def __init__(self, n_nodes: int, n_steps: int = 20, dt: float = 0.05):
        super().__init__()
        self.n = n_nodes
        self.n_steps = n_steps
        self.dt = dt
        self.log_D = nn.Parameter(torch.tensor(0.0))   # D = softplus(log_D) > 0
        self.log_r = nn.Parameter(torch.tensor(0.0))   # r = softplus(log_r) > 0

    def _deriv(self, u: torch.Tensor, A: torch.Tensor, D: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        # u: (B, n, d)   A: (B, n, n)   D, r: scalars
        diff = u.unsqueeze(1) - u.unsqueeze(2)          # (B, n_i, n_j, d) = u_i - u_j
        diffusion = -(A.unsqueeze(-1) * diff).sum(dim=2)  # sum_j A_ij (u_j - u_i)  [note sign]
        reaction = r * u * (1 - u)
        return D * diffusion + reaction

    def forward(self, u0: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """u0: (B, n, d) in [0,1]. A: (B, n, n) real per-sample diffusion strength.
        Returns u_T: (B, n, d), clamped to [0,1].
        """
        D = F.softplus(self.log_D)
        r = F.softplus(self.log_r)
        u = u0
        dt = self.dt
        for _ in range(self.n_steps):
            k1 = self._deriv(u, A, D, r)
            k2 = self._deriv((u + dt / 2 * k1).clamp(0, 1), A, D, r)
            k3 = self._deriv((u + dt / 2 * k2).clamp(0, 1), A, D, r)
            k4 = self._deriv((u + dt * k3).clamp(0, 1), A, D, r)
            u = (u + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)).clamp(0, 1)
        return u


if __name__ == "__main__":
    # Sanity check (plan verification step 1): known adjacency + known D, r ->
    # confirm a fresh model recovers the true dynamics from simulated trajectories.
    torch.manual_seed(0)
    np.random.seed(0)
    N, D_NODE = 300, 3
    true_A = torch.zeros(N, 2, 2)
    true_A[:, 0, 1] = 1.2
    true_A[:, 1, 0] = 1.2
    u0 = torch.rand(N, 2, D_NODE)

    true_layer = ReactionDiffusionLayer(2, n_steps=20, dt=0.05)
    with torch.no_grad():
        true_layer.log_D.fill_(np.log(np.expm1(0.8)))  # softplus^-1(0.8)
        true_layer.log_r.fill_(np.log(np.expm1(0.5)))
        u_target = true_layer(u0, true_A).detach()

    learn_layer = ReactionDiffusionLayer(2, n_steps=20, dt=0.05)
    head = DiffusionAdjacencyHead({"a": 4, "b": 4})
    dummy_feat = torch.randn(N, 8)
    opt = torch.optim.Adam(list(learn_layer.parameters()) + list(head.parameters()), lr=0.05)

    for epoch in range(400):
        opt.zero_grad()
        A_pred = head(dummy_feat) * 0 + true_A  # isolate D,r recovery first (A given, not learned here)
        pred = learn_layer(u0, A_pred)
        loss = F.mse_loss(pred, u_target)
        loss.backward()
        opt.step()

    D_learned = F.softplus(learn_layer.log_D).item()
    r_learned = F.softplus(learn_layer.log_r).item()
    print(f"Final loss: {loss.item():.6f}")
    print(f"True D=0.8, learned D={D_learned:.4f}")
    print(f"True r=0.5, learned r={r_learned:.4f}")
    passed = abs(D_learned - 0.8) < 0.15 and abs(r_learned - 0.5) < 0.15
    print(f"SANITY CHECK {'PASSED' if passed else 'FAILED'}: reaction-diffusion layer "
          f"{'correctly recovers' if passed else 'FAILS to recover'} known D, r from simulated trajectories.")
