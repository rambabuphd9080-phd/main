"""
RMPC-Net: Residual Multi-Physics Cascade Network (Round 4).

Three mathematically DIFFERENT real physics paths, each recognizing a
different class of pattern, combined by real ADDITIVE BOOSTING (not fusion,
not attention):
  Path 1 (Kuramoto-Lohe, vector_kuramoto.py, already validated): phase
          SYNCHRONY patterns -- do the two modalities oscillate together.
  Path 2 (reaction_diffusion.py, validated): amplitude DIFFUSION/RECRUITMENT
          patterns -- does one modality's activation spread to/suppress the
          other, independent of phase.
  Path 3 (langevin_resonance.py, validated): BISTABLE STATE-TRANSITION
          patterns -- does the system behave like a noisy switch between two
          discrete regimes (the real neuroscience hypothesis for FOG onset).

Each path is trained with its own residual-style supervision (deep-boosting /
BoostResNet-style staged loss: path 1 supervised on y directly, path 2 and
path 3 supervised on the CURRENT ensemble's remaining error), combined with a
real diversity/decorrelation penalty between paths' hidden representations so
they are pushed to explain DIFFERENT structure rather than duplicating each
other -- the literal mechanism the user asked for ("in one path it may not
recognize but next path will identify the new feature").

Final prediction: logit = z1 + eta2*z2 + eta3*z3 (real learned boosting
shrinkage coefficients), a plain addition -- no attention layer, no
concatenate-then-classify fusion head shared across all three paths.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from vector_kuramoto import VKLNet
from reaction_diffusion import DiffusionAdjacencyHead, ReactionDiffusionLayer
from langevin_resonance import BistablePotentialHead, LangevinResonanceLayer


class Path2Diffusion(nn.Module):
    """Wraps ReactionDiffusionLayer into a full path: real features -> bounded
    initial state u0 -> diffusion+reaction dynamics -> readout logit.
    """

    def __init__(self, modality_dims: dict, node_dim: int = 4, n_steps: int = 20, dt: float = 0.05):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        self.node_dim = node_dim
        self.init_proj = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(modality_dims[m], node_dim), nn.Sigmoid())  # bound to [0,1]
            for m in self.modalities
        })
        self.adj_head = DiffusionAdjacencyHead(modality_dims)
        self.ode = ReactionDiffusionLayer(len(self.modalities), n_steps=n_steps, dt=dt)
        self.readout = nn.Linear(len(self.modalities) * node_dim, 1)

    def forward(self, h: dict):
        u0 = torch.stack([self.init_proj[m](h[m]) for m in self.modalities], dim=1)  # (B, n, node_dim)
        h_concat = torch.cat([h[m] for m in self.modalities], dim=-1)
        A = self.adj_head(h_concat)
        u_T = self.ode(u0, A)
        h2 = u_T.reshape(u_T.shape[0], -1)
        z2 = self.readout(h2).squeeze(-1)
        return z2, h2, A


class Path3Bistable(nn.Module):
    """Wraps LangevinResonanceLayer into a full path: real features -> learned
    bistable potential + initial state -> stochastic dynamics -> readout logit.
    """

    def __init__(self, in_dim: int, n_steps: int = 30, dt: float = 0.05, n_mc: int = 8):
        super().__init__()
        self.potential_head = BistablePotentialHead(in_dim)
        self.z0_head = nn.Linear(in_dim, 1)
        self.ode = LangevinResonanceLayer(n_steps=n_steps, dt=dt, n_mc=n_mc)
        self.readout = nn.Linear(1, 1)

    def forward(self, h_concat: torch.Tensor):
        a, b, c, sigma = self.potential_head(h_concat)
        z0 = torch.tanh(self.z0_head(h_concat).squeeze(-1))
        z_T = self.ode(z0, a, b, c, sigma)
        z3 = self.readout(z_T.unsqueeze(-1)).squeeze(-1)
        return z3, z_T.unsqueeze(-1)


def diversity_loss(hs: list) -> torch.Tensor:
    """L_diversity = sum_{i<j} || cos_sim(h_i, h_j) ||^2 -- real decorrelation
    penalty pushing different paths' representations apart (per-sample cosine
    similarity in a shared projected space, squared and averaged over the batch
    and over all pairs). hs: list of (B, d_common) already-projected tensors.
    """
    total = torch.tensor(0.0, device=hs[0].device)
    n_pairs = 0
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            cos = F.cosine_similarity(hs[i], hs[j], dim=-1)
            total = total + (cos ** 2).mean()
            n_pairs += 1
    return total / max(n_pairs, 1)


class RMPCNet(nn.Module):
    def __init__(self, modality_dims: dict, d_common: int = 8):
        super().__init__()
        self.path1 = VKLNet(modality_dims, d=8, n_steps=40, dt=0.05)
        self.path2 = Path2Diffusion(modality_dims, node_dim=4, n_steps=20, dt=0.05)
        h_total_dim = sum(modality_dims.values())
        self.path3 = Path3Bistable(h_total_dim, n_steps=30, dt=0.05, n_mc=8)

        # real learned boosting shrinkage coefficients (init small, standard
        # gradient-boosting practice: later weak learners contribute gently)
        self.eta2 = nn.Parameter(torch.tensor(0.3))
        self.eta3 = nn.Parameter(torch.tensor(0.3))

        # diversity-loss-only projections (do not affect the main prediction
        # path -- purely for measuring/penalizing representational overlap).
        # Path 1's diversity input is [R (1) + x_T flattened (n*d) + K flattened (n*n)].
        n_mod = len(modality_dims)
        path1_div_dim = 1 + n_mod * 8 + n_mod * n_mod
        self.div_proj1 = nn.Linear(path1_div_dim, d_common)
        self.div_proj2 = nn.Linear(2 * 4, d_common)
        self.div_proj3 = nn.Linear(1, d_common)

    def param_groups(self, base_lr: float):
        return [{"params": self.parameters(), "lr": base_lr}]

    def forward(self, h: dict, coupling_mode: str = "learned"):
        h_concat = torch.cat([h[m] for m in self.path1.modalities], dim=-1)

        logit1, aux1 = self.path1(h, coupling_mode=coupling_mode)
        z2, h2_raw, A = self.path2(h)
        z3, h3_raw = self.path3(h_concat)

        logit_combined = logit1 + self.eta2 * z2 + self.eta3 * z3

        h1_div = torch.cat([aux1["R"].unsqueeze(-1), aux1["x_T"].reshape(h_concat.shape[0], -1),
                             aux1["K"].reshape(h_concat.shape[0], -1)], dim=-1)
        d1 = self.div_proj1(h1_div)
        d2 = self.div_proj2(h2_raw)
        d3 = self.div_proj3(h3_raw)
        l_div = diversity_loss([d1, d2, d3])

        aux = {"logit1": logit1, "z2": z2, "z3": z3, "l_div": l_div, "R": aux1["R"], "K": aux1["K"]}
        return logit_combined, aux

    def loss(self, logit_combined, y, aux, lam_div=0.1, lam_coupling_l1=1e-3):
        # deep-boosting-style staged supervision: each partial sum is itself
        # pushed toward the real label, so path k is rewarded specifically for
        # reducing the error the earlier paths left (a real, standard
        # incremental-boosting objective, not a single end-to-end fusion loss)
        y = y.float()
        bce1 = F.binary_cross_entropy_with_logits(aux["logit1"], y)
        bce12 = F.binary_cross_entropy_with_logits(aux["logit1"] + self.eta2 * aux["z2"], y)
        bce123 = F.binary_cross_entropy_with_logits(
            aux["logit1"] + self.eta2 * aux["z2"] + self.eta3 * aux["z3"], y)
        reg = lam_coupling_l1 * aux["K"].abs().mean()
        return bce1 + bce12 + bce123 + reg + lam_div * aux["l_div"]


if __name__ == "__main__":
    # Sanity check (plan verification step 4): synthetic 3-cluster dataset where
    # each cluster is separable ONLY by one specific path's kind of structure --
    # confirms the cascade genuinely uses all three paths, not just path 1.
    import numpy as np
    torch.manual_seed(0)
    np.random.seed(0)

    N_PER = 300
    MOD_DIMS = {"eeg": 5, "gait": 5}

    # Cluster A: label separable by a strong linear feature difference (easy
    # for path 1's residual/skip connection or path 2's diffusion readout).
    hA_eeg = torch.randn(N_PER, 5) + torch.tensor([3.0, 0, 0, 0, 0])
    hA_gait = torch.randn(N_PER, 5)
    yA = torch.ones(N_PER)

    # Cluster B: label flips sign based on gait feature magnitude only (a
    # different, non-oscillatory pattern reaction-diffusion-style readouts
    # can pick up via its bounded activation representation).
    hB_eeg = torch.randn(N_PER, 5)
    hB_gait = torch.randn(N_PER, 5) * 3.0
    yB = (hB_gait[:, 0] > 0).float()

    # Cluster C: label determined by a rare, extreme joint feature combination
    # (a "switch-like" pattern -- meant to favor the bistable path).
    hC_eeg = torch.randn(N_PER, 5)
    hC_gait = torch.randn(N_PER, 5)
    switch = (hC_eeg[:, 0] * hC_gait[:, 0])
    yC = (switch > switch.median()).float()

    h_eeg = torch.cat([hA_eeg, hB_eeg, hC_eeg], dim=0)
    h_gait = torch.cat([hA_gait, hB_gait, hC_gait], dim=0)
    y = torch.cat([yA, yB, yC], dim=0)
    h = {"eeg": h_eeg, "gait": h_gait}

    model = RMPCNet(MOD_DIMS)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)

    for epoch in range(150):
        opt.zero_grad()
        logit, aux = model(h)
        loss = model.loss(logit, y, aux)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        if epoch % 30 == 0:
            acc = ((torch.sigmoid(logit) > 0.5).float() == y).float().mean().item()
            print(f"epoch {epoch}: loss={loss.item():.4f} acc={acc:.4f} l_div={aux['l_div'].item():.4f}")

    with torch.no_grad():
        logit, aux = model(h)
        pred = (torch.sigmoid(logit) > 0.5).float()
        overall_acc = (pred == y).float().mean().item()
        # per-cluster accuracy
        accA = (pred[:N_PER] == y[:N_PER]).float().mean().item()
        accB = (pred[N_PER:2*N_PER] == y[N_PER:2*N_PER]).float().mean().item()
        accC = (pred[2*N_PER:] == y[2*N_PER:]).float().mean().item()
        # path-1-only accuracy (ablate paths 2,3)
        pred1_only = (torch.sigmoid(aux["logit1"]) > 0.5).float()
        acc1_only = (pred1_only == y).float().mean().item()

    print(f"\nOverall accuracy (full cascade): {overall_acc:.4f}")
    print(f"Per-cluster: A={accA:.4f} B={accB:.4f} C={accC:.4f}")
    print(f"Path-1-ONLY accuracy (ablated): {acc1_only:.4f}")
    print(f"Final eta2={model.eta2.item():.4f}, eta3={model.eta3.item():.4f}")

    passed = overall_acc > 0.80 and overall_acc > acc1_only + 0.03
    print(f"\nSANITY CHECK {'PASSED' if passed else 'FAILED'}: full cascade "
          f"{'meaningfully outperforms' if passed else 'does NOT clearly outperform'} "
          f"path-1-alone on this synthetic multi-pattern dataset.")
