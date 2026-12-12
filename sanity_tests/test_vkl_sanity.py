"""
Sanity check for VKL-Net (Round 3) before touching real data, per the
novel-ml-architecture-design skill's step 4: (a) confirm the Lohe ODE
preserves the unit-norm manifold constraint throughout integration (a real,
required mathematical property -- if this fails, the "vector Kuramoto" claim
is not actually implemented correctly), and (b) confirm the vector coupling
head still recovers opposite-signed per-cluster coupling (the same real
capability validated for the scalar CouplingHead in Round 2,
test_coupling_head_sanity.py) now that state is d-dimensional instead of a
scalar angle.
"""
import numpy as np
import torch
import torch.nn.functional as F

from vector_kuramoto import VectorStateEmbedding, SkewGenerator, VectorCouplingHead, LoheODELayer, vector_order_parameter

torch.manual_seed(0)
np.random.seed(0)

N, D_MOD, D = 200, 6, 8

# ---- Check (a): manifold preservation ----
embed_a = VectorStateEmbedding(D_MOD, D)
embed_b = VectorStateEmbedding(D_MOD, D)
gen_a = SkewGenerator(D_MOD, D)
gen_b = SkewGenerator(D_MOD, D)
h_a = torch.randn(N, D_MOD)
h_b = torch.randn(N, D_MOD)
x0 = torch.stack([embed_a(h_a), embed_b(h_b)], dim=1)          # (N, 2, D)
Omega = torch.stack([gen_a(h_a), gen_b(h_b)], dim=1)            # (N, 2, D, D)
K = torch.zeros(N, 2, 2)
K[:, 0, 1] = 1.5
K[:, 1, 0] = -1.5

print(f"Initial state norms (should be ~1.0): {x0.norm(dim=-1).mean().item():.6f} +/- {x0.norm(dim=-1).std().item():.6f}")

ode = LoheODELayer(2, D, n_steps=40, dt=0.05)
x_T = ode(x0, Omega, K)
final_norms = x_T.norm(dim=-1)
print(f"Final state norms after 40 RK4 steps (should still be ~1.0): "
      f"{final_norms.mean().item():.6f} +/- {final_norms.std().item():.6f}")
manifold_ok = abs(final_norms.mean().item() - 1.0) < 1e-3
print(f"Manifold-preservation check: {'PASSED' if manifold_ok else 'FAILED'}")

R = vector_order_parameter(x_T)
print(f"Vector order parameter R range: [{R.min().item():.4f}, {R.max().item():.4f}] (should be in [0,1])")
r_range_ok = (R.min().item() >= 0) and (R.max().item() <= 1.0001)
print(f"Order-parameter range check: {'PASSED' if r_range_ok else 'FAILED'}")

# ---- Check (b): opposite-signed per-sample coupling recovery (vector case) ----
N_PER = 250
feat_A = np.random.randn(N_PER, 3) + np.array([2.0, 0, 0])
feat_B = np.random.randn(N_PER, 3) + np.array([-2.0, 0, 0])
feats = np.concatenate([feat_A, feat_B], axis=0)
true_K01 = np.concatenate([np.full(N_PER, 2.5), np.full(N_PER, -2.5)])
dummy = np.random.randn(2 * N_PER, 3)
h_concat = torch.tensor(np.concatenate([feats, dummy], axis=1), dtype=torch.float32)

h_mod_a = torch.tensor(feats, dtype=torch.float32)
h_mod_b = torch.tensor(dummy, dtype=torch.float32)
embed1 = VectorStateEmbedding(3, D)
embed2 = VectorStateEmbedding(3, D)
gen1 = SkewGenerator(3, D)
gen2 = SkewGenerator(3, D)
with torch.no_grad():
    x0_real = torch.stack([embed1(h_mod_a), embed2(h_mod_b)], dim=1)
    Omega_real = torch.stack([gen1(h_mod_a), gen2(h_mod_b)], dim=1)

true_K_full = torch.zeros(2 * N_PER, 2, 2)
true_K_full[:, 1, 0] = torch.tensor(true_K01, dtype=torch.float32)
ode_true = LoheODELayer(2, D, n_steps=30, dt=0.05)
with torch.no_grad():
    x_target = ode_true(x0_real, Omega_real, true_K_full).detach()

head = VectorCouplingHead({"a": 3, "b": 3}, hidden=16, max_coupling=3.0)
ode_learn = LoheODELayer(2, D, n_steps=30, dt=0.05)
opt = torch.optim.Adam(head.parameters(), lr=0.02)

for epoch in range(400):
    opt.zero_grad()
    K_pred = head(h_concat)
    pred = ode_learn(x0_real, Omega_real, K_pred)
    loss = (1 - (pred * x_target).sum(dim=-1)).mean()  # 1 - cosine similarity per oscillator
    loss.backward()
    opt.step()

with torch.no_grad():
    K_final = head(h_concat)
learned_A = K_final[:N_PER, 1, 0].mean().item()
learned_B = K_final[N_PER:, 1, 0].mean().item()
print(f"\nFinal training loss: {loss.item():.6f}")
print(f"True K[1,0] cluster A: +2.5 | learned mean: {learned_A:.4f}")
print(f"True K[1,0] cluster B: -2.5 | learned mean: {learned_B:.4f}")
sign_ok = (learned_A > 1.0) and (learned_B < -1.0)
print(f"Vector coupling sign-recovery check: {'PASSED' if sign_ok else 'FAILED'}")

overall = manifold_ok and r_range_ok and sign_ok
print(f"\n{'='*60}\nOVERALL VKL-Net SANITY CHECK: {'PASSED' if overall else 'FAILED'}\n{'='*60}")
