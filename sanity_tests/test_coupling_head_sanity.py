"""
Round 2 sanity check (plan verification step 1): prove the new per-sample
CouplingHead actually solves the diagnosed root cause -- a single global K
cannot represent per-subject-heterogeneous coupling direction (real evidence:
the FOG PLV pilot found EEG-gait coupling increases with FOG for some real
subjects and decreases for others). Build a synthetic two-cluster dataset
where cluster A has TRUE coupling +2.5 and cluster B has TRUE coupling -2.5
(opposite signs, exactly the scenario a single global K cannot represent),
and confirm CouplingHead + KuramotoODELayer together learn to output the
correct, opposite-signed K for each cluster. Synthetic-physics unit test,
no PD data or claims involved.
"""
import numpy as np
import torch

from kuramoto_fusion import CouplingHead, KuramotoODELayer

torch.manual_seed(0)
np.random.seed(0)

N_MOD = 2
N_PER_CLUSTER = 300
FEAT_DIM = 3

# Cluster A: true coupling +2.5 (modality 1 pulled toward modality 0)
# Cluster B: true coupling -2.5 (modality 1 pushed AWAY from modality 0)
# The cluster identity is encoded in the real feature vector itself (as it
# would be for real subject features), NOT passed in directly -- the
# CouplingHead must learn to read cluster identity from features, exactly
# as it must learn to read real per-subject signal characteristics.
feat_A = np.random.randn(N_PER_CLUSTER, FEAT_DIM) + np.array([2.0, 0, 0])
feat_B = np.random.randn(N_PER_CLUSTER, FEAT_DIM) + np.array([-2.0, 0, 0])
feats = np.concatenate([feat_A, feat_B], axis=0)
true_K01 = np.concatenate([np.full(N_PER_CLUSTER, 2.5), np.full(N_PER_CLUSTER, -2.5)])

# CouplingHead expects >=2 modalities (n*(n-1) off-diagonal entries); use a
# second, uninformative feature block so n=2 matches real KuraNetPD usage
# (eeg, gait) while the real cluster signal lives only in the first block.
dummy_feats = np.random.randn(2 * N_PER_CLUSTER, FEAT_DIM)
h_concat = torch.tensor(np.concatenate([feats, dummy_feats], axis=1), dtype=torch.float32)
true_K01_t = torch.tensor(true_K01, dtype=torch.float32)

theta0 = torch.rand(2 * N_PER_CLUSTER, N_MOD) * 2 * np.pi
omega = torch.randn(2 * N_PER_CLUSTER, N_MOD) * 0.3

# Ground-truth ODE rollout using the TRUE per-sample coupling
true_K_full = torch.zeros(2 * N_PER_CLUSTER, N_MOD, N_MOD)
true_K_full[:, 1, 0] = true_K01_t
ode_true = KuramotoODELayer(N_MOD, n_steps=30, dt=0.05)
with torch.no_grad():
    theta_target = ode_true(theta0, omega, true_K_full).detach()

# Train CouplingHead + a fresh ODE layer to predict theta_target from
# (theta0, omega, h_concat) purely by learning K = f(h_concat).
head = CouplingHead({"eeg": FEAT_DIM, "gait": FEAT_DIM}, hidden=16, max_coupling=3.0)
ode_learn = KuramotoODELayer(N_MOD, n_steps=30, dt=0.05)
opt = torch.optim.Adam(head.parameters(), lr=0.02)

for epoch in range(400):
    opt.zero_grad()
    K_pred = head(h_concat)
    pred = ode_learn(theta0, omega, K_pred)
    loss = (1 - torch.cos(pred - theta_target)).mean()
    loss.backward()
    opt.step()

with torch.no_grad():
    K_final = head(h_concat)
learned_K01_A = K_final[:N_PER_CLUSTER, 1, 0].mean().item()
learned_K01_B = K_final[N_PER_CLUSTER:, 1, 0].mean().item()

print(f"Final training loss: {loss.item():.6f}")
print(f"\nTrue K[1,0]  cluster A: +2.5   | learned mean: {learned_K01_A:.4f}")
print(f"True K[1,0]  cluster B: -2.5   | learned mean: {learned_K01_B:.4f}")

sign_correct = (learned_K01_A > 1.0) and (learned_K01_B < -1.0)
magnitude_ok = abs(learned_K01_A - 2.5) < 1.0 and abs(learned_K01_B - (-2.5)) < 1.0

print(f"\nSANITY CHECK {'PASSED' if sign_correct and magnitude_ok else 'FAILED'}: "
      f"per-sample CouplingHead {'correctly recovers OPPOSITE-signed' if sign_correct else 'FAILS to recover opposite-signed'} "
      f"coupling for the two clusters -- this is exactly the capability a single "
      f"global K parameter structurally cannot have, and exactly what the real "
      f"FOG-dataset heterogeneity (some subjects: FOG->lower coupling; one "
      f"subject: FOG->higher coupling) requires.")
