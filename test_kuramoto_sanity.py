"""
Sanity check for KuramotoODELayer (plan verification step 1): generate synthetic
data with a KNOWN ground-truth coupling structure (modality 0 strongly drives
modality 1, modalities 2/3 uncoupled from everything), fit KuraNet-PD's
coupling-learning machinery on it, and confirm the learned K matrix recovers
that known structure (strong K[1,0], near-zero elsewhere) before trusting the
same mechanism on real PD data. This is a synthetic-physics unit test, not a
PD result -- no PD data or claims involved.
"""
import numpy as np
import torch
import torch.nn as nn

from kuramoto_fusion import KuramotoODELayer, order_parameter

torch.manual_seed(0)
np.random.seed(0)

N_MOD = 4
N_SAMPLES = 400
TRUE_K = torch.zeros(N_MOD, N_MOD)
TRUE_K[1, 0] = 2.5   # modality 1 is strongly pulled toward modality 0
TRUE_K[0, 1] = 0.0   # one-directional: 0 does not respond to 1
# modalities 2, 3 stay uncoupled from everything (including each other)

theta0 = torch.rand(N_SAMPLES, N_MOD) * 2 * np.pi
omega_true = torch.randn(N_SAMPLES, N_MOD) * 0.3

true_layer = KuramotoODELayer(N_MOD, n_steps=30, dt=0.05)
with torch.no_grad():
    true_layer.K_raw.copy_(TRUE_K)
    mask_all = torch.ones(N_SAMPLES, N_MOD)
    theta_target = true_layer(theta0, omega_true, mask_all).detach()

# Train a FRESH layer (random K init) to predict theta_target from (theta0, omega)
# purely by learning K -- this is exactly the mechanism KuraNet-PD relies on to
# learn real cross-modal coupling from data.
learn_layer = KuramotoODELayer(N_MOD, n_steps=30, dt=0.05)
opt = torch.optim.Adam(learn_layer.parameters(), lr=0.05)

for epoch in range(300):
    opt.zero_grad()
    pred = learn_layer(theta0, omega_true, mask_all)
    # circular loss (phases wrap at 2pi)
    loss = (1 - torch.cos(pred - theta_target)).mean()
    loss.backward()
    opt.step()

learned_K = learn_layer.coupling_matrix().detach()
print("Final training loss:", loss.item())
print("\nTrue K:\n", TRUE_K.numpy().round(3))
print("\nLearned K:\n", learned_K.numpy().round(3))

target_signal = learned_K[1, 0].item()
off_target = learned_K.clone()
off_target[1, 0] = 0.0
off_target_mean_abs = off_target.abs().mean().item()

print(f"\nLearned K[1,0] (should be large & positive): {target_signal:.4f}")
print(f"Mean |K| everywhere else (should be small): {off_target_mean_abs:.4f}")

passed = (target_signal > 1.0) and (target_signal > 5 * off_target_mean_abs)
print(f"\nSANITY CHECK {'PASSED' if passed else 'FAILED'}: "
      f"learned coupling {'correctly concentrates' if passed else 'does NOT clearly concentrate'} "
      f"on the true driving pair (1,0) vs. the rest of the matrix.")

# also sanity-check order_parameter() on a trivial fully-synchronized case
theta_sync = torch.zeros(3, N_MOD)
r, psi = order_parameter(theta_sync)
print(f"\norder_parameter on fully in-phase oscillators: r={r.tolist()} (expect ~1.0 each)")

theta_antisync = torch.tensor([[0.0, np.pi, 0.0, np.pi]])
r2, _ = order_parameter(theta_antisync)
print(f"order_parameter on 2-vs-2 anti-phase oscillators: r={r2.item():.4f} (expect ~0.0)")
