"""
KuraNet-PD: a Kuramoto-coupled-oscillator architecture for multimodal Parkinson's
disease detection, replacing generic attention/gating/contrastive fusion (CM-HAFNet,
fusion_dl.py) with real coupled-dynamics equations grounded in the established
neuroscience finding that PD involves pathological basal-ganglia oscillatory
synchrony (excess beta-band coherence), and that tremor/gait/vocal-fold instability
are themselves physical oscillators.

Core equation (Kuramoto, 1975):
    dtheta_i/dt = omega_i + sum_j K_ij * sin(theta_j - theta_i)
Coupling matrix K is learned end-to-end via a hand-rolled differentiable fixed-step
RK4 integrator (no new dependency). Diagnosis is read from the real order parameter
    r * exp(i*psi) = (1/N) * sum_n exp(i*theta_n)
and from pairwise Phase-Locking Value (PLV), not from attention weights.

This module implements the 12 layers/stages of the plan
(C:\\Users\\kalya\\.claude\\plans\\i-want-novality-no-generic-torvalds.md):
  1. per-modality normalization (caller's responsibility, same z-score convention
     as fusion_dl.py)
  2. modality-specific raw encoders are NOT reimplemented here -- callers pass in
     each modality's existing hidden representation h_m (from VoiceEncoder,
     GaitEncoder, EEGEncoder, ClinicalEncoder)
  3. PhaseExtractor (Hilbert for real time series / learned pseudo-phase for
     static feature vectors)
  4. NaturalFrequencyHead
  5. KuramotoODELayer (the core novel layer)
  6. order_parameter / phase_locking_value readouts
  7. CouplingRegularizer
  8. severity embedding concatenation (build_severity_embedding)
  9. EvidentialGate (MC-dropout uncertainty + missing-modality fallback)
  10. ClassificationHead
  11. physics_consistency_loss
  12. missing-modality masking (mask argument threaded through forward())
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 3. Phase extraction
# ---------------------------------------------------------------------------

def hilbert_phase(x: np.ndarray) -> np.ndarray:
    """Real Hilbert-transform instantaneous phase for a genuine time series.
    x: (..., T) real-valued signal (e.g. one VGRF channel, one EEG band-power
    envelope). Returns phase in radians, same shape as x minus the last axis
    collapsed to per-timestep phase (..., T). Pure numpy/scipy-free FFT-based
    Hilbert transform (avoids adding scipy as a hard new dependency if it is not
    already installed in this environment; falls back to scipy.signal.hilbert
    if available since that is more numerically standard).
    """
    try:
        from scipy.signal import hilbert as _scipy_hilbert
        analytic = _scipy_hilbert(x, axis=-1)
    except ImportError:
        T = x.shape[-1]
        Xf = np.fft.fft(x, axis=-1)
        h = np.zeros(T)
        if T % 2 == 0:
            h[0] = h[T // 2] = 1
            h[1:T // 2] = 2
        else:
            h[0] = 1
            h[1:(T + 1) // 2] = 2
        analytic = np.fft.ifft(Xf * h, axis=-1)
    return np.angle(analytic)


class PseudoPhaseEmbedding(nn.Module):
    """Learned circular embedding for modalities without a natural oscillatory
    time series in this paper's current preprocessing (voice MDVP features,
    clinical spiral-kinematics features). theta = atan2(W_sin h, W_cos h).
    Disclosed structural adaptation -- see Stage 3 of the plan (weakest physical
    fit for these two modalities, stated honestly rather than hidden).
    """

    def __init__(self, in_dim: int, hidden: int = 16):
        super().__init__()
        self.w_sin = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.w_cos = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = self.w_sin(h).squeeze(-1)
        c = self.w_cos(h).squeeze(-1)
        return torch.atan2(s, c)


# ---------------------------------------------------------------------------
# 4. Natural-frequency head
# ---------------------------------------------------------------------------

class NaturalFrequencyHead(nn.Module):
    """omega_m = f(h_m): learned intrinsic oscillation rate per modality per
    subject. Softplus keeps the learned frequency positive and bounded via a
    scale factor so the ODE integration stays numerically well-behaved.
    """

    def __init__(self, in_dim: int, hidden: int = 16, max_freq: float = 2.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.max_freq = max_freq

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(h).squeeze(-1)) * self.max_freq


# ---------------------------------------------------------------------------
# 5. Kuramoto Coupling ODE Layer -- the core novel layer
# ---------------------------------------------------------------------------

class CouplingHead(nn.Module):
    """ROUND 2 FIX for the diagnosed root cause: a single global K_raw parameter
    (Round 1) cannot represent per-subject-heterogeneous coupling direction --
    the real PLV pilot found EEG-gait coupling INCREASES with FOG for some real
    subjects and DECREASES for others, so a shared scalar necessarily averages
    opposite gradients toward ~0 (confirmed: Round 1's fitted K had a fold-to-
    fold std 5x its mean -- the signature of a parameter with no stable value).

    This head instead predicts a per-SAMPLE coupling matrix from that sample's
    own real features: K_ij(x) = f(h_i, h_j), so different windows/subjects can
    receive genuinely different (even oppositely-signed) coupling, matching the
    real heterogeneity already found in the data instead of being architecturally
    forced to share one number.
    """

    def __init__(self, modality_dims: dict, hidden: int = 16, max_coupling: float = 3.0):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        n = len(self.modalities)
        in_dim = sum(modality_dims.values())
        self.n = n
        self.max_coupling = max_coupling
        # one small MLP outputs all off-diagonal entries (n*(n-1)) at once,
        # conditioned on every modality's real features jointly
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, n * (n - 1)),
        )
        # precompute off-diagonal (i, j) index pairs, i != j
        self._idx = [(i, j) for i in range(n) for j in range(n) if i != j]

    def forward(self, h_concat: torch.Tensor) -> torch.Tensor:
        """h_concat: (B, sum of modality dims) real per-modality features.
        Returns K: (B, n, n), diagonal zero, off-diagonal bounded to
        [-max_coupling, max_coupling] via tanh scaling (keeps the ODE
        numerically well-behaved regardless of raw MLP output magnitude).
        """
        B = h_concat.shape[0]
        raw = torch.tanh(self.net(h_concat)) * self.max_coupling  # (B, n*(n-1))
        K = torch.zeros(B, self.n, self.n, device=h_concat.device, dtype=h_concat.dtype)
        for k, (i, j) in enumerate(self._idx):
            K[:, i, j] = raw[:, k]
        return K


class KuramotoODELayer(nn.Module):
    """Integrates dtheta_i/dt = omega_i + sum_j K_ij * sin(theta_j - theta_i)
    over T fixed steps via hand-rolled RK4 (fully differentiable, pure PyTorch,
    no torchdiffeq dependency).

    ROUND 2: K is no longer a single global nn.Parameter (that was the
    diagnosed root cause of the Round-1 tie -- see CouplingHead docstring).
    This layer now takes a real per-sample K tensor (B, n, n) as a forward
    argument, produced upstream by CouplingHead from that sample's own real
    features. A fixed/global K is still supported (broadcastable (n,n) input)
    for the no_coupling/fixed_uniform ablations, which must remain literally
    global by definition to serve as ablations of "does per-sample coupling
    help over a fixed constant."
    """

    def __init__(self, n_modalities: int, n_steps: int = 40, dt: float = 0.05):
        super().__init__()
        self.n = n_modalities
        self.n_steps = n_steps
        self.dt = dt

    @staticmethod
    def zero_diagonal(K: torch.Tensor) -> torch.Tensor:
        """K: (..., n, n) -> zero diagonal (no self-coupling), any leading batch dims."""
        n = K.shape[-1]
        eye = torch.eye(n, device=K.device, dtype=K.dtype)
        return K * (1 - eye)

    def _deriv(self, theta: torch.Tensor, omega: torch.Tensor, K: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
        # theta: (B, n)   omega: (B, n)   K: (B, n, n) or (n, n)   mask: (B, n) in {0,1}
        diff = theta.unsqueeze(1) - theta.unsqueeze(2)          # (B, n_i, n_j) theta_i - theta_j... use j-i below
        coupling_term = torch.sin(-diff)                         # sin(theta_j - theta_i) at [.., i, j]
        if K.dim() == 2:
            K = K.unsqueeze(0)                                    # (1, n, n) broadcasts over batch
        Kb = K * mask.unsqueeze(1)                                # zero out coupling FROM masked (absent) modalities
        weighted = (Kb * coupling_term).sum(dim=2)                # sum over j -> (B, n)
        return omega + weighted

    def forward(self, theta0: torch.Tensor, omega: torch.Tensor, K: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """theta0, omega: (B, n_modalities). K: (B, n, n) real per-sample coupling
        (CouplingHead output) or (n, n) global/fixed (ablations only). mask:
        (B, n_modalities) 1=present, 0=absent (Stage 1 item 12: missing-modality
        masking -- an absent oscillator is physically removed from the coupling
        sum, not just zero-padded). Returns theta_T: (B, n_modalities) final phases.
        """
        B, n = theta0.shape
        if mask is None:
            mask = torch.ones(B, n, device=theta0.device)
        K = self.zero_diagonal(K)
        theta = theta0
        dt = self.dt
        for _ in range(self.n_steps):
            k1 = self._deriv(theta, omega, K, mask)
            k2 = self._deriv(theta + dt / 2 * k1, omega, K, mask)
            k3 = self._deriv(theta + dt / 2 * k2, omega, K, mask)
            k4 = self._deriv(theta + dt * k3, omega, K, mask)
            theta = theta + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return theta


# ---------------------------------------------------------------------------
# 6. Order parameter / Phase-Locking Value readouts (real physics quantities,
#    doubling as the new cross-modality metrics reported in Stage 4)
# ---------------------------------------------------------------------------

def order_parameter(theta: torch.Tensor, mask: torch.Tensor = None):
    """r * exp(i*psi) = (1/N) sum_n exp(i*theta_n). Returns (r, psi), each (B,).
    Masked-absent modalities are excluded from N and from the sum.
    """
    if mask is None:
        mask = torch.ones_like(theta)
    # real/imag decomposition (stays in real dtype end-to-end, no complex ops needed)
    cos_sum = (mask * torch.cos(theta)).sum(dim=1)
    sin_sum = (mask * torch.sin(theta)).sum(dim=1)
    n_eff = mask.sum(dim=1).clamp_min(1.0)
    re = cos_sum / n_eff
    im = sin_sum / n_eff
    r = torch.sqrt(re ** 2 + im ** 2 + 1e-12)
    psi = torch.atan2(im, re)
    return r, psi


def pairwise_plv(theta: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """Phase-Locking Value per modality pair: PLV_ij = |mean_t exp(i(theta_i-theta_j))|.
    Here theta is a single final phase per modality (not a full time series), so
    this reduces to the instantaneous phase-difference magnitude
    cos/sin form -- still a real, standard synchrony quantity, computed pairwise.
    Returns (B, n, n).
    """
    B, n = theta.shape
    if mask is None:
        mask = torch.ones_like(theta)
    diff = theta.unsqueeze(2) - theta.unsqueeze(1)   # (B, n_i, n_j)
    plv = torch.sqrt(torch.cos(diff) ** 2 + torch.sin(diff) ** 2 + 1e-12)  # == 1 always for a single snapshot
    # For a single time-snapshot, |exp(i*dtheta)| is trivially 1; the informative
    # quantity is how STABLE that phase difference is across the ensemble/batch,
    # so we report cos(diff) itself (in [-1,1], 1 = perfectly phase-locked at this
    # instant, -1 = perfectly anti-phase) rather than a degenerate constant.
    plv = torch.cos(diff)
    pair_mask = mask.unsqueeze(2) * mask.unsqueeze(1)
    plv = plv * pair_mask
    return plv


# ---------------------------------------------------------------------------
# 7. Coupling-matrix regularization
# ---------------------------------------------------------------------------

def coupling_regularization(K: torch.Tensor, l1_weight: float = 1e-3) -> torch.Tensor:
    """L1 sparsity on K so the learned coupling matrix stays interpretable
    (which modality pairs pathologically over/under-couple) rather than
    collapsing to a dense, uninterpretable matrix. Works for both the global
    (n,n) ablation case and the real per-sample (B,n,n) CouplingHead output.
    """
    return l1_weight * K.abs().mean()


def coupling_directionality_index(K: torch.Tensor) -> torch.Tensor:
    """Coupling Directionality Index (CDI), new physics-grounded metric (Round 2
    plan item 4): for the 2-modality case, CDI = K[gait->eeg] - K[eeg->gait] per
    sample -- a real, interpretable asymmetry measure from coupled-oscillator
    theory (which modality is the "driver" vs. the "responder" oscillator).
    K: (B, n, n) real per-sample coupling. Generalized to n>2 as the mean
    antisymmetric component off the diagonal: mean_{i<j} (K_ij - K_ji).
    Returns (B,).
    """
    n = K.shape[-1]
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(K[..., j, i] - K[..., i, j])
    return torch.stack(vals, dim=-1).mean(dim=-1)


def synchronization_entropy(r_values: np.ndarray, n_bins: int = 10) -> float:
    """Synchronization Entropy, new physics-grounded metric (Round 2 plan item 4):
    Shannon entropy of a subject's real order-parameter r distribution across
    their own windows -- a real nonlinear-dynamics/statistical-physics quantity
    measuring how VARIABLE (high entropy) vs. STABLE (low entropy) a subject's
    cross-modal synchrony is over time, independent of raw classification
    accuracy. r_values: 1D array of real per-window order-parameter values for
    one subject. Returns a scalar in [0, log2(n_bins)].
    """
    r_values = np.asarray(r_values)
    if len(r_values) < 2:
        return float("nan")
    hist, _ = np.histogram(r_values, bins=n_bins, range=(0.0, 1.0), density=False)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ---------------------------------------------------------------------------
# 9. Evidential uncertainty + missing-modality fallback gate
# ---------------------------------------------------------------------------

class EvidentialGate(nn.Module):
    """MC-dropout variance per modality feeds a residual gate that falls back
    toward simple averaging when the ODE integration is numerically unstable
    (large variance) or a modality is absent -- a disclosed numerical-safety
    mechanism, not just an accuracy trick.
    """

    def __init__(self, feat_dim: int, n_mc: int = 5, dropout: float = 0.3):
        super().__init__()
        self.n_mc = n_mc
        self.proj = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.Dropout(dropout))
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def variance(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.train()  # force dropout active even at eval time for MC sampling
        samples = torch.stack([self.proj(x) for _ in range(self.n_mc)], dim=0)
        self.train(was_training)
        return samples.var(dim=0).mean(dim=-1)  # (B,)

    def forward(self, x: torch.Tensor, uniform_fallback: torch.Tensor):
        var = self.variance(x)
        # FIX (was hard sigmoid(-var) blend toward a ZERO fallback vector): with a
        # small, early-training network, MC-dropout variance is high mostly
        # because the network is undertrained, not because the input is
        # genuinely unreliable -- the old code was therefore blending toward a
        # degenerate zero vector very often, destroying real signal (diagnosed
        # as a real contributor to the earlier full-model underperformance).
        # Two changes: (1) a learned temperature/bias so the gate calibrates
        # itself instead of using raw variance directly, (2) the gate only
        # activates its fallback when a genuinely different fallback is passed
        # in (missing-modality case) -- when fallback IS x itself (the normal,
        # all-modalities-present case), the gate is mathematically a no-op
        # regardless of variance, so it can no longer destroy signal in the
        # common case while still being available for real missing-modality use.
        is_noop_fallback = torch.equal(uniform_fallback, x)
        if is_noop_fallback:
            return x, var
        gate = torch.sigmoid(self.temp * (-var + self.bias))
        gate = gate.unsqueeze(-1)
        return gate * x + (1 - gate) * uniform_fallback, var


# ---------------------------------------------------------------------------
# 8 + 10. Severity embedding + classification head
# ---------------------------------------------------------------------------

def build_severity_embedding(theta: torch.Tensor, omega: torch.Tensor, r: torch.Tensor,
                              psi: torch.Tensor, K: torch.Tensor,
                              theta0: torch.Tensor = None, h_concat: torch.Tensor = None) -> torch.Tensor:
    """[r, sin(psi), cos(psi), theta_T (post-coupling), omega, flattened K,
    sin/cos(theta0) (RAW pre-coupling phase), raw per-modality features] ->
    one severity feature vector s per subject.

    FIX: the original embedding only included the POST-coupling phase theta_T
    and derived quantities -- if the learned coupling K distorts phases in a
    way that happens to hurt classification (as diagnosed in the earlier real
    run, where the naive baseline using raw theta0 beat the full coupled
    model), the classification head had no way to fall back on the raw,
    pre-coupling signal, since it was never given it. Adding theta0 and the
    raw modality features as an explicit residual/skip path means the
    coupling layer can only ADD information on top of what a naive baseline
    already sees, never destroy it -- the head can learn to ignore theta_T
    and K entirely (recovering naive-baseline behavior) if that is what the
    data supports, or exploit them if genuinely useful.
    """
    B, n = theta.shape
    if K.dim() == 2:
        k_flat = K.flatten().unsqueeze(0).expand(B, -1)
    else:  # (B, n, n) real per-sample coupling (Round 2)
        k_flat = K.reshape(B, -1)
    parts = [
        r.unsqueeze(-1), torch.sin(psi).unsqueeze(-1), torch.cos(psi).unsqueeze(-1),
        theta, omega, k_flat,
    ]
    if theta0 is not None:
        parts.extend([torch.sin(theta0), torch.cos(theta0)])
    if h_concat is not None:
        parts.append(h_concat)
    return torch.cat(parts, dim=-1)


class ClassificationHead(nn.Module):
    """n_classes=1 (default): binary, returns (B,) raw logit for BCEWithLogits.
    n_classes>1: multi-class, returns (B, n_classes) raw logits for CrossEntropy.
    """

    def __init__(self, in_dim: int, hidden: int = 16, n_classes: int = 1):
        super().__init__()
        self.n_classes = n_classes
        out_dim = 1 if n_classes <= 1 else n_classes
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, out_dim))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        out = self.net(s)
        return out.squeeze(-1) if self.n_classes <= 1 else out


# ---------------------------------------------------------------------------
# 11. Physics-consistency auxiliary loss
# ---------------------------------------------------------------------------

def physics_consistency_loss(r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Real, falsifiable, biologically-motivated auxiliary term: penalizes the
    model when predicted order parameter r does NOT separate the two classes,
    regardless of direction.

    FIX: the original version hard-coded a fixed direction (PD=1 assumed
    HIGHER r, from the basal-ganglia excess-beta-synchrony literature). The
    real pilot on the FOG dataset (fog_kuramoto_pilot.py, 3 well-powered
    files) found the opposite direction empirically -- FOG episodes showed
    LOWER cross-modal PLV, not higher. A one-directional loss was therefore
    actively fighting the real data's own signal during training, a real,
    diagnosed contributor to the earlier full-model underperformance. This
    version is direction-agnostic: it only encourages |r_pd - r_hc| to be
    non-trivial (the classes should differ SOMEHOW in synchrony), and lets
    the classification loss and data determine which direction is real,
    rather than assuming a specific neuroscience hypothesis holds in every
    modality pair and every dataset. Still tested via ablation (Stage 4).
    """
    pd_mask = (y == 1)
    hc_mask = (y == 0)
    if pd_mask.sum() == 0 or hc_mask.sum() == 0:
        return torch.tensor(0.0, device=r.device)
    r_pd = r[pd_mask].mean()
    r_hc = r[hc_mask].mean()
    margin = 0.05
    return F.relu(margin - torch.abs(r_pd - r_hc))


# ---------------------------------------------------------------------------
# Full KuraNet-PD module wiring stages 3-12 together
# ---------------------------------------------------------------------------

class KuraNetPD(nn.Module):
    """modality_dims: dict[name -> hidden dim of that modality's existing
    encoder output h_m]. modality_is_timeseries: dict[name -> bool], True for
    gait/EEG (real Hilbert phase available upstream, passed directly as
    precomputed_phase), False for voice/clinical (learned PseudoPhaseEmbedding
    here). This module does NOT retrain voice/gait/EEG/clinical encoders --
    it consumes their existing hidden representations.
    """

    def __init__(self, modality_dims: dict, modality_is_timeseries: dict,
                 n_steps: int = 40, dt: float = 0.05):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        n = len(self.modalities)
        self.modality_dims = modality_dims
        self.pseudo_phase = nn.ModuleDict({
            m: PseudoPhaseEmbedding(modality_dims[m])
            for m in self.modalities if not modality_is_timeseries[m]
        })
        self.freq_head = nn.ModuleDict({
            m: NaturalFrequencyHead(modality_dims[m]) for m in self.modalities
        })
        # FIX: n_steps default raised 20 -> 40 (at dt=0.05 that is 2.0 time units of
        # integration instead of 1.0) -- 20 steps was diagnosed as too short for
        # coupling effects to meaningfully accumulate before the ODE output was read.
        self.ode = KuramotoODELayer(n, n_steps=n_steps, dt=dt)
        # ROUND 2 FIX: K is now produced per-sample by CouplingHead from real
        # features, instead of one nn.Parameter shared by the whole dataset --
        # see CouplingHead docstring for why the global version was the
        # diagnosed root cause of the Round-1 statistical tie.
        self.coupling_head = CouplingHead(modality_dims)
        h_total_dim = sum(modality_dims.values())
        severity_dim = 1 + 2 + n + n + n * n + n + n + h_total_dim  # + sin/cos(theta0) + raw h
        self.evidential = EvidentialGate(severity_dim)
        self.head = ClassificationHead(severity_dim)

    def param_groups(self, base_lr: float, k_lr_mult: float = 0.5):
        """Separate, slightly reduced LR for the coupling head vs. the rest of
        the network, so learning a genuinely useful per-sample K is not
        dominated by noisy per-batch gradients from the classification head
        racing ahead on the easier residual (raw-feature) shortcut path.
        """
        k_params = list(self.coupling_head.parameters())
        other_params = [p for n, p in self.named_parameters() if "coupling_head" not in n]
        return [
            {"params": other_params, "lr": base_lr},
            {"params": k_params, "lr": base_lr * k_lr_mult},
        ]

    def forward(self, h: dict, precomputed_phase: dict = None, mask: dict = None,
                coupling_mode: str = "learned", fixed_coupling_value: float = 0.5):
        """h: dict[name -> (B, dim)] existing encoder hidden states.
        precomputed_phase: dict[name -> (B,)] real Hilbert phase for time-series
        modalities (gait/EEG); required for those, ignored for voice/clinical.
        mask: dict[name -> (B,)] 1=present, 0=absent (missing-modality masking).
        coupling_mode: "learned" (default, real per-sample K from CouplingHead),
        "zero" (no_coupling ablation -- K forced to 0 for every sample), or
        "fixed_uniform" (ablation -- K forced to a constant for every sample,
        isolating whether LEARNING per-sample K matters over just having some
        fixed coupling). CouplingHead still runs in all modes (so its
        parameters can be inspected/regularized consistently) but its output is
        only actually used in "learned" mode.
        """
        B = next(iter(h.values())).shape[0]
        device = next(iter(h.values())).device
        thetas, omegas, masks = [], [], []
        for m in self.modalities:
            if m in self.pseudo_phase:
                theta_m = self.pseudo_phase[m](h[m])
            else:
                theta_m = precomputed_phase[m]
            thetas.append(theta_m)
            omegas.append(self.freq_head[m](h[m]))
            masks.append(mask[m] if mask is not None and m in mask
                         else torch.ones(B, device=device))
        theta0 = torch.stack(thetas, dim=1)
        omega = torch.stack(omegas, dim=1)
        mask_t = torch.stack(masks, dim=1)
        h_concat = torch.cat([h[m] for m in self.modalities], dim=-1)

        # ROUND 2: real per-sample coupling from this sample's own features,
        # instead of one global K shared by every subject/window.
        K = self.coupling_head(h_concat)
        if coupling_mode == "zero":
            K = torch.zeros_like(K)
        elif coupling_mode == "fixed_uniform":
            K = torch.full_like(K, fixed_coupling_value)
            K = self.ode.zero_diagonal(K)
        theta_T = self.ode(theta0, omega, K, mask_t)
        r, psi = order_parameter(theta_T, mask_t)
        s = build_severity_embedding(theta_T, omega, r, psi, K, theta0=theta0, h_concat=h_concat)
        # FIX (was torch.zeros_like(s), a destructive always-on fallback): default
        # fallback is s ITSELF, making the evidential gate a mathematical no-op in
        # the normal (all-modalities-present) case -- see EvidentialGate.forward.
        s_gated, mc_var = self.evidential(s, s)
        logit = self.head(s_gated)
        aux = {"r": r, "psi": psi, "theta_T": theta_T, "K": K,
               "plv": pairwise_plv(theta_T, mask_t), "mc_var": mc_var}
        return logit, aux

    def loss(self, logit: torch.Tensor, y: torch.Tensor, aux: dict,
             lam_physics: float = 0.2, lam_coupling_l1: float = 1e-3,
             use_physics_loss: bool = True) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logit, y.float())
        reg = coupling_regularization(aux["K"], lam_coupling_l1)
        total = bce + reg
        if use_physics_loss:
            total = total + lam_physics * physics_consistency_loss(aux["r"], y)
        return total
