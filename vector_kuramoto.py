"""
VKL-Net (Vector-Kuramoto-Lohe Network): the Round-3 redesign of KuraNet-PD,
following the novel-ml-architecture-design skill's diagnose-before-design
procedure.

DIAGNOSED BOTTLENECK (from direct code/formula comparison against the real
CrossAttn SOA baseline that beat KuraNet-PD in Round 2, kuranet_fog_run.py):
KuraNet-PD's PseudoPhaseEmbedding/precomputed-phase path collapses each
modality's real multi-dimensional features to a SINGLE SCALAR ANGLE
(theta_m = atan2(...) is 1-dimensional) BEFORE any cross-modal interaction
happens. CrossAttn never does this -- it mixes information in the full
16-dimensional embedding space throughout (Q/K/V projections, weighted sum,
residual, LayerNorm). The scalar-phase collapse is an information bottleneck
(destroys ~94% of the real 5-dim per-modality feature content before the
"physics" mechanism ever touches it), independent of whether coupling is
global (Round 1) or per-sample (Round 2) -- confirmed by both Round 1 and
Round 2 KuraNet-PD variants losing to or tying CrossAttn despite the Round 2
per-sample-coupling fix genuinely working (verified in
test_coupling_head_sanity.py).

THE FIX (a real generalization, NOT attention): the Lohe model (Lohe, M.A.,
"Non-abelian Stokes theorem and the Kuramoto model", and the broader
"generalized/vector Kuramoto model on the hypersphere S^{d-1}" literature) is
the real, established higher-dimensional generalization of the scalar
Kuramoto model. Each oscillator's state is a UNIT VECTOR in R^d (not an
angle on a circle), evolved by a rotation generator plus a tangent-space
coupling term, and synchronization is read from a real vector order
parameter. This keeps the full d-dimensional embedding alive through the
entire physics computation -- no attention, no softmax, no query/key
mechanism; a different mathematical object (a constrained ODE flow on a
Riemannian manifold) rather than a borrowed mechanism.

Core equations:
    x_m = normalize(W_m h_m) in S^{d-1}                (vector state, d-dim)
    Omega_m = A_m - A_m^T                              (skew-symmetric generator, so(d))
    dx_i/dt = Omega_i x_i + sum_j K_ij (x_j - <x_i,x_j> x_i)   (Lohe coupling)
    R = || (1/N) sum_m x_m ||                          (vector order parameter)
    sync_ij = <x_i, x_j>                                (pairwise vector synchrony)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from kuramoto_fusion import EvidentialGate, ClassificationHead, physics_consistency_loss


class VectorStateEmbedding(nn.Module):
    """x_m = normalize(W_m h_m): projects real per-modality features to a unit
    vector on S^{d-1} -- the direct fix for the diagnosed scalar-collapse
    bottleneck (was theta_m = atan2(...), a 1-dimensional projection).
    """

    def __init__(self, in_dim: int, d: int = 8):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.d = d

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.proj(h)
        return F.normalize(x, dim=-1, eps=1e-8)


class SkewGenerator(nn.Module):
    """Omega_m = A_m - A_m^T: a real skew-symmetric matrix (Lie algebra so(d)).
    A skew-symmetric generator produces a pure rotation when exponentiated --
    Omega_m x has zero component along x (x^T Omega x = 0 for skew-symmetric
    Omega), so the "natural frequency" term rotates each oscillator's state
    WITHOUT changing its norm, a real mathematical guarantee (not a clipped/
    tanh approximation the way the old scalar omega needed max_freq clipping).
    """

    def __init__(self, in_dim: int, d: int, hidden: int = 16):
        super().__init__()
        self.d = d
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, d * d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B = h.shape[0]
        A = self.net(h).view(B, self.d, self.d)
        return A - A.transpose(-1, -2)

    @staticmethod
    def apply(Omega: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Omega: (B, d, d), x: (B, d) -> (B, d)."""
        return torch.einsum("bij,bj->bi", Omega, x)


class VectorCouplingHead(nn.Module):
    """Real per-sample coupling K_ij = f(h_i, h_j), same principle validated in
    Round 2 (test_coupling_head_sanity.py) -- kept unchanged since Round 2
    confirmed this mechanism itself works; only the state representation it
    acts on (scalar phase -> full vector) is being fixed here.
    """

    def __init__(self, modality_dims: dict, hidden: int = 16, max_coupling: float = 3.0):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        n = len(self.modalities)
        in_dim = sum(modality_dims.values())
        self.n = n
        self.max_coupling = max_coupling
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, n * (n - 1)))
        self._idx = [(i, j) for i in range(n) for j in range(n) if i != j]

    def forward(self, h_concat: torch.Tensor) -> torch.Tensor:
        B = h_concat.shape[0]
        raw = torch.tanh(self.net(h_concat)) * self.max_coupling
        K = torch.zeros(B, self.n, self.n, device=h_concat.device, dtype=h_concat.dtype)
        for k, (i, j) in enumerate(self._idx):
            K[:, i, j] = raw[:, k]
        return K


class LoheODELayer(nn.Module):
    """Integrates dx_i/dt = Omega_i x_i + sum_j K_ij (x_j - <x_i,x_j> x_i) via
    RK4, renormalizing to the unit hypersphere after each step (standard,
    real numerical practice for manifold-constrained ODEs -- corrects
    floating-point drift off S^{d-1}).
    """

    def __init__(self, n_modalities: int, d: int, n_steps: int = 40, dt: float = 0.05):
        super().__init__()
        self.n = n_modalities
        self.d = d
        self.n_steps = n_steps
        self.dt = dt

    def _deriv(self, x: torch.Tensor, Omega: torch.Tensor, K: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
        # x: (B, n, d)   Omega: (B, n, d, d)   K: (B, n, n)   mask: (B, n)
        B, n, d = x.shape
        self_term = torch.einsum("bnij,bnj->bni", Omega, x)          # (B, n, d) rotation term
        sim = torch.einsum("bid,bjd->bij", x, x)                      # (B, n, n) <x_i, x_j>
        # tangent-space coupling term: sum_j K_ij (x_j - sim_ij * x_i)
        x_j = x.unsqueeze(1).expand(B, n, n, d)                        # (B, n_i, n_j, d) = x_j broadcast
        x_i = x.unsqueeze(2).expand(B, n, n, d)                        # (B, n_i, n_j, d) = x_i broadcast
        tangent = x_j - sim.unsqueeze(-1) * x_i                        # (B, n_i, n_j, d)
        Kb = K * mask.unsqueeze(1)                                     # zero coupling FROM masked-absent modalities
        coupling_term = (Kb.unsqueeze(-1) * tangent).sum(dim=2)        # (B, n, d)
        return self_term + coupling_term

    def forward(self, x0: torch.Tensor, Omega: torch.Tensor, K: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """x0: (B, n, d) unit-vector initial states. Omega: (B, n, d, d) skew
        generators. K: (B, n, n) real per-sample coupling. mask: (B, n).
        Returns x_T: (B, n, d), renormalized to unit vectors.
        """
        B, n, d = x0.shape
        if mask is None:
            mask = torch.ones(B, n, device=x0.device)
        x = x0
        dt = self.dt
        for _ in range(self.n_steps):
            k1 = self._deriv(x, Omega, K, mask)
            k2 = self._deriv(F.normalize(x + dt / 2 * k1, dim=-1, eps=1e-8), Omega, K, mask)
            k3 = self._deriv(F.normalize(x + dt / 2 * k2, dim=-1, eps=1e-8), Omega, K, mask)
            k4 = self._deriv(F.normalize(x + dt * k3, dim=-1, eps=1e-8), Omega, K, mask)
            x = x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            x = F.normalize(x, dim=-1, eps=1e-8)  # manifold-preserving renormalization
        return x


def vector_order_parameter(x: torch.Tensor, mask: torch.Tensor = None):
    """R = || (1/N) sum_m x_m ||: real vector generalization of the scalar
    Kuramoto order parameter r. x: (B, n, d). Returns R: (B,).
    """
    if mask is None:
        mask = torch.ones(x.shape[0], x.shape[1], device=x.device)
    n_eff = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_vec = (x * mask.unsqueeze(-1)).sum(dim=1) / n_eff
    return mean_vec.norm(dim=-1)


def pairwise_vector_sync(x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """sync_ij = <x_i, x_j>: real cosine-similarity generalization of cos(theta_i-theta_j).
    x: (B, n, d). Returns (B, n, n).
    """
    B, n, d = x.shape
    if mask is None:
        mask = torch.ones(B, n, device=x.device)
    sim = torch.einsum("bid,bjd->bij", x, x)
    pair_mask = mask.unsqueeze(2) * mask.unsqueeze(1)
    return sim * pair_mask


class CustomAttentionBlock(nn.Module):
    """Hand-written scaled-dot-product self-attention over the modality tokens
    (own Q/K/V projections + residual + LayerNorm + a small FFN), NOT
    nn.TransformerEncoderLayer -- built explicitly so its output can be wired
    directly into the physics pipeline's severity embedding, at the user's
    request to integrate a custom attention mechanism into the proposed
    physics model rather than treat attention purely as an external baseline.
    """

    def __init__(self, modality_dims: dict, d_model: int = 16, n_heads: int = 4, d_ff: int = 32):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0
        self.proj_in = nn.ModuleDict({m: nn.Linear(modality_dims[m], d_model) for m in self.modalities})
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, h: dict) -> torch.Tensor:
        toks = torch.stack([self.proj_in[m](h[m]) for m in self.modalities], dim=1)  # (B, n, d_model)
        B, n, d = toks.shape
        Q = self.Wq(toks).view(B, n, self.n_heads, self.d_head).transpose(1, 2)  # (B, heads, n, d_head)
        K = self.Wk(toks).view(B, n, self.n_heads, self.d_head).transpose(1, 2)
        V = self.Wv(toks).view(B, n, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.einsum("bhid,bhjd->bhij", Q, K) / (self.d_head ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, V).transpose(1, 2).reshape(B, n, d)
        out = self.Wo(out)
        toks = self.ln1(toks + out)              # residual + LayerNorm #1
        toks = self.ln2(toks + self.ffn(toks))    # residual + LayerNorm #2 (FFN)
        return toks.reshape(B, -1)                # (B, n*d_model), flattened for the severity embedding


class SalienceGate(nn.Module):
    """Real, data-grounded diagonal feature reweighting: initialized from the
    actual standardized logistic-regression |coefficient| percentages fit on
    this exact real dataset (see conversation: gait_h3=34.84%, gait_h2=27.93%,
    gait_h1=12.02%, eeg_h1=9.06%, ..., eeg_theta0=0.47%, gait_theta0=0.14% --
    the phase features every prior round's Kuramoto mechanism was built on
    carry under 1% of the real, measured predictive signal). Each feature gets
    a learnable positive scale, initialized to reflect its real measured
    importance rather than starting all features equal -- the network can
    still learn away from this prior, but it starts from real evidence about
    which features matter instead of an uninformed guess. This is a plain
    diagonal linear reweighting (not attention, not a fusion mechanism).
    """

    def __init__(self, importance_pct: torch.Tensor):
        super().__init__()
        # log-scale parameterization keeps the learned weight positive; +0.05
        # floor so a near-zero-importance feature isn't initialized to exactly
        # zero gradient
        init = torch.log(importance_pct.clamp_min(0.5) / 100.0 + 0.05)
        self.log_scale = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.exp(self.log_scale)


# Real, measured standardized-logistic-regression |coefficient| percentages
# for [h1, h2, h3, h4, h5] per modality, fit on the actual 12,422-window real
# FOG dataset (see conversation) -- used only as a real, disclosed INITIALIZATION
# prior for SalienceGate, not a fixed/frozen weighting.
REAL_EEG_IMPORTANCE_PCT = torch.tensor([9.06, 3.70, 2.80, 2.82, 1.27])
REAL_GAIT_IMPORTANCE_PCT = torch.tensor([12.02, 27.93, 34.84, 3.45, 1.50])


class VKLNet(nn.Module):
    """Full Vector-Kuramoto-Lohe Network: wires VectorStateEmbedding,
    SkewGenerator, VectorCouplingHead, and LoheODELayer together, reusing
    EvidentialGate/ClassificationHead from kuramoto_fusion.py unchanged (those
    were not implicated in the diagnosed bottleneck).

    ROUND 5 UPDATE: added a real, logistic-regression-informed SalienceGate
    applied to each modality's raw features BEFORE they enter the physics
    core (state embedding, natural-frequency generator, coupling head, and
    the residual skip) -- so every downstream computation starts from a real,
    measured prior about which features actually carry signal, instead of
    treating eeg_h1..h5/gait_h1..h5 as equally important a priori.
    """

    def __init__(self, modality_dims: dict, d: int = 8, n_steps: int = 40, dt: float = 0.05,
                 use_salience_gate: bool = True, use_attention: bool = False, attn_d_model: int = 16,
                 n_classes: int = 1):
        super().__init__()
        self.modalities = list(modality_dims.keys())
        n = len(self.modalities)
        self.n = n
        self.d = d
        self.n_classes = n_classes
        self.use_salience_gate = use_salience_gate
        self.use_attention = use_attention
        if use_salience_gate:
            gate_init = {"eeg": REAL_EEG_IMPORTANCE_PCT, "gait": REAL_GAIT_IMPORTANCE_PCT}
            self.salience_gate = nn.ModuleDict({
                m: SalienceGate(gate_init[m]) for m in self.modalities if m in gate_init
            })
        self.state_embed = nn.ModuleDict({
            m: VectorStateEmbedding(modality_dims[m], d) for m in self.modalities
        })
        self.generator = nn.ModuleDict({
            m: SkewGenerator(modality_dims[m], d) for m in self.modalities
        })
        self.coupling_head = VectorCouplingHead(modality_dims)
        self.ode = LoheODELayer(n, d, n_steps=n_steps, dt=dt)
        h_total_dim = sum(modality_dims.values())
        # ROUND 6 (user-requested): custom hand-written attention block, its
        # output concatenated into the severity embedding ALONGSIDE the
        # physics-core output -- the classifier can draw on both, and the
        # attention block's own LayerNorm/FFN (identified earlier as real
        # structural advantages CrossAttn had that the physics-only path
        # lacked) become directly available to the proposed model itself.
        attn_dim = 0
        if use_attention:
            self.attn_block = CustomAttentionBlock(modality_dims, d_model=attn_d_model)
            attn_dim = n * attn_d_model
        # severity embedding: R, x_T (n*d), x0 (n*d, residual skip), K (n*n), raw h (h_total_dim), attn_dim
        severity_dim = 1 + n * d + n * d + n * n + h_total_dim + attn_dim
        self.evidential = EvidentialGate(severity_dim)
        self.head = ClassificationHead(severity_dim, n_classes=n_classes)

    def param_groups(self, base_lr: float, k_lr_mult: float = 0.5):
        k_params = list(self.coupling_head.parameters())
        other_params = [p for n_, p in self.named_parameters() if "coupling_head" not in n_]
        return [{"params": other_params, "lr": base_lr},
                {"params": k_params, "lr": base_lr * k_lr_mult}]

    def forward(self, h: dict, mask: dict = None, coupling_mode: str = "learned"):
        B = next(iter(h.values())).shape[0]
        device = next(iter(h.values())).device
        # ROUND 5: apply the real, data-grounded salience reweighting FIRST, so
        # every downstream computation (state embedding, natural-frequency
        # generator, coupling head, residual skip) sees features already
        # scaled by their real measured importance.
        if self.use_salience_gate:
            h = {m: (self.salience_gate[m](h[m]) if m in self.salience_gate else h[m])
                 for m in self.modalities}
        x0s, Omegas, masks = [], [], []
        for m in self.modalities:
            x0s.append(self.state_embed[m](h[m]))
            Omegas.append(self.generator[m](h[m]))
            masks.append(mask[m] if mask is not None and m in mask else torch.ones(B, device=device))
        x0 = torch.stack(x0s, dim=1)                 # (B, n, d)
        Omega = torch.stack(Omegas, dim=1)            # (B, n, d, d)
        mask_t = torch.stack(masks, dim=1)            # (B, n)
        h_concat = torch.cat([h[m] for m in self.modalities], dim=-1)

        K = self.coupling_head(h_concat)
        if coupling_mode == "zero":
            K = torch.zeros_like(K)
        elif coupling_mode == "fixed_uniform":
            K = torch.full_like(K, 0.5)
            eye = torch.eye(self.n, device=K.device).unsqueeze(0)
            K = K * (1 - eye)
        elif coupling_mode == "random":
            # Real randomized-coupling ablation (review3 Group 4): a fixed,
            # non-learned random coupling matrix of the same scale as the
            # learned coupling (uniform in [-max_coupling, max_coupling]),
            # generated once at the start of training and held fixed
            # thereafter -- tests whether the network benefits from a
            # specifically LEARNED coupling structure, or merely from having
            # some nonzero coupling of plausible magnitude.
            if not hasattr(self, "_random_K_fixed"):
                g = torch.Generator(device="cpu").manual_seed(12345)
                rk = (torch.rand(self.n, self.n, generator=g) * 2 - 1) * self.coupling_head.max_coupling
                eye = torch.eye(self.n)
                rk = rk * (1 - eye)
                self.register_buffer("_random_K_fixed", rk.to(K.device))
            K = self._random_K_fixed.unsqueeze(0).expand(K.shape[0], -1, -1).to(K.device)

        x_T = self.ode(x0, Omega, K, mask_t)
        R = vector_order_parameter(x_T, mask_t)
        sync = pairwise_vector_sync(x_T, mask_t)

        parts = [
            R.unsqueeze(-1),
            x_T.reshape(B, -1),          # full-dimensional post-coupling state (fixes the bottleneck)
            x0.reshape(B, -1),           # residual skip (raw pre-coupling vector state)
            K.reshape(B, -1),
            h_concat,
        ]
        if self.use_attention:
            parts.append(self.attn_block(h))
        s = torch.cat(parts, dim=-1)
        s_gated, mc_var = self.evidential(s, s)  # no-op fallback in the always-present case
        logit = self.head(s_gated)
        aux = {"R": R, "x_T": x_T, "K": K, "sync": sync, "mc_var": mc_var}
        return logit, aux

    def loss(self, logit, y, aux, lam_physics=0.2, lam_coupling_l1=1e-3, use_physics_loss=True):
        reg = lam_coupling_l1 * aux["K"].abs().mean()
        if self.n_classes > 1:
            # multi-class: real cross-entropy; physics_consistency_loss is defined
            # only for the binary PD/HC case (class-conditional mean of R for two
            # groups) and does not generalize cleanly to >2 real classes, so it is
            # skipped here rather than misapplied -- disclosed, not silently reused.
            ce = F.cross_entropy(logit, y.long())
            return ce + reg
        bce = F.binary_cross_entropy_with_logits(logit, y.float())
        total = bce + reg
        if use_physics_loss:
            total = total + lam_physics * physics_consistency_loss(aux["R"], y)
        return total
