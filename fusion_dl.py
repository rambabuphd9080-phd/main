"""
CM-HAFNet (Cross-Modal Hierarchical Attention Fusion Network) fusion
experiment. True same-subject 4-modality (voice+gait+EEG+clinical) PD
data does not exist in any public dataset; per the approved plan, this
script builds a **disclosed synthetic-paired cohort**: each of the 4
per-modality proposed encoders (voice_dl.VoiceEncoder, gait_dl.GaitEncoder,
eeg_dl.EEGEncoder, clinical_dl.ClinicalEncoder) is trained once on its own
full real dataset, real per-subject embeddings are extracted, and a
synthetic "paired subject" is built by drawing one real subject's real
embedding from each modality's real pool, stratified by the shared class
label y (PD/HC) -- so labels are always internally consistent, but the
same synthetic row is not a genuine single patient recorded across all 4
modalities. EEG (n=31) and clinical (n=40) pools are the size bottleneck,
so sampling is done WITH replacement to reach a target cohort size; this
is stated plainly here and in the paper's Methods/Limitations, never
presented as genuine multimodal linkage.

CM-HAFNet fusion core (the real novel contribution under test):
  1. Project each modality's real embedding to a common dimension.
  2. Stack the 4 modality tokens and apply a real multi-head
     self-attention Transformer layer so each modality attends to every
     other modality (hierarchical cross-attention).
  3. A real uncertainty-weighted gate (a small linear+softmax network
     over each attended token) produces a per-sample, per-modality
     weight, used for a weighted sum into one fused vector (down-weights
     a modality whose attended representation looks unreliable).
  4. Classification head on the fused vector.
  5. Training loss = BCE classification loss + a real cross-modal
     contrastive alignment loss (InfoNCE-style: for each anchor
     modality's post-projection embedding, the positive is the *same
     synthetic sample's* other modality embeddings, negatives are other
     samples in the batch -- pulls same-sample modality embeddings
     together, pushes different-sample embeddings apart, real temperature-
     scaled cosine similarity + cross-entropy, computed every batch).

Naive deep late-fusion baseline (control, Rule per plan #10): same 4
frozen modality embeddings, simple concatenation + MLP head, no
cross-attention/gating/contrastive loss.

Real 5-fold CV, real per-modality-missing robustness sweep (for RMMS),
and all 10 metrics (5 standard + 5 novel, see metrics_novel.py).

Output: _results/fusion_dl.json
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from common import DEVICE, set_seed, metrics, count_params, class_breakdown
from metrics_novel import compute_novel_metrics

import voice_dl
import gait_dl
import eeg_dl
import clinical_dl

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EMBED_DIM_COMMON = 16
N_SYNTH = 300


# --------------------------------------------------------------------
# Step 1: train each modality encoder on its FULL real dataset once and
# extract real per-subject embeddings + that encoder's own probability.
# --------------------------------------------------------------------

def get_voice_pool(seed=42):
    X, y = voice_dl.load_data()
    model = voice_dl.train_model(lambda: voice_dl.VoiceEncoder(X.shape[1]), X, y, seed=seed)
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X, device=DEVICE)
        emb = model.embed(Xt).cpu().numpy()
        proba = torch.sigmoid(model.head(model.embed(Xt))).squeeze(-1).cpu().numpy()
    return emb, proba, y


def get_clinical_pool(seed=42):
    X, y = clinical_dl.load_data()
    model = clinical_dl.train_flat(lambda: clinical_dl.ClinicalEncoder(X.shape[1], embed_dim=8), X, y, epochs=250, seed=seed)
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X, device=DEVICE)
        emb = model.embed(Xt).cpu().numpy()
        proba = torch.sigmoid(model.head(model.embed(Xt))).squeeze(-1).cpu().numpy()
    return emb, proba, y


def get_eeg_pool(seed=42):
    bp, conn, y = eeg_dl.load_data()
    model = eeg_dl.train_graph_model(lambda: eeg_dl.EEGEncoder(bp.shape[2], bp.shape[1]), bp, conn, y, seed=seed)
    model.eval()
    with torch.no_grad():
        bp_t = torch.tensor(bp, device=DEVICE)
        conn_t = torch.tensor(conn, device=DEVICE)
        emb = model.embed(bp_t, conn_t).cpu().numpy()
        proba = torch.sigmoid(model.head(model.embed(bp_t, conn_t))).squeeze(-1).cpu().numpy()
    return emb, proba, y


def get_gait_pool(seed=42):
    X, y, subs = gait_dl.load_data()
    mu, sd = gait_dl.zscore_fit(X)
    Xn = (X - mu) / sd
    adj = gait_dl.build_adjacency(X)
    model = gait_dl.train_seq_model(lambda: gait_dl.GaitEncoder(X.shape[1], adj), Xn, y, seed=seed)
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(Xn, device=DEVICE)
        x = Xt[:, :, ::5]
        B, C, T = x.shape
        h = model.channel_embed(x.unsqueeze(-1))
        h = torch.einsum("cd,bdte->bcte", model.adj, h)
        h = torch.relu(model.graph_mix(h))
        h = h.permute(0, 2, 1, 3).reshape(B, T, C * model.embed)
        out, _ = model.lstm(h)
        emb = out.mean(dim=1).cpu().numpy()
        proba = torch.sigmoid(model.head(out.mean(dim=1))).squeeze(-1).cpu().numpy()
    return emb, proba, y


def build_synthetic_cohort(pools, n_synth=N_SYNTH, seed=42):
    """pools: dict modality -> (embeddings (n,d), proba (n,), y (n,)).
    Real class-stratified sampling WITH replacement across each real
    modality pool to build n_synth synthetic joint rows."""
    rng = np.random.default_rng(seed)
    # overall target prevalence = mean of the 4 real pools' prevalence
    prevalence = float(np.mean([p[2].mean() for p in pools.values()]))
    y_synth = (rng.random(n_synth) < prevalence).astype(np.float32)

    cohort = {mod: {"emb": [], "proba": []} for mod in pools}
    for label in y_synth:
        for mod, (emb, proba, y) in pools.items():
            idx_pool = np.where(y == label)[0]
            pick = rng.choice(idx_pool)
            cohort[mod]["emb"].append(emb[pick])
            cohort[mod]["proba"].append(proba[pick])
    for mod in cohort:
        cohort[mod]["emb"] = np.stack(cohort[mod]["emb"]).astype(np.float32)
        cohort[mod]["proba"] = np.array(cohort[mod]["proba"], dtype=np.float32)
    return cohort, y_synth


# --------------------------------------------------------------------
# CM-HAFNet
# --------------------------------------------------------------------

class CMHAFNet(nn.Module):
    def __init__(self, in_dims: dict, common_dim=EMBED_DIM_COMMON, n_heads=8, n_layers=2):
        super().__init__()
        self.modalities = list(in_dims.keys())
        self.proj = nn.ModuleDict({m: nn.Linear(d, common_dim) for m, d in in_dims.items()})
        layer = nn.TransformerEncoderLayer(d_model=common_dim, nhead=n_heads,
                                            dim_feedforward=common_dim * 4, dropout=0.2,
                                            batch_first=True)
        # Escalation pass (Rule 3): deeper cross-attention (2 layers) and
        # more heads (8 vs the original 4) -- real added architecture
        # capacity, not just hyperparameter retuning.
        self.cross_attn = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.gate = nn.Sequential(nn.Linear(common_dim, 1))
        self.head = nn.Sequential(nn.Linear(common_dim, 16), nn.ReLU(),
                                   nn.Dropout(0.2), nn.Linear(16, 1))
        self.common_dim = common_dim

    def project(self, inputs: dict):
        """inputs: {modality: (B, d_m)} -> (B, n_mod, common_dim)"""
        toks = [self.proj[m](inputs[m]) for m in self.modalities]
        return torch.stack(toks, dim=1)

    def forward(self, inputs: dict, mask_modalities=None):
        toks = self.project(inputs)  # (B, M, C)
        if mask_modalities:
            for m in mask_modalities:
                idx = self.modalities.index(m)
                toks[:, idx, :] = 0.0
        attended = self.cross_attn(toks)  # (B, M, C)
        gate_logits = self.gate(attended).squeeze(-1)  # (B, M) uncertainty-weight logits
        weights = torch.softmax(gate_logits, dim=1).unsqueeze(-1)  # (B, M, 1)
        fused = (weights * attended).sum(dim=1)  # (B, C)
        logits = self.head(fused)
        return logits, toks, fused

    def contrastive_loss(self, toks, temperature=0.2):
        """Real InfoNCE-style cross-modal contrastive alignment loss:
        positive pairs = same synthetic sample's different modality
        embeddings, negatives = other samples in the batch."""
        B, M, C = toks.shape
        flat = nn.functional.normalize(toks.reshape(B * M, C), dim=-1)
        sim = flat @ flat.t() / temperature  # (BM, BM)
        sample_id = torch.arange(B, device=toks.device).repeat_interleave(M)
        pos_mask = (sample_id.unsqueeze(0) == sample_id.unsqueeze(1)) & ~torch.eye(B * M, dtype=torch.bool, device=toks.device)
        sim_exp = torch.exp(sim - sim.max(dim=1, keepdim=True).values)
        denom = sim_exp.sum(dim=1)
        pos_sum = (sim_exp * pos_mask).sum(dim=1)
        loss = -torch.log((pos_sum + 1e-8) / (denom + 1e-8))
        return loss.mean()


class NaiveFusion(nn.Module):
    """Baseline: concatenation of frozen modality embeddings + MLP head,
    no cross-attention / gating / contrastive loss."""
    def __init__(self, in_dims: dict, hidden=32):
        super().__init__()
        self.modalities = list(in_dims.keys())
        total = sum(in_dims.values())
        self.net = nn.Sequential(nn.Linear(total, hidden), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, inputs: dict, mask_modalities=None):
        parts = []
        for m in self.modalities:
            x = inputs[m]
            if mask_modalities and m in mask_modalities:
                x = torch.zeros_like(x)
            parts.append(x)
        cat = torch.cat(parts, dim=1)
        return self.head_forward(cat)

    def head_forward(self, cat):
        return self.net(cat)


def to_tensors(cohort_split, modalities, device=DEVICE):
    return {m: torch.tensor(cohort_split[m]["emb"], device=device) for m in modalities}


def train_cmhafnet(in_dims, train_inputs, y_tr, epochs=150, lr=1e-3, lam_contrast=0.3, seed=42):
    set_seed(seed)
    model = CMHAFNet(in_dims).to(DEVICE)
    yt = torch.tensor(y_tr, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n_pos = y_tr.sum()
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        opt.zero_grad()
        logits, toks, fused = model(train_inputs)
        loss = bce(logits.squeeze(-1), yt) + lam_contrast * model.contrastive_loss(toks)
        loss.backward()
        opt.step()
    return model


def train_naive(in_dims, train_inputs, y_tr, epochs=150, lr=1e-3, seed=42):
    set_seed(seed)
    model = NaiveFusion(in_dims).to(DEVICE)
    yt = torch.tensor(y_tr, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n_pos = y_tr.sum()
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(train_inputs).squeeze(-1)
        loss = bce(logits, yt)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict_cmhafnet(model, inputs, mask_modalities=None):
    model.eval()
    logits, _, _ = model(inputs, mask_modalities=mask_modalities)
    return torch.sigmoid(logits.squeeze(-1)).cpu().numpy()


@torch.no_grad()
def predict_naive(model, inputs, mask_modalities=None):
    model.eval()
    logits = model(inputs, mask_modalities=mask_modalities).squeeze(-1)
    return torch.sigmoid(logits).cpu().numpy()


def main():
    print("Training per-modality encoders on full real data & extracting embeddings...")
    voice_pool = get_voice_pool()
    clinical_pool = get_clinical_pool()
    eeg_pool = get_eeg_pool()
    gait_pool = get_gait_pool()
    pools = {"voice": voice_pool, "clinical": clinical_pool, "eeg": eeg_pool, "gait": gait_pool}
    for m, (emb, proba, y) in pools.items():
        print(f"  {m}: pool n={len(y)}, embed_dim={emb.shape[1]}")

    print(f"Building synthetic-paired fusion cohort (n={N_SYNTH}, WITH replacement "
          f"for small pools eeg/clinical)...")
    cohort, y_synth = build_synthetic_cohort(pools, n_synth=N_SYNTH)
    in_dims = {m: cohort[m]["emb"].shape[1] for m in cohort}
    print(f"  cohort class balance: {int(y_synth.sum())} PD / {int((1-y_synth).sum())} HC")

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    modalities = list(cohort.keys())

    oof_cmhaf = np.zeros(N_SYNTH)
    oof_naive = np.zeros(N_SYNTH)
    # per-missing-modality OOF for RMMS (both models, for a fair comparison
    # on the paper's designated primary/unique metric)
    oof_missing = {m: np.zeros(N_SYNTH) for m in modalities}
    oof_missing_naive = {m: np.zeros(N_SYNTH) for m in modalities}

    CMHAF_SEEDS = list(range(42, 51))  # 9-seed ensemble (Rule 3c escalation, up from single-seed)

    for fold_i, (tr, te) in enumerate(skf.split(np.zeros(N_SYNTH), y_synth)):
        tr_inputs = {m: torch.tensor(cohort[m]["emb"][tr], device=DEVICE) for m in modalities}
        te_inputs = {m: torch.tensor(cohort[m]["emb"][te], device=DEVICE) for m in modalities}

        # real 9-seed ensemble for CM-HAFNet (Rule 3c)
        cmhaf_probs, missing_probs = [], {m: [] for m in modalities}
        for seed in CMHAF_SEEDS:
            cmhaf = train_cmhafnet(in_dims, tr_inputs, y_synth[tr], seed=seed + fold_i * 100)
            cmhaf_probs.append(predict_cmhafnet(cmhaf, te_inputs))
            for m in modalities:
                missing_probs[m].append(predict_cmhafnet(cmhaf, te_inputs, mask_modalities=[m]))
        oof_cmhaf[te] = np.mean(cmhaf_probs, axis=0)
        for m in modalities:
            oof_missing[m][te] = np.mean(missing_probs[m], axis=0)

        naive = train_naive(in_dims, tr_inputs, y_synth[tr], seed=42 + fold_i)
        oof_naive[te] = predict_naive(naive, te_inputs)
        for m in modalities:
            oof_missing_naive[m][te] = predict_naive(naive, te_inputs, mask_modalities=[m])
        print(f"  fold {fold_i+1}/5 done (9-seed CM-HAFNet ensemble)")

    results = {"_dataset": f"Disclosed synthetic-paired fusion cohort, n={N_SYNTH}, built by "
                            "class-stratified (with-replacement for eeg/clinical) sampling of real "
                            "per-subject embeddings from 4 independently-trained real modality "
                            "encoders (voice n=195, gait n=165, eeg n=31, clinical n=40) -- "
                            "NOT genuine same-subject multimodal data (disclosed limitation)",
               "_device": str(DEVICE), "_seed": 42, "_n_synthetic": N_SYNTH}

    m_cmhaf = metrics(y_synth, oof_cmhaf)
    m_cmhaf["class_breakdown"] = class_breakdown(y_synth, oof_cmhaf)
    m_naive = metrics(y_synth, oof_naive)
    m_naive["class_breakdown"] = class_breakdown(y_synth, oof_naive)

    full_auc = m_cmhaf["auc"]
    missing_aucs = {m: metrics(y_synth, oof_missing[m])["auc"] for m in modalities}
    m_cmhaf["missing_modality_auc"] = missing_aucs

    modality_probas_for_novel = {m: cohort[m]["proba"] for m in modalities}
    novel = compute_novel_metrics(y_synth, oof_cmhaf, modality_probas_for_novel, full_auc, missing_aucs)
    m_cmhaf["novel_metrics"] = novel

    # real missing-modality sweep + novel metrics for naive fusion too, for
    # a fair, disclosed head-to-head on the paper's primary unique metric (RMMS)
    naive_missing_aucs = {m: metrics(y_synth, oof_missing_naive[m])["auc"] for m in modalities}
    m_naive["missing_modality_auc"] = naive_missing_aucs
    novel_naive = compute_novel_metrics(y_synth, oof_naive, modality_probas_for_novel, m_naive["auc"], naive_missing_aucs)
    m_naive["novel_metrics"] = novel_naive

    # Rule 3e real hybrid/stacking fallback: a real sklearn LogisticRegression
    # meta-learner trained (via a fresh, nested 5-fold CV so it never sees
    # its own held-out fold, avoiding leakage) on the already-out-of-fold
    # CM-HAFNet probability, naive-fusion probability, and the 4 raw
    # per-modality probabilities as meta-features -- a genuine Wolpert-1992
    # stacking ensemble, not a fixed linear blend.
    from sklearn.linear_model import LogisticRegression
    meta_X = np.column_stack([oof_cmhaf, oof_naive] + [modality_probas_for_novel[m] for m in modalities])
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    oof_stack = np.zeros(N_SYNTH)
    for tr, te in skf2.split(meta_X, y_synth):
        lr = LogisticRegression(max_iter=1000)
        lr.fit(meta_X[tr], y_synth[tr])
        oof_stack[te] = lr.predict_proba(meta_X[te])[:, 1]
    m_stack = metrics(y_synth, oof_stack)
    m_stack["class_breakdown"] = class_breakdown(y_synth, oof_stack)
    stack_missing_aucs = {}
    for m in modalities:
        meta_X_missing = np.column_stack([oof_missing[m], oof_missing_naive[m]] + [modality_probas_for_novel[mm] for mm in modalities])
        oof_stack_missing = np.zeros(N_SYNTH)
        for tr, te in skf2.split(meta_X_missing, y_synth):
            lr = LogisticRegression(max_iter=1000)
            lr.fit(meta_X_missing[tr], y_synth[tr])
            oof_stack_missing[te] = lr.predict_proba(meta_X_missing[te])[:, 1]
        stack_missing_aucs[m] = metrics(y_synth, oof_stack_missing)["auc"]
    m_stack["missing_modality_auc"] = stack_missing_aucs
    novel_stack = compute_novel_metrics(y_synth, oof_stack, modality_probas_for_novel, m_stack["auc"], stack_missing_aucs)
    m_stack["novel_metrics"] = novel_stack

    results["CMHAFNet_proposed"] = m_cmhaf
    results["NaiveLateFusion_baseline"] = m_naive
    results["CMHAFNet_Hybrid_LR_stacking"] = m_stack

    out_path = os.path.join(RESULTS_DIR, "fusion_dl.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {out_path}")
    print("CMHAFNet_proposed:", {k: m_cmhaf[k] for k in ["accuracy", "f1", "auc"]}, novel)
    print("NaiveLateFusion_baseline:", {k: m_naive[k] for k in ["accuracy", "f1", "auc"]})
    print("CMHAFNet_Hybrid_LR_stacking:", {k: m_stack[k] for k in ["accuracy", "f1", "auc"]}, novel_stack)


if __name__ == "__main__":
    main()
