"""
Review-driven correction rerun: the headline VKLNet_proposed numbers in
Q1_paper.docx (AUC 0.8695 fold-avg) were produced with use_attention=False
in nonlinear_features_run.train_vkl, despite the paper's Section 3.4 and
architecture diagram describing CustomAttentionBlock as integral to VKLNet.
This reruns ONLY VKLNet with use_attention=True on the identical real
GroupKFold(5) split, identical nonlinear-augmented 27-dim feature set,
identical 50-epoch budget -- and reuses the already-saved real CrossAttn/
NaiveConcat/LogisticRegression OOF predictions (unchanged, no need to
retrain baselines) for an apples-to-apples significance comparison.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import compute_metrics
from stats_tests import compare_models
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors

EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")


def train_vkl_attn(h_tr, y_tr, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


if __name__ == "__main__":
    df = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)

    oof_proba_vkl = np.zeros(len(df))
    fold_metrics_vkl = []
    fold_test_idx = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, y_te = to_tensors(df_te, mu, sd)

        vkl = train_vkl_attn(h_tr, y_tr, epochs=EPOCHS, seed=fold)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.sigmoid(logit).numpy()
        oof_proba_vkl[te_idx] = proba
        m = compute_metrics(df_te["y"].values, proba)
        fold_metrics_vkl.append(m)
        fold_test_idx.append(te_idx.tolist())
        torch.save(vkl.state_dict(), os.path.join(CKPT_DIR, f"VKLNet_proposed_attn_fold{fold}.pt"))
        print(f"Fold {fold+1}/5: AUC={m['auc']:.4f}")

    agg = {k: {"mean": float(np.mean([x[k] for x in fold_metrics_vkl])),
               "std": float(np.std([x[k] for x in fold_metrics_vkl]))}
           for k in fold_metrics_vkl[0]}
    print("\nVKLNet_proposed (WITH attention) fold-averaged:")
    for k, v in agg.items():
        print(f"  {k:20s}: {v['mean']:.4f} +/- {v['std']:.4f}")

    # Load existing real baseline OOF (unchanged, already on disk)
    baselines = {}
    for m in ["CrossAttn", "NaiveConcat", "LogisticRegression"]:
        baselines[m] = np.load(os.path.join(RESULTS_DIR, f"{m}_oof_proba.npy"))

    sig_results = {}
    beats_numerically = 0
    beats_significantly = 0
    for m, proba_b in baselines.items():
        res = compare_models(df["y"].values, oof_proba_vkl, proba_b,
                              name_proposed="VKLNet_proposed_attn", name_baseline=m)
        sig_results[m] = res
        numeric_win = res["auc_proposed"] > res["auc_baseline"]
        sig_win = numeric_win and res["delong_p_value"] < 0.05
        beats_numerically += int(numeric_win)
        beats_significantly += int(sig_win)
        print(f"\nvs. {m}: AUC {res['auc_proposed']:.4f} vs {res['auc_baseline']:.4f} "
              f"({'WIN' if numeric_win else 'loss'}), DeLong p={res['delong_p_value']:.4f} "
              f"({'SIGNIFICANT' if res['delong_p_value']<0.05 else 'not significant'})")

    out = {
        "epochs": EPOCHS, "n_windows": len(df), "n_subjects": int(df["subject"].nunique()),
        "use_attention": True,
        "fold_metrics": fold_metrics_vkl,
        "summary_metrics": agg,
        "significance_vs_baselines": sig_results,
        "beats_numerically": beats_numerically, "beats_significantly": beats_significantly,
        "n_baselines": len(baselines),
        "fold_test_idx": fold_test_idx,
        "pooled_auc_proposed": sig_results["CrossAttn"]["auc_proposed"],
    }
    with open(os.path.join(RESULTS_DIR, "final_results_summary_attn.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    np.save(os.path.join(RESULTS_DIR, "VKLNet_proposed_attn_oof_proba.npy"), oof_proba_vkl)
    print(f"\nSaved to {RESULTS_DIR}/final_results_summary_attn.json")
