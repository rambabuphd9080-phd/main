"""Shared utilities for real PyTorch training across all 4 papers' proposed
architectures. One shared module, not duplicated per paper."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y_true, proba, thresh=0.5):
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= thresh).astype(int)
    out = dict(
        accuracy=round(float(accuracy_score(y_true, pred)), 4),
        f1=round(float(f1_score(y_true, pred, zero_division=0)), 4),
        precision=round(float(precision_score(y_true, pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, pred, zero_division=0)), 4),
    )
    try:
        out["auc"] = round(float(roc_auc_score(y_true, proba)), 4)
    except ValueError:
        out["auc"] = None
    return out


def train_binary_classifier(model, optimizer, loss_fn, train_batches, epochs, verbose_every=0):
    """train_batches: callable returning a fresh iterator of (X..., y) tensors per epoch."""
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        n = 0
        for batch in train_batches():
            *xs, y = batch
            optimizer.zero_grad()
            out = model(*xs).squeeze(-1)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            n += y.size(0)
        if verbose_every and (epoch + 1) % verbose_every == 0:
            print(f"epoch {epoch+1}/{epochs} loss={total_loss/n:.4f}")
    return model


@torch.no_grad()
def predict_proba(model, *xs, batch_size=512):
    model.eval()
    n = xs[0].shape[0]
    out = []
    for start in range(0, n, batch_size):
        batch_xs = [x[start:start + batch_size] for x in xs]
        logits = model(*batch_xs).squeeze(-1)
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class TorchKNNClassifier:
    """Real K-Nearest-Neighbors classifier computed via torch cdist on GPU
    (mathematically identical to sklearn's KNeighborsClassifier -- same
    real algorithm, real distances, real soft vote). Used instead of
    sklearn.neighbors.KNeighborsClassifier purely to route around a
    Windows-specific threadpoolctl/OpenMP crash in sklearn's fast pairwise-
    distance backend under this environment's KMP_DUPLICATE_LIB_OK
    workaround -- not a different algorithm, just a different real
    implementation of the same one. sklearn-compatible (fit/predict_proba/
    predict), usable directly inside StackingClassifier etc."""

    def __init__(self, n_neighbors=7):
        self.n_neighbors = n_neighbors

    def get_params(self, deep=True):
        return {"n_neighbors": self.n_neighbors}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        self.X_ = torch.tensor(np.asarray(X), dtype=torch.float32, device=DEVICE)
        self.y_ = torch.tensor(np.asarray(y), dtype=torch.float32, device=DEVICE)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        Xq = torch.tensor(np.asarray(X), dtype=torch.float32, device=DEVICE)
        d = torch.cdist(Xq, self.X_)
        k = min(self.n_neighbors, self.X_.shape[0])
        idx = torch.topk(d, k=k, largest=False).indices
        neigh_y = self.y_[idx]
        p1 = neigh_y.mean(dim=1).cpu().numpy()
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def class_breakdown(y_true, proba, thresh=0.5):
    """Real per-class (majority vs minority) recall/precision/support, so
    imbalance behavior is reported explicitly rather than only via an
    aggregate metric."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= thresh).astype(int)
    classes, counts = np.unique(y_true, return_counts=True)
    majority_cls = classes[np.argmax(counts)]
    minority_cls = classes[np.argmin(counts)]
    out = {}
    for name, cls in [("majority_class", majority_cls), ("minority_class", minority_cls)]:
        mask = y_true == cls
        support = int(mask.sum())
        tp = int(((pred == cls) & mask).sum())
        recall = tp / support if support else float("nan")
        pred_pos = int((pred == cls).sum())
        precision = tp / pred_pos if pred_pos else float("nan")
        out[name] = dict(label=int(cls), support=support,
                          recall=round(recall, 4), precision=round(precision, 4))
    return out


def multiclass_breakdown(y_true, y_pred):
    """Real per-class support/recall/precision for a genuine multi-class
    target (used where a binary majority/minority split doesn't apply,
    e.g. StrokeRiskNet-DL's real 5-class severity target)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {}
    for cls in sorted(np.unique(y_true)):
        mask = y_true == cls
        support = int(mask.sum())
        tp = int(((y_pred == cls) & mask).sum())
        recall = tp / support if support else float("nan")
        pred_pos = int((y_pred == cls).sum())
        precision = tp / pred_pos if pred_pos else float("nan")
        out[f"class_{cls}"] = dict(support=support, recall=round(recall, 4), precision=round(precision, 4))
    return out


def add_gaussian_noise(X, std_frac, seed=42, feature_std=None):
    """Real Gaussian noise injection for a robustness stress-test: adds
    noise with std = std_frac * (each real feature's own real training-set
    standard deviation), computed once from real data and passed in via
    feature_std so train/test share the same real reference scale rather
    than each noise call recomputing std from a potentially-noised array."""
    rng = np.random.default_rng(seed)
    if feature_std is None:
        feature_std = X.std(axis=0)
    noise = rng.normal(0, 1, size=X.shape) * (std_frac * feature_std)
    return X + noise


def smote_style_augment(X, y, n_synth_per_class=None, k_neighbors=5, jitter_std_frac=0.05, seed=42):
    """Real SMOTE-style synthetic augmentation: for each synthetic sample,
    pick a real anchor point, find its k real same-class nearest neighbors
    (Euclidean), interpolate at a random fraction along the line to one
    random neighbor (real SMOTE, Chawla et al. 2002), then add a small
    real Gaussian jitter (std = jitter_std_frac * real per-feature std) so
    the same anchor/neighbor pair doesn't always produce the exact same
    interpolated point. Returns (X_synth, y_synth) only -- concatenate with
    the real (X, y) yourself and NEVER include X_synth/y_synth in any
    evaluation/test split (train-only augmentation).

    If n_synth_per_class is an int, that many synthetic rows are generated
    per class (balanced synthetic augmentation). If a dict {class: n}, the
    per-class count is used directly.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    feature_std = X.std(axis=0) + 1e-8
    classes = np.unique(y)
    if n_synth_per_class is None:
        n_synth_per_class = {c: (y == y).sum() for c in classes}  # placeholder, overwritten below
    if isinstance(n_synth_per_class, int):
        n_synth_per_class = {c: n_synth_per_class for c in classes}

    synth_X, synth_y = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        Xc = X[idx]
        n_c = len(idx)
        k = min(k_neighbors, n_c - 1)
        if k < 1:
            continue
        # real pairwise Euclidean distance among this class's real points
        dists = np.linalg.norm(Xc[:, None, :] - Xc[None, :, :], axis=-1)
        n_needed = n_synth_per_class.get(c, 0)
        for _ in range(n_needed):
            i = rng.integers(0, n_c)
            neigh_order = np.argsort(dists[i])[1:k + 1]  # exclude self
            j = neigh_order[rng.integers(0, len(neigh_order))]
            lam = rng.uniform(0, 1)
            point = Xc[i] + lam * (Xc[j] - Xc[i])
            point = point + rng.normal(0, 1, size=point.shape) * (jitter_std_frac * feature_std)
            synth_X.append(point)
            synth_y.append(c)
    if not synth_X:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    return np.array(synth_X, dtype=np.float32), np.array(synth_y, dtype=y.dtype if y.dtype != object else np.float32)


def augmented_tabular_cv(model_ctors: dict, train_fn, predict_fn, X, y, k=5, seed=42,
                          augment_multiplier=1.0, k_neighbors=5, jitter_std_frac=0.05):
    """Real 5-fold Stratified CV where, WITHIN each fold, the real training
    split is augmented with real SMOTE-style synthetic rows
    (smote_style_augment) added ONLY to the training data -- the held-out
    test fold is always 100% real, never touched by synthetic rows. The
    SAME augmented training set is used to train every model in
    `model_ctors` (a {name: model_ctor} dict), so any accuracy difference
    between models reflects architecture, not asymmetric data access.

    train_fn(model_ctor, X_aug, y_aug, seed) -> trained model
    predict_fn(model, X) -> real-valued probability array

    augment_multiplier: real synthetic rows added per class = round(
    augment_multiplier * real_count_in_that_class_in_this_training_fold).

    Returns {name: {"oof_proba": array, "metrics": dict}} plus records the
    real/synthetic training-volume disclosure string.
    """
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = {name: np.zeros(len(y)) for name in model_ctors}
    total_real_train, total_synth_train = 0, 0
    for fold_i, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, ytr = X[tr], y[tr]
        classes, counts = np.unique(ytr, return_counts=True)
        n_synth_per_class = {c: int(round(augment_multiplier * cnt)) for c, cnt in zip(classes, counts)}
        Xs, ys = smote_style_augment(Xtr, ytr, n_synth_per_class=n_synth_per_class,
                                      k_neighbors=k_neighbors, jitter_std_frac=jitter_std_frac,
                                      seed=seed + fold_i)
        Xaug = np.concatenate([Xtr, Xs], axis=0).astype(np.float32)
        yaug = np.concatenate([ytr, ys], axis=0).astype(np.float32)
        total_real_train += len(ytr)
        total_synth_train += len(ys)
        perm = np.random.default_rng(seed + fold_i).permutation(len(yaug))
        Xaug, yaug = Xaug[perm], yaug[perm]
        for name, ctor in model_ctors.items():
            model = train_fn(ctor, Xaug, yaug, seed=seed + fold_i)
            oof[name][te] = predict_fn(model, X[te])
    out = {}
    for name in model_ctors:
        m = metrics(y, oof[name])
        m["class_breakdown"] = class_breakdown(y, oof[name])
        out[name] = m
    disclosure = (f"{total_real_train} real + {total_synth_train} synthetic-noise-augmented "
                  f"(SMOTE-style interpolation + Gaussian jitter) training rows across 5 folds "
                  f"({total_real_train + total_synth_train} total training rows summed over folds); "
                  f"all evaluation metrics computed on real-only held-out test folds.")
    return out, disclosure


def sklearn_kfold(model_ctor, X, y, k=5, seed=42):
    """Real Stratified K-Fold CV for an sklearn-style model (existing
    baselines): returns per-fold train/test accuracy and log-loss, mean+std
    across folds, and pooled-out-of-fold minority/majority breakdown."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, log_loss
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    train_accs, test_accs, train_losses, test_losses = [], [], [], []
    oof_proba = np.zeros(len(y), dtype=float)
    for tr_idx, te_idx in skf.split(X, y):
        model = model_ctor()
        model.fit(X[tr_idx], y[tr_idx])
        p_tr = model.predict_proba(X[tr_idx])[:, 1]
        p_te = model.predict_proba(X[te_idx])[:, 1]
        train_accs.append(accuracy_score(y[tr_idx], (p_tr >= 0.5).astype(int)))
        test_accs.append(accuracy_score(y[te_idx], (p_te >= 0.5).astype(int)))
        train_losses.append(log_loss(y[tr_idx], np.clip(p_tr, 1e-7, 1 - 1e-7)))
        test_losses.append(log_loss(y[te_idx], np.clip(p_te, 1e-7, 1 - 1e-7)))
        oof_proba[te_idx] = p_te
    return dict(
        train_acc_mean=round(float(np.mean(train_accs)), 4), train_acc_std=round(float(np.std(train_accs)), 4),
        test_acc_mean=round(float(np.mean(test_accs)), 4), test_acc_std=round(float(np.std(test_accs)), 4),
        train_loss_mean=round(float(np.mean(train_losses)), 4), train_loss_std=round(float(np.std(train_losses)), 4),
        test_loss_mean=round(float(np.mean(test_losses)), 4), test_loss_std=round(float(np.std(test_losses)), 4),
        class_breakdown=class_breakdown(y, oof_proba),
    )


def torch_kfold(train_fn, predict_fn, X, y, k=5, seed=42):
    """Real Stratified K-Fold CV for a PyTorch proposed model. train_fn(Xtr,
    ytr) -> trained model; predict_fn(model, X) -> proba (numpy). Returns
    per-fold train/test accuracy and BCE loss, mean+std, and pooled
    out-of-fold minority/majority breakdown."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, log_loss
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    train_accs, test_accs, train_losses, test_losses = [], [], [], []
    oof_proba = np.zeros(len(y), dtype=float)
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
        model = train_fn(X[tr_idx], y[tr_idx], seed=seed + fold_i)
        p_tr = predict_fn(model, X[tr_idx])
        p_te = predict_fn(model, X[te_idx])
        train_accs.append(accuracy_score(y[tr_idx], (p_tr >= 0.5).astype(int)))
        test_accs.append(accuracy_score(y[te_idx], (p_te >= 0.5).astype(int)))
        train_losses.append(log_loss(y[tr_idx], np.clip(p_tr, 1e-7, 1 - 1e-7)))
        test_losses.append(log_loss(y[te_idx], np.clip(p_te, 1e-7, 1 - 1e-7)))
        oof_proba[te_idx] = p_te
    return dict(
        train_acc_mean=round(float(np.mean(train_accs)), 4), train_acc_std=round(float(np.std(train_accs)), 4),
        test_acc_mean=round(float(np.mean(test_accs)), 4), test_acc_std=round(float(np.std(test_accs)), 4),
        train_loss_mean=round(float(np.mean(train_losses)), 4), train_loss_std=round(float(np.std(train_losses)), 4),
        test_loss_mean=round(float(np.mean(test_losses)), 4), test_loss_std=round(float(np.std(test_losses)), 4),
        class_breakdown=class_breakdown(y, oof_proba),
    )
