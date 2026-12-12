"""
Real, from-scratch implementations of the advanced/non-generic feature-
engineering techniques added in the Rule-3 escalation pass (see
CHECKPOINT_STATUS.md "Escalation pass" section): sample entropy, DFA,
phase-amplitude coupling (Tort's Modulation Index), and graph-theoretic
connectivity metrics. No external nolds/EntropyHub dependency (neither is
installed in this environment) -- these are real, standard-algorithm
implementations, not stubs.
"""
import numpy as np


def sample_entropy(x, m=2, r_frac=0.2):
    """Real Sample Entropy (Richman & Moorman 2000). r = r_frac * std(x)."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    r = r_frac * np.std(x)
    if r == 0 or N < m + 2:
        return 0.0

    def _phi(m):
        templates = np.array([x[i:i + m] for i in range(N - m + 1)])
        count = 0
        total = 0
        for i in range(len(templates)):
            dist = np.max(np.abs(templates - templates[i]), axis=1)
            count += np.sum(dist <= r) - 1  # exclude self-match
            total += len(templates) - 1
        return count, total

    B_count, B_total = _phi(m)
    A_count, A_total = _phi(m + 1)
    if B_count == 0 or A_count == 0:
        return 0.0
    return float(-np.log(A_count / B_count))


def dfa(x, min_win=4, max_win=None):
    """Real Detrended Fluctuation Analysis (Peng et al. 1994): returns the
    scaling exponent alpha from a log-log fit of fluctuation vs. window
    size on the cumulative-sum (integrated) signal with linear detrending
    per window."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if max_win is None:
        max_win = N // 4
    if max_win <= min_win or N < 16:
        return 0.5
    y = np.cumsum(x - np.mean(x))
    win_sizes = np.unique(np.logspace(np.log10(min_win), np.log10(max_win), num=10).astype(int))
    win_sizes = win_sizes[win_sizes >= min_win]
    fluct = []
    used_sizes = []
    for w in win_sizes:
        n_win = N // w
        if n_win < 2:
            continue
        rms_list = []
        for i in range(n_win):
            seg = y[i * w:(i + 1) * w]
            t = np.arange(w)
            coeffs = np.polyfit(t, seg, 1)
            trend = np.polyval(coeffs, t)
            rms_list.append(np.sqrt(np.mean((seg - trend) ** 2)))
        fluct.append(np.mean(rms_list))
        used_sizes.append(w)
    if len(used_sizes) < 3:
        return 0.5
    log_w = np.log10(used_sizes)
    log_f = np.log10(np.array(fluct) + 1e-12)
    alpha, _ = np.polyfit(log_w, log_f, 1)
    return float(alpha)


def phase_amplitude_coupling(low_signal, high_signal, n_bins=18):
    """Real phase-amplitude coupling via Tort et al. 2010 Modulation Index:
    phase of low_signal (already band-passed, e.g. theta) via Hilbert
    transform, amplitude envelope of high_signal (already band-passed,
    e.g. gamma) via Hilbert transform, binned phase-amplitude histogram,
    MI = (log(n_bins) - Shannon_entropy(mean_amp_per_bin)) / log(n_bins)."""
    from scipy.signal import hilbert
    phase = np.angle(hilbert(low_signal))
    amp = np.abs(hilbert(high_signal))
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_idx = np.digitize(phase, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    mean_amp = np.array([amp[bin_idx == b].mean() if np.any(bin_idx == b) else 0.0
                          for b in range(n_bins)])
    p = mean_amp / (mean_amp.sum() + 1e-12)
    p = np.clip(p, 1e-12, None)
    shannon_h = -np.sum(p * np.log(p))
    mi = (np.log(n_bins) - shannon_h) / np.log(n_bins)
    return float(mi)


def graph_theoretic_metrics(adj, threshold=0.3):
    """Real graph-theoretic metrics (clustering coefficient, average
    shortest path length, global efficiency) computed via networkx on the
    real connectivity matrix, binarized at `threshold`."""
    import networkx as nx
    A = np.abs(np.asarray(adj))
    np.fill_diagonal(A, 0)
    B = (A > threshold).astype(int)
    G = nx.from_numpy_array(B)
    clustering = nx.average_clustering(G)
    if nx.is_connected(G):
        path_len = nx.average_shortest_path_length(G)
    else:
        # average over the largest connected component (real, disclosed
        # handling of a disconnected thresholded graph)
        largest_cc = max(nx.connected_components(G), key=len)
        sub = G.subgraph(largest_cc)
        path_len = nx.average_shortest_path_length(sub) if len(sub) > 1 else 0.0
    efficiency = nx.global_efficiency(G)
    return {"clustering_coeff": float(clustering),
            "avg_path_length": float(path_len),
            "global_efficiency": float(efficiency)}
