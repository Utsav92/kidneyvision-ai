"""Voxel uncertainty (entropy, MC dropout) and temperature scaling fitted on validation."""
import numpy as np
from scipy.optimize import minimize_scalar


def entropy(probs):
    p = np.clip(probs.astype(np.float32), 1e-7, 1)
    return -(p * np.log(p)).sum(0) / np.log(len(p))


def mc_dropout(model, x, n=8):
    """x: torch tensor. Dropout active, normalisation layers stay in eval. Returns
    (mean probabilities, mutual information)."""
    import torch
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    with torch.no_grad():
        ps = torch.stack([model(x).softmax(1) for _ in range(n)])
    model.eval()
    mean = ps.mean(0)
    h = -(mean.clamp_min(1e-7).log() * mean).sum(1)
    eh = -(ps.clamp_min(1e-7).log() * ps).sum(2).mean(0)
    return mean, h - eh


def calibration_stats(probs, labels, bins=15):
    """probs (N, C), labels (N,). ECE of the predicted class, Brier score, reliability curve."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    ece, curve = 0.0, []
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            curve.append(dict(confidence=float(conf[m].mean()), accuracy=float(correct[m].mean()), n=int(m.sum())))
    onehot = np.eye(probs.shape[1])[labels]
    return dict(ece=float(ece), brier=float(((probs - onehot) ** 2).sum(1).mean()), reliability=curve)


def fit_temperature(probs, labels):
    logp = np.log(np.clip(probs, 1e-7, 1))

    def nll(t):
        z = logp / t
        z = z - z.max(1, keepdims=True)
        return float(-(z[np.arange(len(labels)), labels] - np.log(np.exp(z).sum(1))).mean())
    return float(minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x)


def apply_temperature(probs, t):
    z = np.log(np.clip(probs, 1e-7, 1)) / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
