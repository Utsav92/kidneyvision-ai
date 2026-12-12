"""Backend-agnostic sliding-window inference. NumPy only: `predict` is any callable
mapping a float32 batch (N, C, *spatial) to logits (N, 4, *spatial)."""
import numpy as np


def _starts(size, patch, overlap):
    if size <= patch:
        return [0]
    n = int(np.ceil((size - patch) / (patch * (1 - overlap)))) + 1
    return [int(round(i * (size - patch) / (n - 1))) for i in range(n)]


def _gaussian(shape):
    w = 1.0
    for i, s in enumerate(shape):
        x = np.arange(s) - (s - 1) / 2
        g = np.exp(-0.5 * (x / (s / 8)) ** 2)
        w = w * g.reshape([-1 if j == i else 1 for j in range(len(shape))])
    return np.maximum(w / w.max(), 1e-3).astype(np.float32)


def softmax(x, axis=1, temperature=1.0):
    x = x / temperature
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


def sliding_window(vol, predict, patch, dim, overlap=0.5, batch=1, temperature=1.0, pad_value=None):
    """vol: normalised (z, y, x). Returns class probabilities (4, z, y, x), float16."""
    patch = tuple(patch)
    pad_value = float(vol.min()) if pad_value is None else pad_value
    if dim == 2:
        k, py, px = patch
        z, y, x = vol.shape
    else:
        pz, py, px = patch
        z, y, x = vol.shape
    min_shape = (z if dim == 2 else max(z, pz), max(y, py), max(x, px))
    pads = [((m - s) // 2, m - s - (m - s) // 2) for s, m in zip(vol.shape, min_shape)]
    v = np.pad(vol, pads, constant_values=pad_value).astype(np.float32)
    Z, Y, X = v.shape
    out = np.zeros((4, Z, Y, X), np.float32)
    weight = np.zeros((Z, Y, X), np.float32)
    if dim == 2:
        w = _gaussian((py, px))
        half = k // 2
        coords = [(zi, yi, xi) for zi in range(Z) for yi in _starts(Y, py, overlap / 2) for xi in _starts(X, px, overlap / 2)]
    else:
        w = _gaussian(patch)
        coords = [(zi, yi, xi) for zi in _starts(Z, pz, overlap) for yi in _starts(Y, py, overlap) for xi in _starts(X, px, overlap)]
    for i in range(0, len(coords), batch):
        group = coords[i:i + batch]
        if dim == 2:
            inp = np.stack([v[np.clip(np.arange(zi - half, zi + half + 1), 0, Z - 1), yi:yi + py, xi:xi + px]
                            for zi, yi, xi in group])
        else:
            inp = np.stack([v[None, zi:zi + pz, yi:yi + py, xi:xi + px] for zi, yi, xi in group])
        probs = softmax(np.asarray(predict(inp), np.float32), 1, temperature)
        for (zi, yi, xi), p in zip(group, probs):
            sz = zi if dim == 2 else slice(zi, zi + pz)
            sl = (sz, slice(yi, yi + py), slice(xi, xi + px))
            out[(slice(None), *sl)] += p * w
            weight[sl] += w
    out /= weight[None]
    crop = tuple(slice(a, a + s) for (a, _), s in zip(pads, vol.shape))
    return out[(slice(None), *crop)].astype(np.float16)
