"""Scores a tree segmentation against synthetic truth: one-to-one matching of tree tops, then precision / recall / F1."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def tops(x, y, h, ids):
    """(id, x, y, height) of every segment: the highest point."""
    out = []
    for i in np.unique(ids[ids > 0]):
        m = np.nonzero(ids == i)[0]
        k = m[np.argmax(h[m])]
        out.append((int(i), float(x[k]), float(y[k]), float(h[k])))
    return out


def score(det, truth, margin=8.0, size=60.0, tol=lambda R: max(1.6, 0.6 * R)):
    """det: list of (id,x,y,h). truth: list of dicts. Trees within `margin` of the plot edge are ignored (both)."""
    def inner(x, y): return margin <= x <= size - margin and margin <= y <= size - margin
    det = [d for d in det if inner(d[1], d[2])]
    tr = [t for t in truth if inner(t["x"], t["y"])]
    res = {}
    for name, sel in (("all", lambda t: True), ("canopy", lambda t: t["story"] == 1), ("under", lambda t: t["story"] == 2)):
        T = [t for t in tr if sel(t)]
        D = det if name != "under" else det
        if not T:
            continue
        C = np.full((len(D), len(T)), 1e6)
        for i, d in enumerate(D):
            for j, t in enumerate(T):
                dist = np.hypot(d[1] - t["x"], d[2] - t["y"])
                if dist <= tol(t["R"]):
                    C[i, j] = dist
        if len(D):
            r, c = linear_sum_assignment(C)
            ok = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e5]
        else:
            ok = []
        tp = len(ok)
        P = tp / max(len(D), 1) if name == "all" else float("nan")
        R_ = tp / len(T)
        # for the story split precision is not meaningful (a detection can belong to either), report recall only
        F = 2 * P * R_ / (P + R_) if (P == P and P + R_ > 0) else float("nan")
        pos = [C[i, j] for i, j in ok]
        hh = [abs(D[i][3] - T[j]["H"]) for i, j in ok]
        res[name] = dict(n_true=len(T), n_det=len(D) if name == "all" else None, tp=tp, precision=P, recall=R_, f1=F,
                         pos_err=float(np.mean(pos)) if pos else float("nan"), h_err=float(np.mean(hh)) if hh else float("nan"))
    return res


def point_level(pred, truth, min_iou=0.5, ignore_truth0=True):
    """Point-level instance scoring: every predicted segment is matched to the true tree it overlaps most (IoU).
    Returns detection precision / recall / F1 at `min_iou`, and the mean IoU of the matched trees. pred and truth are
    integer label arrays over the same points (0 = no tree)."""
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    P = [int(i) for i in np.unique(pred[pred > 0])]
    T = [int(i) for i in np.unique(truth[truth > 0])]
    if not P or not T:
        return dict(precision=0.0, recall=0.0, f1=0.0, mean_iou=0.0, n_pred=len(P), n_true=len(T))
    tp_idx = {t: np.nonzero(truth == t)[0] for t in T}
    iou = np.zeros((len(P), len(T)))
    for a, p in enumerate(P):
        pi = np.nonzero(pred == p)[0]
        ps = set(pi.tolist())
        for b, t in enumerate(T):
            inter = len(ps.intersection(tp_idx[t].tolist())) if len(pi) and len(tp_idx[t]) else 0
            if inter:
                iou[a, b] = inter / (len(pi) + len(tp_idx[t]) - inter)
    r, c = linear_sum_assignment(-iou)
    ok = [(a, b) for a, b in zip(r, c) if iou[a, b] >= min_iou]
    tp = len(ok)
    pr, rc = tp / len(P), tp / len(T)
    return dict(precision=pr, recall=rc, f1=(2 * pr * rc / (pr + rc) if pr + rc else 0.0),
                mean_iou=float(np.mean([iou[a, b] for a, b in ok])) if ok else 0.0, n_pred=len(P), n_true=len(T))
