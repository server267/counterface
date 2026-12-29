"""The counter-face contrast: find what varies on one face of a sheet and not on the other. No ink label is used.

Ink comes and goes across a written face; a back face has none. So in the feature space of a frozen backbone the ink
direction is one along which the written face varies far more than the back face does. Each face is centred on its
own mean first, which removes everything that is merely constant per face (that is what fools a plain "which face is
this?" classifier). The first axis of (covariance of the candidate face - covariance of the control face) is taken
and pointed toward the side on which the candidate face's scores stray far from their mode.

Evidence is then PAIRED. Both faces of the same spot are scored on the same axis, each from the centre of its own
bulk, in units of the control face's spread, and the difference d = candidate - control is formed. Whatever acts on
both faces alike cancels in d. Without ink the two faces are alike, so d is symmetric about zero: the NEGATIVE tail
of d shows how often a difference of a given size arises without ink on the candidate face, and the positive tail
holds the ink. The share of false marks above a level t is estimated as (points with d <= -t) / (points with d >= t),
the target-decoy estimate, with the other face as the decoy. Ink on the other face (a neighbouring sheet pressed
against it, or the sheet's own ink seen through it) fattens the negative tail, so the estimate errs on the safe side.
"""
from __future__ import annotations

import numpy as np

CLIP = 6.0                    # standardised features are limited to +-6 so that a few extreme points cannot set the axis


def _skew(v):
    v = v - v.mean()
    return float((v ** 3).mean() / (v.std() ** 3 + 1e-12))


def bulk_centre(v, share=0.2):
    """The mode: centre of the shortest interval that holds `share` of the values. Bare papyrus scores are packed
    tightly and ink scores are spread out, so the densest fifth sits on the bare papyrus even on a strip where ink
    covers half of the face; on a blank face it is simply the middle."""
    v = np.sort(np.asarray(v, "f8")); n = len(v); k = int(n * share)
    if k < 2:
        return float(np.median(v)) if n else 0.0
    i = int(np.argmin(v[k:] - v[:n - k]))
    return float(np.median(v[i:i + k + 1]))


def _spread(v):
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) or float(np.std(v)) or 1.0


def ink_side(pw, pc, far=3.0):
    """+1 if the candidate face's scores lie far above their own mode more often than far below it (in units of the
    control's spread), else -1. Used to point the axis toward the ink."""
    c = bulk_centre(pw); s = _spread(pc)
    return 1.0 if float((pw - c > far * s).mean()) >= float((pw - c < -far * s).mean()) else -1.0


def standardise(Fw, Fc, okw, okc):
    """Each face minus its own mean, both divided by the control face's standard deviation, limited to +-CLIP.
    Returns the two standardised feature maps [h, w, C]."""
    Xw = np.moveaxis(Fw, 0, -1).astype("f8"); Xc = np.moveaxis(Fc, 0, -1).astype("f8")
    sd = Xc[okc].std(0) + 1e-6
    return np.clip((Xw - Xw[okw].mean(0)) / sd, -CLIP, CLIP), np.clip((Xc - Xc[okc].mean(0)) / sd, -CLIP, CLIP)


def axis(A, B, alpha=1.0):
    """A, B: standardised features [n, C] of the candidate and the control face. First axis of cov(A) - alpha cov(B),
    pointed toward its long tail. Returns (u, record)."""
    if len(A) < 50 * A.shape[1] or len(B) < 50 * A.shape[1]:
        raise ValueError(f"too few points for a {A.shape[1]}-dimensional contrast ({len(A)} and {len(B)})")
    Sw = A.T @ A / len(A); Sc = B.T @ B / len(B)
    val, vec = np.linalg.eigh(Sw - alpha * Sc)
    u = vec[:, -1]
    u = u * ink_side(A @ u, B @ u)
    return u, dict(gain=float(val[-1]), second=float(val[-2]), var_candidate=float(u @ Sw @ u), var_control=float(u @ Sc @ u), skew=_skew(A @ u))


def _blur(a, ok, sigma):
    """Gaussian mean over the usable points only (a point never borrows from where its face was not found)."""
    if not sigma:
        return a
    from scipy import ndimage as ndi
    w = ndi.gaussian_filter(ok.astype("f8"), sigma)
    return ndi.gaussian_filter(np.where(ok, a, 0.0), sigma) / np.maximum(w, 1e-6)


def crossfit(Fw, Fc, okw, okc, k=4, guard=4, alpha=1.0, smooth=1.5, fitw=None, fitc=None):
    """Scores of both faces along the contrast axis, where the axis applied to a point was never fitted on it.
    The region is cut into k bands along its longer side; for each band the axis comes from the OTHER bands (minus a
    guard strip). Without this the first axis of a 32-dimensional contrast finds, by chance alone, a direction along
    which even a blank face seems to exceed its control. Centring and scaling use all points (no direction is chosen
    there), and one calibration is applied to the stitched scores. Before calibration the scores are averaged over a
    small neighbourhood (`smooth` feature points, 6 voxels by default): a pen stroke is several times wider than that,
    the speckle a reader shows on bare fibres is not.
    `fitw`, `fitc` (default: all usable points) are the points the centring, the axis and the calibration are taken
    from; every usable point still gets a score. They are used to keep broad areas out of the fit (see broad_areas).
    Returns dict(zw, zc [h, w] in units of the control's spread, done, fits, show_w, show_c (one axis fitted on all
    points: for the picture only, never for a count))."""
    h, w = okw.shape
    fitw = okw if fitw is None else (fitw & okw); fitc = okc if fitc is None else (fitc & okc)
    if fitw.sum() < 2 or fitc.sum() < 2:
        return dict(done=np.zeros((h, w), bool), fits=[])
    Zw, Zc = standardise(Fw, Fc, fitw, fitc)
    pos = (np.arange(w)[None, :] if w >= h else np.arange(h)[:, None]) * np.ones((h, w), int)
    n = max(h, w)
    k = max(2, min(k, n // 24))
    edges = np.linspace(0, n, k + 1).astype(int)
    sw = np.full((h, w), np.nan); sc = np.full((h, w), np.nan); fits = []
    for i in range(k):
        test = (pos >= edges[i]) & (pos < edges[i + 1])
        train = (pos < edges[i] - guard) | (pos >= edges[i + 1] + guard)
        try:
            u, rec = axis(Zw[fitw & train], Zc[fitc & train], alpha)
        except ValueError:
            continue
        sw[test] = (Zw @ u)[test]; sc[test] = (Zc @ u)[test]
        fits.append(dict(band=[int(edges[i]), int(edges[i + 1])], u=u, **rec))
    done = np.isfinite(sw)
    if not fits:
        return dict(done=done, fits=[])
    sw, sc = _blur(np.nan_to_num(sw), okw & done, smooth), _blur(np.nan_to_num(sc), okc & done, smooth)
    cal = calibration(sw, sc, fitw & done, fitc & done)
    out = dict(zw=(sw - cal["centre_w"]) / cal["sigma"], zc=(sc - cal["centre_c"]) / cal["sigma"], done=done, fits=fits, cal=cal)
    try:
        u_all, rec_all = axis(Zw[fitw], Zc[fitc], alpha)
        a, b = _blur(Zw @ u_all, okw, smooth), _blur(Zc @ u_all, okc, smooth)
        c2 = calibration(a, b, fitw, fitc)
        out.update(show_w=(a - c2["centre_w"]) / c2["sigma"], show_c=(b - c2["centre_c"]) / c2["sigma"], u_all=u_all, all=rec_all)
    except ValueError:
        pass
    return out


def local_quantiles(z, ok, qs, window=124, cell=4, least=0.5, chunk=40000):
    """Quantiles of a score map in a sliding window (window x window feature points; the values are means over
    cells of cell x cell points, every second or third cell is taken). Returns one map [h, w] per quantile.
    A point is judged only if at least `least` of its window holds usable points (at the rim of a region a window
    is cut off and one blot can fill what is left of it); other points take the value of the nearest judged point,
    and a region narrower than half a window is not judged at all (zeros)."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy import ndimage as ndi
    h, w = z.shape
    hc, wc = -(-h // cell), -(-w // cell)
    pad = ((0, hc * cell - h), (0, wc * cell - w))
    cnt = np.pad(ok, pad).reshape(hc, cell, wc, cell).sum((1, 3))
    g = np.pad(np.where(ok, z, 0.0), pad).reshape(hc, cell, wc, cell).sum((1, 3)) / np.maximum(cnt, 1)
    g = np.where(cnt >= max(1, cell * cell // 4), g, np.nan).astype("f4")
    half = max(2, int(round(window / cell)) // 2); dil = max(1, (2 * half + 1) // 10)
    V = sliding_window_view(np.pad(g, half, constant_values=np.nan), (2 * half + 1, 2 * half + 1))[:, :, ::dil, ::dil].reshape(hc * wc, -1)
    m = V.shape[1]; need = max(12, int(least * m))
    raw = np.empty((len(qs), hc * wc), "f4")
    for s in range(0, hc * wc, chunk):
        v = np.sort(V[s:s + chunk], axis=1)                              # missing values sort to the end
        nv = np.isfinite(v).sum(1)
        for i, q in enumerate(qs):
            idx = np.clip((q * (nv - 1)).astype(int), 0, m - 1)
            raw[i, s:s + chunk] = np.where(nv >= need, np.take_along_axis(v, idx[:, None], 1)[:, 0], np.nan)
    out = []
    for i in range(len(qs)):
        b = raw[i].reshape(hc, wc); bad = ~np.isfinite(b)
        if bad.all():
            out.append(np.zeros((h, w), "f4")); continue
        if bad.any():
            idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
            b = b[idx[0], idx[1]]
        out.append(ndi.zoom(b, cell, order=1, grid_mode=True, mode="nearest")[:h, :w].astype("f4"))
    return out


def broad_areas(z, ok, window=124, level=3.0, ratio=0.5):
    """Where even the LOW values of a face's score are high: in a window of `window` feature points the lower
    quartile lies above `level` spreads and above `ratio` of the upper decile. Writing stands on bare ground: between
    its strokes the score falls far below what it reaches on them, however bold the hand (on the bold known lines the
    lower quartile stays under a third of the upper decile). A soft cloud a few millimetres across has no such
    ground. An area like that is not judged as writing: it is reported, and kept out of the fit and of the counts.
    Returns the mask [h, w] of the window centres (the area itself reaches about half a window further)."""
    lo, hi = local_quantiles(z, ok, (0.25, 0.90), window)
    return ok & (lo >= level) & (lo >= ratio * hi)


def calibration(sw, sc, okw, okc):
    """Both faces are measured from their own mode (bulk_centre), by the same rule, and in units of the control
    face's spread (1.4826 x median absolute deviation)."""
    a = sw[okw]; b = sc[okc]
    return dict(centre_w=bulk_centre(a), centre_c=bulk_centre(b), sigma=_spread(b))


def paired(zw, zc, both):
    """d = (candidate - control) / sqrt(2) at the points where both faces were found."""
    return np.where(both, (zw - zc) / np.sqrt(2.0), 0.0)


def tails(d, both, levels=(2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)):
    """For each level t: share of paired points with d >= t (marks), with d <= -t (what arises without ink on the
    candidate face), and the estimated false share among the marks."""
    v = d[both]; rows = []
    for t in levels:
        p, n = float((v >= t).mean()), float((v <= -t).mean())
        rows.append(dict(level=float(t), marks=p, decoy=n, false_share=(min(1.0, n / p) if p > 0 else None)))
    return rows


def level_for(d, both, q=0.05, floor=2.0, least=50):
    """Lowest level t at which (1 + points with d <= -t) / (points with d >= t) is at most q, with at least `least`
    marks. None if there is none."""
    v = d[both]
    pos = np.sort(v[v > 0]); neg = np.sort(-v[v < 0])
    for t in np.arange(floor, 40.0, 0.25):
        p = len(pos) - np.searchsorted(pos, t, "left"); n = len(neg) - np.searchsorted(neg, t, "left")
        if p < least:
            return None
        if (1 + n) <= q * p:
            return float(t)
    return None


def asymmetry(d, both, t=5.0, block=32, draws=400, seed=1):
    """Share of paired points with d >= t against the share with d <= -t, with a block-bootstrap 95 % interval of
    their difference (blocks of `block` x `block` feature points). A blank pair of faces gives a difference near 0."""
    H, W = d.shape
    bid = (np.arange(H)[:, None] // block) * (W // block + 1) + np.arange(W)[None, :] // block
    ids = np.unique(bid[both])
    up = np.array([((d >= t) & both)[bid == i].sum() for i in ids], "f8"); dn = np.array([((d <= -t) & both)[bid == i].sum() for i in ids], "f8")
    den = np.array([both[bid == i].sum() for i in ids], "f8")
    rng = np.random.default_rng(seed); vals = []
    for _ in range(draws):
        pick = rng.integers(0, len(ids), len(ids))
        vals.append((up[pick].sum() - dn[pick].sum()) / max(den[pick].sum(), 1.0))
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (0.0, 0.0))
    tot = max(den.sum(), 1.0)
    return dict(level=float(t), above=float(up.sum() / tot), below=float(dn.sum() / tot), difference=float((up.sum() - dn.sum()) / tot),
                low=float(lo), high=float(hi), blocks=int(len(ids)), points=int(both.sum()))


def places(d, both, level, window=256, top=6, least=0.2):
    """Where the excess sits: half-overlapping windows of `window` x `window` feature points, ranked by the number of
    points with d >= level minus the number with d <= -level. Windows with fewer than `least` of their points paired
    are left out. Returns a list of dicts (rows, cols in feature points; paired, marks, decoys, excess = share)."""
    H, W = d.shape
    def box(a):
        c = np.zeros((H + 1, W + 1), "i8"); c[1:, 1:] = np.cumsum(np.cumsum(a.astype("i8"), 0), 1)
        return c
    P, U, N = box(both), box(both & (d >= level)), box(both & (d <= -level))
    step = max(1, window // 2); out = []
    for r0 in range(0, max(H - window // 2, 1), step):
        for c0 in range(0, max(W - window // 2, 1), step):
            r1, c1 = min(r0 + window, H), min(c0 + window, W)
            s = lambda c: int(c[r1, c1] - c[r0, c1] - c[r1, c0] + c[r0, c0])
            n, u, v = s(P), s(U), s(N)
            if n >= least * window * window and u > v:
                out.append(dict(rows=[r0, r1], cols=[c0, c1], paired=n, marks=u, decoys=v, excess=(u - v) / n))
    return sorted(out, key=lambda q: q["marks"] - q["decoys"], reverse=True)[:top]
