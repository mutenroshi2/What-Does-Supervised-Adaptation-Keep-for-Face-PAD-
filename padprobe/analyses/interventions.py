"""Does the information matter for generalisation?

inlp    Leave-one-nuisance-value-out detection (e.g. leave-one-dataset-out).
        Remove rank-r nuisance-predictive directions (INLP) from the features
        BEFORE training the detection head; compare with rank-matched random
        and top-PC removal. Projections are fit on training values only.
unseen  Leave-one-task-value-out detection (e.g. unseen attack type):
        detect-only head vs detect + auxiliary task head.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..design import subject_split
from ..heads import embed, train_head
from ..probes import pairwise_probe
from ..report import bootstrap_ci, fmt, save_json, table


# ------------------------------------------------------------------ projections
def _nullspace(W):
    Q, _ = np.linalg.qr(W.T)
    return np.eye(W.shape[1]) - Q @ Q.T


def inlp_projection(X, labels, rank, seed):
    """Iterative nullspace projection (Ravfogel et al., 2020)."""
    D, k = X.shape[1], len(set(labels))
    per_iter = max(1, k - 1)
    dirs, Xw, P = np.zeros((0, D)), X, np.eye(D)
    while len(dirs) < rank:
        clf = LogisticRegression(max_iter=300, random_state=seed).fit(Xw, labels)
        dirs = np.vstack([dirs, clf.coef_[:per_iter]])[:rank]
        P = _nullspace(dirs)
        Xw = X @ P
    return P


def random_projection(D, rank, seed):
    return _nullspace(np.random.default_rng(seed).standard_normal((rank, D)))


def toppc_projection(X, rank):
    _, _, Vt = np.linalg.svd(X - X.mean(0, keepdims=True), full_matrices=False)
    return _nullspace(Vt[:rank])


def _auc(m, X, y, cfg):
    return roc_auc_score(y, embed(m, X, cfg)[1])


def inlp(data, cfg, ranks=(8, 32, 64, 128), methods=("inlp", "random", "toppc"),
         max_per_value=4000, rec_n=5000):
    rng0 = np.random.default_rng(0)
    keep = np.concatenate([rng0.choice(np.where(data.nuisance == v)[0],
                                       min(max_per_value, int((data.nuisance == v).sum())),
                                       replace=False) for v in sorted(set(data.nuisance))])
    d = data.subset(keep)
    D = d.X.shape[1]
    ranks = [r for r in ranks if r < D]
    res = []
    for seed in cfg.seed_list:
        for held in sorted(set(d.nuisance)):
            te, tr = d.nuisance == held, d.nuisance != held
            if len(set(d.y[te])) < 2 or len(set(d.nuisance[tr])) < 2:
                continue
            Xtr, Xte = d.X[tr], d.X[te]
            rs = np.random.default_rng(seed)
            ri = rs.choice(int(tr.sum()), min(rec_n, int(tr.sum())), replace=False)

            def rec(Xp):
                return pairwise_probe(Xp[ri], d.nuisance[tr][ri], d.group[tr][ri], seed)

            m = train_head(Xtr, d.y[tr], "mlp2", seed, cfg.train)
            res.append(dict(seed=seed, held=held, method="baseline", rank=0,
                            auc=_auc(m, Xte, d.y[te], cfg.train), rec=rec(Xtr)))
            for meth in methods:
                for r in ranks:
                    P = (inlp_projection(Xtr, d.nuisance[tr], r, seed) if meth == "inlp" else
                         random_projection(D, r, seed) if meth == "random" else
                         toppc_projection(Xtr, r))
                    P = P.astype(np.float32)
                    m = train_head(Xtr @ P, d.y[tr], "mlp2", seed, cfg.train)
                    res.append(dict(seed=seed, held=held, method=meth, rank=r,
                                    auc=_auc(m, Xte @ P, d.y[te], cfg.train), rec=rec(Xtr @ P)))
    if not res:
        raise SystemExit("inlp: no held-out value has both bona fide and attack rows")

    base = {(r["seed"], r["held"]): r for r in res if r["method"] == "baseline"}
    rows = [["baseline", "-", fmt(np.mean([b["auc"] for b in base.values()]), nd=4), "-", "-",
             fmt(np.mean([b["rec"] for b in base.values()]))]]
    summary = {"baseline": dict(auc=float(np.mean([b["auc"] for b in base.values()])),
                                rec=float(np.mean([b["rec"] for b in base.values()])))}
    for meth in methods:
        for r in ranks:
            cells = [x for x in res if x["method"] == meth and x["rank"] == r]
            diff = [c["auc"] - base[(c["seed"], c["held"])]["auc"] for c in cells]
            lo, hi = bootstrap_ci(diff)
            summary[f"{meth}/{r}"] = dict(auc=float(np.mean([c["auc"] for c in cells])),
                                          delta=float(np.mean(diff)), ci=(lo, hi),
                                          rec=float(np.nanmean([c["rec"] for c in cells])))
            s = summary[f"{meth}/{r}"]
            rows.append([meth, r, fmt(s["auc"], nd=4), fmt(s["delta"], True, 4),
                         f"[{fmt(lo, True, 4)}, {fmt(hi, True, 4)}]", fmt(s["rec"])])
    print(table(["method", "rank", "det AUC", "Δ vs base", "95% CI", f"R {data.nuisance_name}"],
                rows, f"NULLSPACE INTERVENTION  (leave-one-{data.nuisance_name}-out)"))
    print("\ninlp hurts but random does not => the removed directions carry detection signal.")
    print(f"R {data.nuisance_name} = residual recoverability after removal (manipulation check).")
    save_json(dict(summary=summary, cells=res), cfg.out, "inlp")
    return summary


def unseen(data, cfg, arch="mlp2"):
    values = sorted(set(data.task[data.y == 1]))
    res = {}
    for T in values:
        for seed in cfg.seed_list:
            head, held = subject_split(data, cfg.head_frac, seed)
            tr = head[(data.y[head] == 0) | (data.task[head] != T)]
            seen = sorted(set(data.task[tr][data.y[tr] == 1]))
            te = held[(data.y[held] == 0) | (data.task[held] == T)]
            if len(seen) < 2 or len(set(data.y[te])) < 2:
                continue
            code = {t: i for i, t in enumerate(seen)}
            aux = np.array([code[data.task[i]] if data.y[i] == 1 else -1 for i in tr])
            for obj in ("detect", "multi"):
                m = train_head(data.X[tr], data.y[tr], arch, seed, cfg.train, objective=obj, aux=aux)
                res.setdefault((T, obj), []).append(_auc(m, data.X[te], data.y[te], cfg.train))
    rows, out, gains = [], {}, []
    for T in values:
        p, q = res.get((T, "detect")), res.get((T, "multi"))
        if not p or not q:
            continue
        g = np.array(q) - np.array(p)
        gains.extend(g)
        lo, hi = bootstrap_ci(g)
        out[T] = dict(detect=float(np.mean(p)), multi=float(np.mean(q)),
                      gain=float(g.mean()), ci=(lo, hi))
        rows.append([T, fmt(np.mean(p)), fmt(np.mean(q)), fmt(g.mean(), True),
                     f"[{fmt(lo, True)}, {fmt(hi, True)}]"])
    if not gains:
        raise SystemExit("unseen: need >= 3 task values among attacks")
    lo, hi = bootstrap_ci(gains)
    out["mean"] = dict(gain=float(np.mean(gains)), ci=(lo, hi),
                       positive=f"{int((np.array(gains) > 0).sum())}/{len(gains)}")
    rows.append(["MEAN", "", "", fmt(np.mean(gains), True), f"[{fmt(lo, True)}, {fmt(hi, True)}]"])
    print(table([f"held-out {data.task_name}", "detect AUC", "multi AUC", "gain", "95% CI"], rows,
                "UNSEEN TASK-VALUE GENERALISATION"))
    print(f"\ngain > 0 in {out['mean']['positive']} (value, seed) pairs. "
          "CI excluding 0 => auxiliary task supervision helps on unseen values.")
    save_json(out, cfg.out, "unseen")
    return out
