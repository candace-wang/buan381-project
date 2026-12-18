#!/usr/bin/env python3
"""
replication.py — independent replication of the BUAN/ECON 381 predictive-analytics activity
==========================================================================================

What it does
  1. Reads the two cleaned data sets and the page's exported row assignments
     (training/holdout set and cross-validation fold of every row).
  2. Recomputes, from the data alone, every number in the page's tables at the
     default settings (seed 10, 70% training, K = 5):
       - Part 1 and Part 5 descriptive statistics,
       - the regression benchmark (Part 3) and classification benchmark (Part 7):
         every in-sample, cross-validated and holdout error, fold error and coefficient,
       - the holdout confusion matrix, sensitivity and specificity of every classifier
         at threshold 0.5 (Part 7),
       - the regression and classification tuning/regularization results (Parts 4 and 8):
         every grid value, fold error, standard error, in-sample AUC, fitting loss,
         coefficient path and tuned value.
  3. Only then reads the page's reference JSON files and prints a comparison table:
     calculated value, page value, difference, and a flag.

Flag rule (agreement to three significant digits)
  A number is flagged when |calculated - page| > RTOL * |page| with RTOL = 5e-4 (0.05%).
  When the page value is exactly zero (for example a lasso coefficient set to zero, or an
  expected-zero difference) the relative rule is meaningless, so an explicit absolute
  tolerance applies instead: flagged when |calculated| > ATOL = 1e-8.
  Tuned values, counts, model names and rankings must match exactly.

Files expected in one folder (default: this script's folder; or pass the folder as the
first argument):
  real_estate_uci_clean.csv, raisin_uci_clean.csv,
  partition_regression.csv, partition_classification.csv,
  descriptives.json, benchmark_regression.json, benchmark_classification.json,
  tuning_regression.json, tuning_classification.json

Output: the comparison table on screen and in replication_comparison_python.csv.
Requires Python 3.8+, NumPy and pandas. Runs in well under a minute.

Conventions shared with the page (all taken from its written specification):
  - Standardization is fitted on the training rows of each fit (the full training
    partition, or the training part of each fold): z = (x - mean) / SD, SD with n - 1.
    Means and SDs use plain sequential sums, as the page does.
  - The administrative row_id is never a predictor; it only orders rows and breaks
    exact KNN distance ties.
  - Cross-validated error = unweighted mean of the K fold errors; SE = sample SD of the
    fold errors / sqrt(K).
  - KNN: squared standardized Euclidean distance; neighbours ordered by (distance,
    row_id); exactly k neighbours; scores are sequential sums divided by k; a training
    row's in-sample prediction includes the row itself.
"""

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
RTOL, ATOL = 5e-4, 1e-8
FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
path = lambda name: os.path.join(FOLDER, name)

# =====================================================================================
# 0. Small numerical helpers (written out so every step is visible)
# =====================================================================================

def seq_mean(v):
    """Mean with a plain left-to-right sum (the page's order of operations)."""
    s = 0.0
    for x in v:
        s += float(x)
    return s / len(v)


def seq_sd(v, m=None):
    """Sample standard deviation (n - 1) with sequential sums."""
    if m is None:
        m = seq_mean(v)
    ss = 0.0
    for x in v:
        d = float(x) - m
        ss += d * d
    return math.sqrt(ss / (len(v) - 1))


def median(v):
    a = sorted(v)
    n, h = len(a), len(a) // 2
    return float(a[h]) if n % 2 else (a[h - 1] + a[h]) / 2.0


def quantile7(v, p):
    """Sample quantile by linear interpolation (R type 7)."""
    a = sorted(v)
    h = (len(a) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (h - lo) * (a[hi] - a[lo])


def pearson(x, y):
    mx, my = seq_mean(x), seq_mean(y)
    sxy = sxx = syy = 0.0
    for a, b in zip(x, y):
        dx, dy = a - mx, b - my
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy
    return sxy / math.sqrt(sxx * syy)


def fit_scaler(X):
    """Column means and SDs of the training matrix X (rows = observations)."""
    means = [seq_mean(X[:, j]) for j in range(X.shape[1])]
    sds = [seq_sd(X[:, j], means[j]) for j in range(X.shape[1])]
    return np.array(means), np.array(sds)


def lsq_qr(X, y):
    """Least squares by Householder QR (LAPACK), solving R b = Q'y."""
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)


def rmse(y, yhat):
    return math.sqrt(float(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def accuracy(y, s, t=0.5):
    """Share of rows whose predicted class (score >= t) equals the actual class."""
    return float(np.mean((np.asarray(s) >= t).astype(int) == np.asarray(y)))


def auc(y, s):
    """AUC by the Mann-Whitney statistic with mid-ranks for tied scores."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def logistic(s):
    return 1 / (1 + math.exp(-s)) if s >= 0 else math.exp(s) / (1 + math.exp(s))


def log1p_exp(s):
    return s + math.log1p(math.exp(-s)) if s > 0 else math.log1p(math.exp(s))


def norm_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def log_norm_cdf(z):
    """log Phi(z), accurate in both tails."""
    return math.log1p(-0.5 * math.erfc(z / math.sqrt(2))) if z > 0 else math.log(0.5 * math.erfc(-z / math.sqrt(2)))


LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)

# =====================================================================================
# 1. Read the data and the exported row assignments
# =====================================================================================
RE = pd.read_csv(path("real_estate_uci_clean.csv")).set_index("row_id", drop=False)
RA = pd.read_csv(path("raisin_uci_clean.csv")).set_index("row_id", drop=False)
REG_OUT, REG_KEY = "price_per_ping_10k_ntd", "mrt_distance_m"
REG_IN = ["house_age_years", "mrt_distance_m", "convenience_store_count"]
CLS_OUT, CLS_IN = "variety", ["area_px", "eccentricity", "extent"]


def read_partition(name):
    """Training ids, holdout ids (ascending row_id), fold of each training row, K and seed."""
    p = pd.read_csv(path(name))
    train = sorted(int(i) for i in p.loc[p["set"] == "train", "row_id"])
    hold = sorted(int(i) for i in p.loc[p["set"] == "holdout", "row_id"])
    fold = {int(r.row_id): int(r.fold) for r in p.itertuples() if r.set == "train"}
    K = int(p["K"].iloc[0])
    folds = [[i for i in train if fold[i] == f] for f in range(1, K + 1)]
    return dict(train=train, hold=hold, fold=fold, K=K, folds=folds, seed=int(p["seed"].iloc[0]), share=float(p["train_share"].iloc[0]))


PR, PC = read_partition("partition_regression.csv"), read_partition("partition_classification.csv")
fold_train = lambda P, f: [i for i in P["train"] if P["fold"][i] != f + 1]     # training part of fold f (0-based)

# =====================================================================================
# 2. Comparison bookkeeping
# =====================================================================================
ROWS = []          # one record per compared quantity


def cmp(section, item, calc, page):
    """Record a numeric comparison and decide its flag."""
    calc = float("nan") if calc is None else float(calc)
    page = float("nan") if page is None else float(page)
    diff = calc - page
    if math.isnan(calc) or math.isnan(page):          # a missing value on either side is always flagged
        ROWS.append(dict(section=section, item=item, calculated=calc, page=page, difference=diff, rel_difference=float("nan"), rule="rel", flag="FLAG"))
        return
    if page == 0.0:
        bad, rule = abs(calc) > ATOL, "abs"
    else:
        bad, rule = (not math.isfinite(diff)) or abs(diff) > RTOL * abs(page), "rel"
    rel = abs(diff) / abs(page) if page != 0 else float("nan")
    ROWS.append(dict(section=section, item=item, calculated=calc, page=page, difference=diff, rel_difference=rel, rule=rule, flag="FLAG" if bad else ""))


def cmp_exact(section, item, calc, page):
    """Record an exact comparison (tuned values, counts, names, rankings)."""
    same = calc == page
    ROWS.append(dict(section=section, item=item, calculated=str(calc), page=str(page), difference="" if same else "differs", rel_difference=float("nan"), rule="exact", flag="" if same else "FLAG"))


def cmp_list(section, item, calc, page):
    for i, (a, b) in enumerate(zip(calc, page)):
        cmp(section, f"{item}[{i + 1}]", a, b)
    if len(calc) != len(page):
        cmp_exact(section, item + " length", len(calc), len(page))


# =====================================================================================
# 3. Descriptive statistics (Parts 1 and 5): all rows, original units
# =====================================================================================
def summary(v):
    v = [float(x) for x in v]
    return dict(n=len(v), mean=seq_mean(v), median=median(v), sd=seq_sd(v), min=min(v), max=max(v))


def descriptives():
    out = {"regression": {}, "classification": {}}
    num = REG_IN + [REG_OUT]
    out["regression"]["summaries"] = {v: summary(RE[v]) for v in num}
    out["regression"]["corr"] = {(a, b): pearson(list(RE[a]), list(RE[b])) for i, a in enumerate(num) for b in num[i + 1:]}
    r_out = {v: pearson(list(RE[v]), list(RE[REG_OUT])) for v in REG_IN}
    out["regression"]["key_input"] = max(REG_IN, key=lambda v: abs(r_out[v]))
    out["regression"]["years"] = RE["transaction_year"].value_counts().sort_index().to_dict()
    out["classification"]["summaries"] = {v: summary(RA[v]) for v in CLS_IN}
    out["classification"]["by_class"] = {(v, c): summary(RA.loc[RA[CLS_OUT] == c, v]) for v in CLS_IN for c in (0, 1)}
    cv = CLS_IN + [CLS_OUT]
    out["classification"]["corr"] = {(a, b): pearson(list(RA[a].astype(float)), list(RA[b].astype(float))) for i, a in enumerate(cv) for b in cv[i + 1:]}
    cc = RA[CLS_OUT].value_counts().sort_index().to_dict()
    out["classification"]["counts"] = cc
    out["classification"]["majority"] = max(cc.values()) / len(RA)
    return out


# =====================================================================================
# 4. Regression models (Parts 2-3)
# =====================================================================================
def poly_basis(z, d):
    """Columns 1, z, z^2, ..., z^d (z = standardized MRT distance)."""
    cols, p = [np.ones_like(z)], np.ones_like(z)
    for _ in range(d):
        p = p * z
        cols.append(p)
    return np.column_stack(cols)


def ns_basis(z, kz):
    """Natural cubic spline basis (Hastie, Tibshirani & Friedman, eqs. 5.4-5.5) on z,
    knots kz = boundary knots plus interior knots, all on the standardized scale:
    N1 = 1, N2 = z, N(k+2) = d_k(z) - d_{K-1}(z), d_k = ((z - xi_k)^3_+ - (z - xi_K)^3_+) / (xi_K - xi_k)."""
    K = len(kz)
    pos3 = lambda t: np.where(t > 0, t, 0.0) ** 3
    dk = lambda k: (pos3(z - kz[k]) - pos3(z - kz[K - 1])) / (kz[K - 1] - kz[k])
    cols = [np.ones_like(z), z]
    for k in range(K - 2):
        cols.append(dk(k) - dk(K - 2))
    return np.column_stack(cols)


def knn_order(Ztr, ids, q, kmax):
    """Indices of the kmax nearest training rows to q, by (squared distance, row_id)."""
    d2 = np.zeros(len(ids))
    for j in range(Ztr.shape[1]):                 # add the coordinates one at a time
        d2 = d2 + (Ztr[:, j] - q[j]) ** 2
    order = np.lexsort((np.asarray(ids), d2))     # primary: distance; secondary: row_id
    return order[:kmax]


def knn_scores_all_k(Ztr, ytr, ids, Zq, kmax):
    """For each query, the KNN average for k = 1..kmax (sequential running sums)."""
    out = np.zeros((len(Zq), kmax))
    for r, q in enumerate(Zq):
        idx, s = knn_order(Ztr, ids, q, kmax), 0.0
        for k in range(kmax):
            s += float(ytr[idx[k]])
            out[r, k] = s / (k + 1)
    return out


def reg_fit(model, train, knots=3, k=11):
    """Fit one regression model on training ids; return a dict with predict(ids) and fitted details."""
    ytr = RE.loc[train, REG_OUT].to_numpy(float)
    if model.startswith("poly") or model == "spline":
        x = RE.loc[train, REG_KEY].to_numpy(float)
        m, s = seq_mean(x), seq_sd(x)
        z_of = lambda ids: (RE.loc[ids, REG_KEY].to_numpy(float) - m) / s
        if model == "spline":
            raw = [x.min()] + [quantile7(list(x), j / (knots + 1)) for j in range(1, knots + 1)] + [x.max()]
            kz = [(v - m) / s for v in raw]
            basis = lambda ids: ns_basis(z_of(ids), kz)
        else:
            d = int(model[-1]); basis = lambda ids: poly_basis(z_of(ids), d); raw = kz = None
        b = lsq_qr(basis(train), ytr)
        return dict(coef=b, mean=[m], sd=[s], knots_raw=raw, knots_z=kz, predict=lambda ids: basis(ids) @ b)
    X = RE.loc[train, REG_IN].to_numpy(float)
    means, sds = fit_scaler(X)
    z_of = lambda ids: (RE.loc[ids, REG_IN].to_numpy(float) - means) / sds
    if model == "linear":
        b = lsq_qr(np.column_stack([np.ones(len(train)), z_of(train)]), ytr)
        raw = [b[0] - sum(b[j + 1] * means[j] / sds[j] for j in range(3))] + [b[j + 1] / sds[j] for j in range(3)]
        return dict(coef=b, raw_coef=raw, mean=means, sd=sds, predict=lambda ids: np.column_stack([np.ones(len(ids)), z_of(ids)]) @ b)
    Ztr = z_of(train)
    return dict(mean=means, sd=sds, predict=lambda ids: knn_scores_all_k(Ztr, ytr, train, z_of(ids), k)[:, k - 1])


REG_MODELS = ["poly1", "poly2", "poly3", "poly4", "spline", "linear", "knn"]


def regression_benchmark(knots=3, k=11):
    P, res = PR, {}
    y = lambda ids: RE.loc[ids, REG_OUT].to_numpy(float)
    for mdl in REG_MODELS:
        f = reg_fit(mdl, P["train"], knots, k)
        fr = []
        for fi in range(P["K"]):                                 # refit on each fold's training part
            ff = reg_fit(mdl, fold_train(P, fi), knots, k)
            fr.append(rmse(y(P["folds"][fi]), ff["predict"](P["folds"][fi])))
        cv = sum(fr) / P["K"]
        res[mdl] = dict(fit=f, in_sample=rmse(y(P["train"]), f["predict"](P["train"])), cv=cv, se=seq_sd(fr, cv) / math.sqrt(P["K"]), folds=fr,
                        holdout=rmse(y(P["hold"]), f["predict"](P["hold"])))
    # One-SE rule over polynomial degrees: threshold = lowest CV + its SE; smallest degree at or below it.
    polys = ["poly1", "poly2", "poly3", "poly4"]
    cvs, ses = [res[p]["cv"] for p in polys], [res[p]["se"] for p in polys]
    strict = min(range(4), key=lambda i: (cvs[i], i))
    thr = cvs[strict] + ses[strict]
    chosen = next(i for i in range(4) if cvs[i] <= thr)
    finalists = [polys[chosen], "spline", "linear", "knn"]
    ranking = sorted(finalists, key=lambda m: res[m]["cv"])
    best = res[ranking[0]]
    close = [m for m in ranking[1:] if res[m]["cv"] <= best["cv"] + best["se"]]
    return dict(models=res, strict=strict + 1, one_se=chosen + 1, threshold=thr, finalists=finalists, ranking=ranking, close=close)


# =====================================================================================
# 5. Classification models (Parts 6-7)
# =====================================================================================
def glm_loglik(X, y, b, link):
    s = X @ b
    if link == "logit":
        return sum(yi * si - log1p_exp(si) for yi, si in zip(y, s))
    return sum(log_norm_cdf(si) if yi == 1 else log_norm_cdf(-si) for yi, si in zip(y, s))


def glm_grad_info(X, y, b, link):
    """Gradient of the log-likelihood and the (observed, for probit) information matrix, as sums."""
    s = X @ b
    if link == "logit":
        p = np.array([logistic(v) for v in s]); r = y - p; w = p * (1 - p)
    else:
        lp = np.array([log_norm_cdf(v) for v in s]); lq = np.array([log_norm_cdf(-v) for v in s])
        logphi = -0.5 * s * s - LOG_SQRT_2PI
        r = np.where(y == 1, np.exp(logphi - lp), -np.exp(logphi - lq))
        w = r * (r + s)
    return X.T @ r, (X * w[:, None]).T @ X


def fit_glm(X, y, link, max_iter=100):
    """Maximum likelihood by Newton-Raphson from zero with step halving (the page's estimator).
    Converged when the largest step <= 1e-10 (1 + max|b|) and the largest gradient per row <= 1e-10."""
    n = len(y); b = np.zeros(X.shape[1]); l = glm_loglik(X, y, b, link)
    conv, it = False, 0
    for it in range(1, max_iter + 1):
        g, H = glm_grad_info(X, y, b, link)
        step = np.linalg.solve(H, g)
        t = 1.0
        for _ in range(41):
            cand = b + t * step; lc = glm_loglik(X, y, cand, link)
            if math.isfinite(lc) and lc >= l - 1e-12 * abs(l):
                break
            t /= 2
        step_max = float(np.max(np.abs(step * t)))
        b, l = cand, lc
        gmax = float(np.max(np.abs(glm_grad_info(X, y, b, link)[0]))) / n
        if step_max <= 1e-10 * (1 + np.max(np.abs(b))) and gmax <= 1e-10:
            conv = True
            break
    return dict(beta=b, loglik=l, converged=conv, iterations=it)


def link_fn(model):
    return (lambda s: s) if model == "lpm" else (logistic if model == "logit" else norm_cdf)


def cls_feats(train):
    X = RA.loc[train, CLS_IN].to_numpy(float)
    means, sds = fit_scaler(X)
    return dict(Z=(X - means) / sds, y=RA.loc[train, CLS_OUT].to_numpy(int), mean=means, sd=sds,
                tf=lambda ids: (RA.loc[ids, CLS_IN].to_numpy(float) - means) / sds)


def scores(model, b, Z):
    f = link_fn(model)
    return np.array([f(b[0] + q[0] * b[1] + q[1] * b[2] + q[2] * b[3]) for q in Z])


def cls_fit(model, train, k=11):
    F = cls_feats(train)
    if model == "knn":
        return dict(F=F, score=lambda ids: knn_scores_all_k(F["Z"], F["y"], train, F["tf"](ids), k)[:, k - 1])
    X = np.column_stack([np.ones(len(train)), F["Z"]])
    if model == "lpm":
        fit = dict(beta=lsq_qr(X, F["y"].astype(float)), loglik=None, converged=True)
    else:
        fit = fit_glm(X, F["y"].astype(float), model)
    return dict(F=F, **fit, score=lambda ids: scores(model, fit["beta"], F["tf"](ids)))


CLS_MODELS = ["lpm", "logit", "probit", "knn"]


def confusion(y, s, t=0.5):
    """Holdout confusion matrix at threshold t (predicted Besni when score >= t; Besni = 1 is positive),
    with sensitivity TP / (TP + FN) and specificity TN / (TN + FP)."""
    y, pred = np.asarray(y), (np.asarray(s) >= t).astype(int)
    TP = int(((pred == 1) & (y == 1)).sum()); FN = int(((pred == 0) & (y == 1)).sum())
    TN = int(((pred == 0) & (y == 0)).sum()); FP = int(((pred == 1) & (y == 0)).sum())
    return dict(TN=TN, FP=FP, FN=FN, TP=TP, sensitivity=TP / (TP + FN), specificity=TN / (TN + FP))


def classification_benchmark(k=11):
    P, res = PC, {}
    y = lambda ids: RA.loc[ids, CLS_OUT].to_numpy(int)
    for mdl in CLS_MODELS:
        f = cls_fit(mdl, P["train"], k)
        fa, fu, fconv = [], [], []
        for fi in range(P["K"]):
            ff = cls_fit(mdl, fold_train(P, fi), k)
            s = ff["score"](P["folds"][fi]); yv = y(P["folds"][fi])
            fa.append(accuracy(yv, s)); fu.append(auc(yv, s)); fconv.append(ff.get("converged", True))
        sTr, sHo = f["score"](P["train"]), f["score"](P["hold"])
        cva = sum(fa) / P["K"]
        res[mdl] = dict(fit=f, in_acc=accuracy(y(P["train"]), sTr), cv_acc=cva, se=seq_sd(fa, cva) / math.sqrt(P["K"]), ho_acc=accuracy(y(P["hold"]), sHo),
                        in_auc=auc(y(P["train"]), sTr), cv_auc=sum(fu) / P["K"], ho_auc=auc(y(P["hold"]), sHo), fold_acc=fa, fold_auc=fu,
                        s_tr=sTr, s_ho=sHo, converged=f.get("converged", True) and all(fconv), confusion=confusion(y(P["hold"]), sHo))
    order = CLS_MODELS
    rank_acc = sorted(order, key=lambda m: (-res[m]["cv_acc"], order.index(m)))
    rank_auc = sorted(order, key=lambda m: (-res[m]["cv_auc"], order.index(m)))
    # Majority-class baseline: the more frequent class among the training rows (a tie predicts 0).
    maj = lambda v: 1 if v.sum() > len(v) - v.sum() else 0
    ytr = y(P["train"]); m0 = maj(ytr)
    fb = [accuracy(y(P["folds"][fi]), np.full(len(P["folds"][fi]), maj(y(fold_train(P, fi))))) for fi in range(P["K"])]
    base = dict(majority=m0, counts=[int(len(ytr) - ytr.sum()), int(ytr.sum())], in_acc=accuracy(ytr, np.full(len(ytr), m0)),
                cv_acc=sum(fb) / P["K"], ho_acc=accuracy(y(P["hold"]), np.full(len(P["hold"]), m0)))
    l = res["lpm"]
    oor = dict(trainBelow0=int((l["s_tr"] < 0).sum()), trainAbove1=int((l["s_tr"] > 1).sum()), holdBelow0=int((l["s_ho"] < 0).sum()), holdAbove1=int((l["s_ho"] > 1).sum()))
    return dict(models=res, rank_acc=rank_acc, rank_auc=rank_auc, selected=rank_acc[0], baseline=base, oor=oor)


# =====================================================================================
# 6. Penalized least squares (shared by regression tuning and the penalized LPM)
#    Cost: (1/n) sum (y - b0 - F b)^2 + lambda P(b), P = sum b^2 (ridge) or sum |b| (lasso);
#    b0 is never penalized: center F and y, solve for b, then b0 = mean(y) - mean(F) b.
# =====================================================================================
LAMBDAS = [0.0] + [10 ** (-6 + 9 * i / 48) for i in range(49)]


def lasso_masked(G, c, lam, pen):
    """Exact minimizer of b'Gb - 2c'b + lam * sum_{penalized j} |b_j| by trying every sign
    pattern of the penalized coordinates and keeping the best one that satisfies the
    optimality (KKT) conditions."""
    p = len(c); P = [j for j in range(p) if pen[j]]; free = [j for j in range(p) if not pen[j]]
    best = None
    for code in range(3 ** len(P)):
        s = np.zeros(p); t = code
        for j in P:
            d = t % 3; t //= 3; s[j] = 0 if d == 0 else (1 if d == 1 else -1)
        A = sorted(free + [j for j in P if s[j] != 0]); b = np.zeros(p)
        if A:
            try:
                sol = np.linalg.solve(G[np.ix_(A, A)], c[A] - lam / 2 * s[A])
            except np.linalg.LinAlgError:
                continue
            if not all((not pen[j]) or s[j] * sol[i] > 0 for i, j in enumerate(A)):
                continue
            b[A] = sol
        g = 2 * (c - G @ b)
        if not all(s[j] != 0 or abs(g[j]) <= lam * (1 + 1e-9) + 1e-12 for j in P):
            continue
        obj = b @ G @ b - 2 * b @ c + lam * sum(abs(b[j]) for j in P)
        if best is None or obj < best[1]:
            best = (b, obj)
    return best[0]


def penalized_ls(F, y, lam, kind):
    n, p = F.shape
    fm = np.array([seq_mean(F[:, j]) for j in range(p)]); ym = seq_mean(y)
    Fc, yc = F - fm, y - ym
    if lam == 0:
        b = lsq_qr(Fc, yc)
    elif kind == "ridge":                                 # augmented system [Fc; sqrt(n lam) I] b = [yc; 0]
        b = lsq_qr(np.vstack([Fc, math.sqrt(n * lam) * np.eye(p)]), np.concatenate([yc, np.zeros(p)]))
    else:
        b = lasso_masked(Fc.T @ Fc / n, Fc.T @ yc / n, lam, [True] * p)
    return ym - b @ fm, b


# =====================================================================================
# 7. Regression tuning (Part 4)
# =====================================================================================
def reg_pen_features(model, degree, train):
    """Penalized features fitted on the training ids: z, z^2, ..., z^d (polynomial) or
    z_age, z_mrt, z_stores (linear); returns F for those rows and a transform for others."""
    if model == "poly":
        x = RE.loc[train, REG_KEY].to_numpy(float); m, s = seq_mean(x), seq_sd(x)
        tf = lambda ids: poly_basis((RE.loc[ids, REG_KEY].to_numpy(float) - m) / s, degree)[:, 1:]
    else:
        X = RE.loc[train, REG_IN].to_numpy(float); means, sds = fit_scaler(X)
        tf = lambda ids: (RE.loc[ids, REG_IN].to_numpy(float) - means) / sds
    return tf(train), tf


def tune_reg_penalized(model, degree, kind):
    P = PR; y = lambda ids: RE.loc[ids, REG_OUT].to_numpy(float)
    F, tf = reg_pen_features(model, degree, P["train"]); Fho = tf(P["hold"])
    folds = []
    for fi in range(P["K"]):
        Ff, tff = reg_pen_features(model, degree, fold_train(P, fi))
        folds.append((Ff, y(fold_train(P, fi)), tff(P["folds"][fi]), y(P["folds"][fi])))
    o = dict(ins=[], cv=[], se=[], fold=[], ho=[], b0=[], coef=[])
    for lam in LAMBDAS:
        b0, b = penalized_ls(F, y(P["train"]), lam, kind)
        o["ins"].append(rmse(y(P["train"]), b0 + F @ b)); o["ho"].append(rmse(y(P["hold"]), b0 + Fho @ b))
        o["b0"].append(b0); o["coef"].append(b)
        fr = []
        for Ff, yf, Fv, yv in folds:
            c0, c = penalized_ls(Ff, yf, lam, kind); fr.append(rmse(yv, c0 + Fv @ c))
        cv = sum(fr) / len(fr); o["fold"].append(fr); o["cv"].append(cv); o["se"].append(seq_sd(fr, cv) / math.sqrt(len(fr)))
    o["best"] = max(i for i, v in enumerate(o["cv"]) if v <= min(o["cv"]))          # lowest CV; ties -> larger lambda
    return o


def regression_tuning(RB):
    P = PR; y = lambda ids: RE.loc[ids, REG_OUT].to_numpy(float)
    deg = RB["one_se"]
    T = dict(degree=deg, poly={k: tune_reg_penalized("poly", deg, k) for k in ("ridge", "lasso")},
             linear={k: tune_reg_penalized("linear", 0, k) for k in ("ridge", "lasso")})
    # Spline: 1 to 5 interior knots; ties -> fewer knots.
    sp = dict(values=[1, 2, 3, 4, 5], ins=[], cv=[], ho=[], fold=[], se=[])
    for m in sp["values"]:
        f = reg_fit("spline", P["train"], knots=m)
        fr = [rmse(y(P["folds"][fi]), reg_fit("spline", fold_train(P, fi), knots=m)["predict"](P["folds"][fi])) for fi in range(P["K"])]
        cv = sum(fr) / len(fr)
        sp["ins"].append(rmse(y(P["train"]), f["predict"](P["train"]))); sp["ho"].append(rmse(y(P["hold"]), f["predict"](P["hold"]))); sp["cv"].append(cv)
        sp["fold"].append(fr); sp["se"].append(seq_sd(fr, cv) / math.sqrt(P["K"]))
    sp["best"] = min(range(5), key=lambda i: (sp["cv"][i], i))
    T["spline"] = sp
    # KNN: k = 1 to 50 from one neighbour ordering per query; ties -> larger k.
    def all_k(train, ids):
        X = RE.loc[train, REG_IN].to_numpy(float); means, sds = fit_scaler(X)
        return knn_scores_all_k((X - means) / sds, y(train), train, (RE.loc[ids, REG_IN].to_numpy(float) - means) / sds, 50)
    Str, Sho = all_k(P["train"], P["train"]), all_k(P["train"], P["hold"])
    Sf = [all_k(fold_train(P, fi), P["folds"][fi]) for fi in range(P["K"])]
    kn = dict(values=list(range(1, 51)), ins=[rmse(y(P["train"]), Str[:, k]) for k in range(50)], ho=[rmse(y(P["hold"]), Sho[:, k]) for k in range(50)],
              fold=[[rmse(y(P["folds"][fi]), Sf[fi][:, k]) for fi in range(P["K"])] for k in range(50)])
    kn["cv"] = [sum(fr) / P["K"] for fr in kn["fold"]]
    kn["se"] = [seq_sd(fr, cv) / math.sqrt(P["K"]) for fr, cv in zip(kn["fold"], kn["cv"])]
    kn["best"] = max(i for i, v in enumerate(kn["cv"]) if v <= min(kn["cv"]))
    T["knn"] = kn
    # Summary: before = Part 3 setting (lambda = 0, 3 knots, k = 11); after = tuned value.
    rows = []
    def row(label, what, t, b_idx, value):
        a = t["best"]
        rows.append(dict(model=label, tuned=what, value=value, cvB=t["cv"][b_idx], cvA=t["cv"][a], hoB=t["ho"][b_idx], hoA=t["ho"][a],
                         improved="Yes" if t["ho"][a] < t["ho"][b_idx] else ("No change" if t["ho"][a] == t["ho"][b_idx] else "No")))
    for kind in ("ridge", "lasso"):
        row(f"Degree {deg} polynomial (selected)", ("Ridge" if kind == "ridge" else "Lasso") + " λ", T["poly"][kind], 0, LAMBDAS[T["poly"][kind]["best"]])
    row("Natural cubic spline", "Number of interior knots", sp, 2, sp["values"][sp["best"]])
    for kind in ("ridge", "lasso"):
        row("Multivariate linear", ("Ridge" if kind == "ridge" else "Lasso") + " λ", T["linear"][kind], 0, LAMBDAS[T["linear"][kind]["best"]])
    row("K-nearest neighbors", "Number of neighbors k", kn, 10, kn["values"][kn["best"]])
    T["rows"] = rows
    better = lambda r1, r2: r2 if r2["cvA"] < r1["cvA"] else r1                       # ties -> ridge
    after = dict(poly=better(rows[0], rows[1]), spline=rows[2], linear=better(rows[3], rows[4]), knn=rows[5])
    sel = f"poly{deg}"
    before = dict(poly=RB["models"][sel]["cv"], spline=RB["models"]["spline"]["cv"], linear=RB["models"]["linear"]["cv"], knn=RB["models"]["knn"]["cv"])
    order = ["poly", "spline", "linear", "knn"]
    T["rank_before"] = sorted(order, key=lambda m: before[m]); T["rank_after"] = sorted(order, key=lambda m: after[m]["cvA"])
    return T


# =====================================================================================
# 8. Classification tuning (Part 8)
#    Penalized cost (b0 unpenalized): LPM mean squared error; logit and probit mean
#    negative log-likelihood; plus lambda * P(slopes). lambda = 0 is the Part 7 estimator.
# =====================================================================================
TOL, MAXIT, ACC_TIE = 1e-10, 200, 1e-12
K_ODD = list(range(1, 50, 2))


def fit_pen_glm(X, y, link, lam, kind, start):
    """Ridge: Newton-Raphson on the penalized cost. Lasso: proximal Newton (each step solves the
    local quadratic model plus lambda |b| exactly). Step halving until the cost falls enough.
    Converged when the largest step <= 1e-10 (1 + max|b|) and the optimality residual <= 1e-10."""
    n, p = X.shape
    penalty = lambda b: lam * (np.sum(b[1:] ** 2) if kind == "ridge" else np.sum(np.abs(b[1:])))
    cost = lambda b: -glm_loglik(X, y, b, link) / n + penalty(b)

    def kkt(b, gl):
        r = abs(gl[0])
        for j in range(1, p):
            if kind == "ridge":
                r = max(r, abs(gl[j] + 2 * lam * b[j]))
            elif b[j] != 0:
                r = max(r, abs(gl[j] + lam * np.sign(b[j])))
            else:
                r = max(r, max(0.0, abs(gl[j]) - lam))
        return r
    b = np.array(start, dtype=float); f = cost(b); g, H = glm_grad_info(X, y, b, link)
    conv, res, it = False, float("nan"), 0
    for it in range(1, MAXIT + 1):
        gl, Hm = -g / n, H / n                                      # gradient and Hessian of the mean NLL
        if kind == "ridge":
            A = Hm + 2 * lam * np.diag([0.0] + [1.0] * (p - 1))
            d = np.linalg.solve(A, -(gl + 2 * lam * np.concatenate([[0.0], b[1:]])))
            D = gl @ d + 2 * lam * (b[1:] @ d[1:])
        else:
            bn = lasso_masked(Hm, Hm @ b - gl, 2 * lam, [False] + [True] * (p - 1))
            d = bn - b
            D = gl @ d + lam * (np.sum(np.abs(b[1:] + d[1:])) - np.sum(np.abs(b[1:])))
        t = 1.0
        for _ in range(51):
            cand = b + t * d
            if kind == "lasso" and t == 1.0:
                cand[1:][(b[1:] + d[1:]) == 0] = 0.0                 # exact zeros
            fc = cost(cand)
            if math.isfinite(fc) and fc <= f + 0.25 * t * min(D, 0.0):
                break
            # near the optimum the predicted decrease is below the cost's rounding noise
            if t == 1.0 and math.isfinite(fc) and abs(D) <= 1e-12 * (1 + abs(f)) and fc <= f + 1e-12 * (1 + abs(f)):
                break
            t /= 2
        step = float(np.max(np.abs(d * t)))
        b, f = cand, fc
        g, H = glm_grad_info(X, y, b, link)
        res = kkt(b, -g / n)
        if step <= TOL * (1 + np.max(np.abs(b))) and res <= TOL:
            conv = True
            break
    return b, conv, res


def fit_pen_cls(model, Z, y, lam, kind, start):
    X = np.column_stack([np.ones(len(y)), Z])
    if lam == 0:                                                     # the Part 7 estimator
        if model == "lpm":
            return lsq_qr(X, y.astype(float)), True, 0.0
        f = fit_glm(X, y.astype(float), model)
        return f["beta"], f["converged"], 0.0
    if model == "lpm":
        b0, b = penalized_ls(Z, y.astype(float), lam, kind)
        return np.concatenate([[b0], b]), True, 0.0
    return fit_pen_glm(X, y.astype(float), model, lam, kind, start)


def cls_loss(model, b, Z, y):
    """Unpenalized fitting loss: MSE (LPM) or mean negative log-likelihood (logit, probit)."""
    s = b[0] + Z @ b[1:]
    if model == "lpm":
        return float(np.mean((y - s) ** 2))
    if model == "logit":
        return -sum(yi * si - log1p_exp(si) for yi, si in zip(y, s)) / len(y)
    return -sum(log_norm_cdf(si) if yi == 1 else log_norm_cdf(-si) for yi, si in zip(y, s)) / len(y)


def best_acc(acc, ok):
    """Highest CV accuracy among eligible settings; values within 1e-12 tie; ties -> later index."""
    mx = max(v for v, e in zip(acc, ok) if e)
    return max(i for i, (v, e) in enumerate(zip(acc, ok)) if e and v >= mx - ACC_TIE)


def classification_tuning(CB):
    P = PC
    full = cls_feats(P["train"]); Zho = full["tf"](P["hold"]); yho = RA.loc[P["hold"], CLS_OUT].to_numpy(int)
    folds = []
    for fi in range(P["K"]):
        Ff = cls_feats(fold_train(P, fi)); folds.append((Ff["Z"], Ff["y"], Ff["tf"](P["folds"][fi]), RA.loc[P["folds"][fi], CLS_OUT].to_numpy(int)))
    T = {}
    for model in ("lpm", "logit", "probit"):
        for kind in ("ridge", "lasso"):
            o = dict(coef=[], ok=[], ins=[], inu=[], inl=[], ho=[], hu=[], cv=[], se=[], cu=[], cl=[], fa=[], fu=[])
            prev = np.zeros(4)
            for lam in LAMBDAS:
                b, conv, _ = fit_pen_cls(model, full["Z"], full["y"], lam, kind, prev); prev = b   # warm start: previous lambda
                o["coef"].append(b)
                sTr, sHo = scores(model, b, full["Z"]), scores(model, b, Zho)
                o["ins"].append(accuracy(full["y"], sTr)); o["inu"].append(auc(full["y"], sTr)); o["inl"].append(cls_loss(model, b, full["Z"], full["y"]))
                o["ho"].append(accuracy(yho, sHo)); o["hu"].append(auc(yho, sHo))
                fa, fu, fl, allc = [], [], [], conv
                for Zf, yf, Zv, yv in folds:
                    bf, cf, _ = fit_pen_cls(model, Zf, yf, lam, kind, b)                        # warm start: full fit
                    s = scores(model, bf, Zv)
                    fa.append(accuracy(yv, s)); fu.append(auc(yv, s)); fl.append(cls_loss(model, bf, Zv, yv)); allc = allc and cf
                cva = sum(fa) / len(fa)
                o["cv"].append(cva); o["se"].append(seq_sd(fa, cva) / math.sqrt(len(fa))); o["fa"].append(fa); o["fu"].append(fu)
                o["cu"].append(sum(fu) / len(fu)); o["cl"].append(sum(fl) / len(fl)); o["ok"].append(allc)
            o["best"] = best_acc(o["cv"], o["ok"])
            T[(model, kind)] = o
    # KNN over odd k (k = 11 is the Part 7 setting).
    def all_k(train, ids):
        F = cls_feats(train)
        return knn_scores_all_k(F["Z"], F["y"].astype(float), train, F["tf"](ids), 49)[:, ::2]
    Str, Sho = all_k(P["train"], P["train"]), all_k(P["train"], P["hold"])
    Sf = [all_k(fold_train(P, fi), P["folds"][fi]) for fi in range(P["K"])]
    brier = lambda yv, s: float(np.mean((yv - s) ** 2))                    # KNN fitting loss: Brier score (MSE of the score)
    kn = dict(ins=[accuracy(full["y"], Str[:, i]) for i in range(25)], inu=[auc(full["y"], Str[:, i]) for i in range(25)],
              inl=[brier(full["y"], Str[:, i]) for i in range(25)],
              ho=[accuracy(yho, Sho[:, i]) for i in range(25)], hu=[auc(yho, Sho[:, i]) for i in range(25)],
              fa=[[accuracy(f[3], Sf[j][:, i]) for j, f in enumerate(folds)] for i in range(25)],
              fu=[[auc(f[3], Sf[j][:, i]) for j, f in enumerate(folds)] for i in range(25)],
              cl=[sum(brier(f[3], Sf[j][:, i]) for j, f in enumerate(folds)) / P["K"] for i in range(25)])
    kn["cv"] = [sum(fa) / P["K"] for fa in kn["fa"]]; kn["cu"] = [sum(fu) / P["K"] for fu in kn["fu"]]
    kn["se"] = [seq_sd(fa, cv) / math.sqrt(P["K"]) for fa, cv in zip(kn["fa"], kn["cv"])]
    kn["best"] = best_acc(kn["cv"], [True] * 25); kn["before"] = K_ODD.index(11)
    T["knn"] = kn
    # Choice between ridge and lasso for each model (lasso only if its tuned CV accuracy is higher by more
    # than the 1e-12 tie tolerance), then the CV ranking after tuning: higher accuracy first, ties kept in
    # the model order M1-M4 (insertion sort with the same tolerance).
    after = {}
    for m in ("lpm", "logit", "probit"):
        r, l = T[(m, "ridge")], T[(m, "lasso")]
        after[m] = l["cv"][l["best"]] if l["cv"][l["best"]] - r["cv"][r["best"]] > ACC_TIE else r["cv"][r["best"]]
    after["knn"] = kn["cv"][kn["best"]]
    ra = []
    for m in CLS_MODELS:
        pos = len(ra)
        while pos > 0 and after[m] - after[ra[pos - 1]] > ACC_TIE:
            pos -= 1
        ra.insert(pos, m)
    T["rank_after"] = ra
    T["rank_before"] = CB["rank_acc"]
    return T


# =====================================================================================
# 9. Run every computation (data only; no reference file has been opened yet)
# =====================================================================================
print("replication.py — computing from the data in", FOLDER)
DS = descriptives()
RB = regression_benchmark()
CB = classification_benchmark()
RT = regression_tuning(RB)
CT = classification_tuning(CB)
t_compute = time.time() - T0
print(f"Computation finished in {t_compute:.1f} s. Reading the page's reference files for comparison.\n")

# =====================================================================================
# 10. Compare with the page's reference files
# =====================================================================================
load = lambda name: json.load(open(path(name), encoding="utf-8"))
JD, JRB, JCB, JRT, JCT = (load(n) for n in ("descriptives.json", "benchmark_regression.json", "benchmark_classification.json", "tuning_regression.json", "tuning_classification.json"))

# 10a. Descriptive statistics
for task, D, J in (("regression", DS["regression"], JD["regression"]), ("classification", DS["classification"], JD["classification"])):
    sec = "Descriptives (" + ("Part 1" if task == "regression" else "Part 5") + ")"
    for v, s in D["summaries"].items():
        for stat in ("n", "mean", "median", "sd", "min", "max"):
            cmp(sec, f"{v} {stat}", s[stat], J["summaries"][v][stat])
    for (a, b), r in D["corr"].items():
        cmp(sec, f"correlation {a}, {b}", r, J["correlations"][a][b])
    if task == "regression":
        cmp_exact(sec, "key input (largest |r| with price)", D["key_input"], J["key_input"])
        for yv, c in D["years"].items():
            cmp(sec, f"rows in transaction year {yv}", c, J["transaction_year_counts"][str(yv)])
    else:
        for (v, c), s in D["by_class"].items():
            for stat in ("n", "mean", "median", "sd", "min", "max"):
                cmp(sec, f"{v} {stat}, class {c}", s[stat], J["by_class"][v][str(c)][stat])
        for c, n in D["counts"].items():
            cmp(sec, f"rows of class {c}", n, J["class_counts"][str(c)])
        cmp(sec, "majority-class share", D["majority"], J["majority_baseline"])

# 10b. Regression benchmark (Part 3)
sec = "Regression benchmark (Part 3)"
for m in REG_MODELS:
    r, j = RB["models"][m], JRB["models"][m]
    for key, jk in (("in_sample", "in_sample_rmse"), ("cv", "cv_rmse"), ("se", "cv_se"), ("holdout", "holdout_rmse")):
        cmp(sec, f"{m} {jk}", r[key], j[jk])
    cmp_list(sec, f"{m} fold RMSE", r["folds"], j["fold_rmse"])
    if "coefficients" in j:
        cmp_list(sec, f"{m} coefficient", r["fit"]["coef"], j["coefficients"])
    cmp_list(sec, f"{m} scaler mean", r["fit"]["mean"], j["scaler"]["mean"]); cmp_list(sec, f"{m} scaler SD", r["fit"]["sd"], j["scaler"]["sd"])
    if m == "spline":
        cmp_list(sec, "spline knot (raw meters)", r["fit"]["knots_raw"], j["knots_raw"]); cmp_list(sec, "spline knot (z)", r["fit"]["knots_z"], j["knots_z"])
    if m == "linear":
        cmp_list(sec, "linear raw-unit coefficient", r["fit"]["raw_coef"], j["raw_unit_coefficients"])
cmp_exact(sec, "strict-minimum degree", RB["strict"], JRB["selection"]["strict_min_degree"])
cmp_exact(sec, "one-SE degree (selected)", RB["one_se"], JRB["selection"]["one_se_degree"])
cmp(sec, "one-SE threshold", RB["threshold"], JRB["selection"]["one_se_threshold"])
cmp_exact(sec, "finalists", RB["finalists"], JRB["finalists"])
cmp_exact(sec, "ranking by CV RMSE", RB["ranking"], JRB["ranking_by_cv"])
cmp_exact(sec, "within one SE of the best", RB["close"], JRB["within_one_se_of_best"])

# 10c. Classification benchmark (Part 7)
sec = "Classification benchmark (Part 7)"
for m in CLS_MODELS:
    r, j = CB["models"][m], JCB["models"][m]
    for key, jk in (("in_acc", "in_sample_accuracy"), ("cv_acc", "cv_accuracy"), ("se", "cv_accuracy_se"), ("ho_acc", "holdout_accuracy"),
                    ("in_auc", "in_sample_auc"), ("cv_auc", "cv_auc"), ("ho_auc", "holdout_auc")):
        cmp(sec, f"{m} {jk}", r[key], j[jk])
    cmp_list(sec, f"{m} fold accuracy", r["fold_acc"], j["fold_accuracy"]); cmp_list(sec, f"{m} fold AUC", r["fold_auc"], j["fold_auc"])
    cmp_list(sec, f"{m} scaler mean", r["fit"]["F"]["mean"], j["scaler"]["mean"]); cmp_list(sec, f"{m} scaler SD", r["fit"]["F"]["sd"], j["scaler"]["sd"])
    if m != "knn":
        cmp_list(sec, f"{m} coefficient", r["fit"]["beta"], j["coefficients"])
    if m in ("logit", "probit"):
        cmp(sec, f"{m} log-likelihood", r["fit"]["loglik"], j["loglik"]); cmp_exact(sec, f"{m} converged (full and folds)", r["converged"], j["converged"])
    for q in ("TN", "FP", "FN", "TP", "sensitivity", "specificity"):            # holdout confusion matrix at 0.5
        cmp(sec, f"{m} holdout {q} (threshold 0.5)", r["confusion"][q], j["holdout_confusion_at_0_5"][q])
b, jb = CB["baseline"], JCB["baseline"]
cmp_exact(sec, "baseline majority class", b["majority"], jb["majority_class"]); cmp_exact(sec, "training counts (0, 1)", b["counts"], jb["training_counts_0_1"])
for key, jk in (("in_acc", "in_sample_accuracy"), ("cv_acc", "cv_accuracy"), ("ho_acc", "holdout_accuracy")):
    cmp(sec, f"baseline {jk}", b[key], jb[jk])
for k2, v in CB["oor"].items():
    cmp(sec, f"LPM scores out of [0, 1]: {k2}", v, JCB["lpm_out_of_range"][k2])
cmp_exact(sec, "selected by CV accuracy", CB["selected"], JCB["selected_by_cv_accuracy"])
cmp_exact(sec, "ranking by CV accuracy", CB["rank_acc"], JCB["ranking_by_cv_accuracy"]); cmp_exact(sec, "ranking by CV AUC", CB["rank_auc"], JCB["ranking_by_cv_auc"])

# 10d. Regression tuning (Part 4): summary table and every grid value
sec = "Regression tuning summary (Part 4)"
cmp_exact(sec, "selected polynomial degree", RT["degree"], JRT["selected_polynomial_degree"])
for r, j in zip(RT["rows"], JRT["summary"]):
    lab = f"{j['model']}: {j['tuned']}"
    cmp(sec, lab + " — tuned value", r["value"], j["tuned_value"])          # the exact grid index is checked below
    for key, jk in (("cvB", "cv_rmse_before"), ("cvA", "cv_rmse_after"), ("hoB", "holdout_rmse_before"), ("hoA", "holdout_rmse_after")):
        cmp(sec, f"{lab} — {jk}", r[key], j[jk])
    cmp_exact(sec, lab + " — improved on holdout", r["improved"], j["improved_on_holdout"])
cmp_exact(sec, "ranking by CV before", RT["rank_before"], JRT["ranking_by_cv_before"]); cmp_exact(sec, "ranking by CV after", RT["rank_after"], JRT["ranking_by_cv_after"])
cmp_exact(sec, "ranking changed", RT["rank_before"] != RT["rank_after"], JRT["ranking_changed"])
for grp, jg in (("poly", "polynomial"), ("linear", "linear")):
    for kind in ("ridge", "lasso"):
        t, j = RT[grp][kind], JRT[jg][kind]
        g = f"Regression tuning grid: {jg} {kind}"
        cmp_exact(sec, f"{jg} {kind} tuned λ grid index", t["best"], j["tuned_index"])
        for i in range(50):
            cmp(g, f"λ[{i}] in-sample RMSE", t["ins"][i], j["in_sample_rmse"][i]); cmp(g, f"λ[{i}] CV RMSE", t["cv"][i], j["cv_rmse"][i])
            cmp(g, f"λ[{i}] CV SE", t["se"][i], j["cv_se"][i]); cmp(g, f"λ[{i}] holdout RMSE", t["ho"][i], j["holdout_rmse_reported_only"][i])
            cmp(g, f"λ[{i}] intercept", t["b0"][i], j["intercept"][i]); cmp_list(g, f"λ[{i}] coefficient", list(t["coef"][i]), j["coefficients"][i])
            cmp_list(g, f"λ[{i}] fold RMSE", t["fold"][i], j["fold_rmse"][i])
for grp in ("spline", "knn"):
    t, j = RT[grp], JRT[grp]
    cmp_exact(sec, f"{grp} tuned value", t["values"][t["best"]], j["tuned_value"])
    g = f"Regression tuning grid: {grp}"
    cmp_list(g, "in-sample RMSE", t["ins"], j["in_sample_rmse"]); cmp_list(g, "CV RMSE", t["cv"], j["cv_rmse"]); cmp_list(g, "holdout RMSE", t["ho"], j["holdout_rmse_reported_only"])
    cmp_list(g, "CV SE", t["se"], j["cv_se"])
    for i, (fr, jf) in enumerate(zip(t["fold"], j["fold_rmse"])):
        cmp_list(g, f"{grp} value {t['values'][i]} fold RMSE", fr, jf)

# 10e. Classification tuning (Part 8): summary table and every grid value
sec = "Classification tuning summary (Part 8)"
jrows = JCT["summary"]
keys = [("lpm", "ridge"), ("lpm", "lasso"), ("logit", "ridge"), ("logit", "lasso"), ("probit", "ridge"), ("probit", "lasso"), "knn"]
for key, j in zip(keys, jrows):
    t = CT[key]; a = t["best"]; b0 = t["before"] if key == "knn" else 0
    lab = f"{j['model']}: {j['tuned']}"
    cmp(sec, lab + " — tuned value", K_ODD[a] if key == "knn" else LAMBDAS[a], j["tuned_value"])   # the exact grid index is checked below
    for (cb, ca), (jb2, ja) in (((t["cv"][b0], t["cv"][a]), ("cv_accuracy_before", "cv_accuracy_after")), ((t["cu"][b0], t["cu"][a]), ("cv_auc_before", "cv_auc_after")),
                                ((t["ho"][b0], t["ho"][a]), ("holdout_accuracy_before", "holdout_accuracy_after")), ((t["hu"][b0], t["hu"][a]), ("holdout_auc_before", "holdout_auc_after"))):
        cmp(sec, f"{lab} — {jb2}", cb, j[jb2]); cmp(sec, f"{lab} — {ja}", ca, j[ja])
    imp = ("No change (tuned value equals the Part 7 setting)" if a == b0 else "Yes" if t["ho"][a] > t["ho"][b0] else "No" if t["ho"][a] < t["ho"][b0] else "No change in accuracy")
    cmp_exact(sec, lab + " — holdout improved", imp, j["holdout_improved"])
cmp_exact(sec, "ranking by CV accuracy before", CT["rank_before"], JCT["ranking_by_cv_accuracy_before"])
cmp_exact(sec, "ranking by CV accuracy after", CT["rank_after"], JCT["ranking_by_cv_accuracy_after"])
cmp_exact(sec, "ranking changed", CT["rank_before"] != CT["rank_after"], JCT["ranking_changed"])
cmp_exact(sec, "all penalized fits converged", all(all(CT[k]["ok"]) for k in keys[:-1]), JCT["all_fits_converged"])
for model, kind in keys[:-1]:
    t, j = CT[(model, kind)], JCT[model][kind]
    g = f"Classification tuning grid: {model} {kind}"
    cmp_exact(sec, f"{model} {kind} tuned λ grid index", t["best"], j["tuned_index"])
    for i in range(50):
        cmp(g, f"λ[{i}] in-sample accuracy", t["ins"][i], j["in_sample_accuracy"][i]); cmp(g, f"λ[{i}] CV accuracy", t["cv"][i], j["cv_accuracy"][i])
        cmp(g, f"λ[{i}] CV AUC", t["cu"][i], j["cv_auc"][i]); cmp(g, f"λ[{i}] holdout accuracy", t["ho"][i], j["holdout_accuracy_reported_only"][i])
        cmp(g, f"λ[{i}] CV accuracy SE", t["se"][i], j["cv_accuracy_se"][i]); cmp(g, f"λ[{i}] in-sample AUC", t["inu"][i], j["in_sample_auc"][i])
        cmp_list(g, f"λ[{i}] fold accuracy", t["fa"][i], j["fold_accuracy"][i]); cmp_list(g, f"λ[{i}] fold AUC", t["fu"][i], j["fold_auc"][i])
        cmp(g, f"λ[{i}] holdout AUC", t["hu"][i], j["holdout_auc_reported_only"][i])
        cmp(g, f"λ[{i}] in-sample loss", t["inl"][i], j["in_sample_loss"][i]); cmp(g, f"λ[{i}] CV loss", t["cl"][i], j["cv_loss"][i])
        cmp(g, f"λ[{i}] intercept", t["coef"][i][0], j["intercept"][i]); cmp_list(g, f"λ[{i}] slope", list(t["coef"][i][1:]), j["coefficients"][i])
t, j = CT["knn"], JCT["knn"]
cmp_exact(sec, "KNN tuned k", K_ODD[t["best"]], j["tuned_value"])
g = "Classification tuning grid: knn"
cmp_list(g, "in-sample accuracy", t["ins"], j["in_sample_accuracy"]); cmp_list(g, "CV accuracy", t["cv"], j["cv_accuracy"]); cmp_list(g, "CV AUC", t["cu"], j["cv_auc"])
cmp_list(g, "holdout accuracy", t["ho"], j["holdout_accuracy_reported_only"]); cmp_list(g, "holdout AUC", t["hu"], j["holdout_auc_reported_only"])
cmp_list(g, "CV accuracy SE", t["se"], j["cv_accuracy_se"]); cmp_list(g, "in-sample AUC", t["inu"], j["in_sample_auc"])
cmp_list(g, "in-sample Brier loss", t["inl"], j["in_sample_brier"]); cmp_list(g, "CV Brier loss", t["cl"], j["cv_brier"])
for i in range(25):
    cmp_list(g, f"k = {K_ODD[i]} fold accuracy", t["fa"][i], j["fold_accuracy"][i]); cmp_list(g, f"k = {K_ODD[i]} fold AUC", t["fu"][i], j["fold_auc"][i])

# =====================================================================================
# 11. Report: every table row, summaries of the grids, every flag; full table to CSV
# =====================================================================================
df = pd.DataFrame(ROWS)
df.to_csv(path("replication_comparison_python.csv"), index=False)
def show(v, w):
    """Fixed-width cell: numbers to 10 significant digits, lists joined by ' > '."""
    if isinstance(v, str):
        t = v.replace("[", "").replace("]", "").replace("'", "").replace(", ", " > ") if v.startswith("[") else v
    else:
        t = "%.10g" % v
    return (t if len(t) <= w else t[:w - 1] + "…").rjust(w)


tables = df[~df["section"].str.startswith(("Regression tuning grid", "Classification tuning grid"))]
for sec_name, part in tables.groupby("section", sort=False):
    print("=" * 128); print(sec_name); print("=" * 128)
    print("%-62s %20s %20s %10s  %s" % ("quantity", "calculated", "page", "difference", "flag"))
    for r in part.itertuples():
        d = r.difference if isinstance(r.difference, str) else "%.2e" % r.difference
        print("%-62s %s %s %10s  %s" % (r.item[:62], show(r.calculated, 20), show(r.page, 20), d, r.flag))
    print()
grid = df[df["section"].str.startswith(("Regression tuning grid", "Classification tuning grid"))]
print("=" * 100); print("Tuning grids: every λ / knot / k value (full detail in the CSV)"); print("=" * 100)
summ = grid.groupby("section", sort=False).agg(values=("item", "size"), max_abs_difference=("difference", lambda s: s.abs().max()),
                                               max_rel_difference=("rel_difference", "max"), flagged=("flag", lambda s: (s == "FLAG").sum()))
print(summ.to_string()); print()
flags = df[df["flag"] == "FLAG"]
num = pd.to_numeric(df["rel_difference"], errors="coerce")
print("=" * 100)
print(f"Compared {len(df)} values ({(df['rule'] == 'exact').sum()} exact, {(df['rule'] == 'abs').sum()} expected zeros with |calc| <= {ATOL:g}, the rest within relative {RTOL:g}).")
print(f"Largest relative difference: {num.max():.2e}.  Flagged: {len(flags)}.")
for r in flags.itertuples():
    d = r.difference if isinstance(r.difference, str) else "%.2e" % r.difference
    num_or_text = lambda v: v if isinstance(v, str) else "%.10g" % v
    print("FLAG  %s | %s | calculated %s | page %s | difference %s" % (r.section, r.item, num_or_text(r.calculated), num_or_text(r.page), d))
print(f"Full comparison written to {path('replication_comparison_python.csv')}.  Total time {time.time() - T0:.1f} s.")
