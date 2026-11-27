"""Analyses de la 2e révision (trois relecteurs, novembre 2026). Aucun réentraînement.

  offline2 (CPU)  à partir des prédictions sauvegardées <run>/eval/preds_*.npz
      1. tableau complet par classe (n positifs, AUROC, AUPRC, F1, Se, Sp, VPP, ECE, Brier) ;
         MI sur LSAS ; macro sur 11 et sur les 10 classes communes aux trois bases ;
      2. sensibilité au mapping LSAS (codes listés / mapping complet / sans code ambigu /
         sans les en-têtes illisibles) ;
      3. gate : divergences (KL symétrique, Jensen-Shannon, L1), population (tous les ECG / ECG
         avec compte rendu non vide), règle (binomiale / comparaison de deux proportions avec
         l'échantillon de validation), environnement « moitié des comptes rendus absents »
         simulé hors ligne, lots de 200 ECG ;
      4. recalibration locale : seuils seuls vs Platt, tirage aléatoire / par patient / stratifié,
         minimum de positifs, seuils rétrécis vers MIMIC ; IC et part de l'écart à l'oracle ;
      5. bootstrap par patient de l'effet du texte, classe par classe ;
      6. stratégies de déploiement (toujours / jamais le texte, gate, oracle) pour chaque fusion ;
      7. raccourcis du texte : longueur, présence, phrases retirées, TF-IDF + régression logistique.
  shuffle (GPU)   comptes rendus permutés entre ECG (le lien ECG-rapport compte-t-il ?).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecgfusion.labels import LABELS, LSAS_SINUS_RHYTHM, LSAS_SNOMED_MAP, mask_strict  # noqa: E402
from ecgfusion.metrics import ece_score, fit_thresholds  # noqa: E402
from analyze_preds import (apply_platt, binary_metrics, fit_platt, label_mask,  # noqa: E402
                           oracle_threshold, pick_threshold)
from revision_analyses import (EPS, SETS, eval_labels, fast_auc, gate_rule, load_meta,  # noqa: E402
                               load_run, macro_auc, parse_caches, patient_ids, run_name, save)

MI = LABELS.index("MI")
COMMON10 = [c for c in range(len(LABELS)) if c != MI]


def _safe(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        import traceback
        print("  [ÉCHEC de la section]", type(e).__name__, e)
        traceback.print_exc(limit=4)


def _clip(p):
    return np.clip(p, EPS, 1 - EPS)


def div_skl(a, b):
    """KL symétrique = moitié de la somme des deux KL (divergence de Jeffreys / 2), moyenne sur les labels."""
    a, b = _clip(a), _clip(b)
    kl = a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    kl2 = b * np.log(b / a) + (1 - b) * np.log((1 - b) / (1 - a))
    return 0.5 * (kl + kl2).mean(1)


def div_js(a, b):
    a, b = _clip(a), _clip(b); m = (a + b) / 2

    def kl(x, y):
        return x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))
    return (0.5 * kl(a, m) + 0.5 * kl(b, m)).mean(1)


def div_l1(a, b):
    return np.abs(a - b).mean(1)


DIVS = {"skl": div_skl, "js": div_js, "l1": div_l1}


def masked_texts(cache_dir):
    meta = load_meta(cache_dir)
    return np.array([mask_strict(t) for t in meta["text"].astype(str)], dtype=object), meta


# ==========================================================================
# 1. Tableau par classe
# ==========================================================================
def per_class_table(runs, min_pos=10):
    rows = []
    for r in runs:
        preds, calib = load_run(r)
        for (s, sc), v in preds.items():
            if s == "mimic_val" or sc not in ("full", "no_text"):
                continue
            y, p = v["y"], v["prob"]
            ok = label_mask(s)
            th = pick_threshold(calib, sc)
            for c, lab in enumerate(LABELS):
                npos = int(y[:, c].sum())
                if npos < min_pos or npos > len(y) - min_pos:
                    continue
                from sklearn.metrics import average_precision_score
                se, sp, ppv, f1 = binary_metrics(y[:, c], p[:, c], th[c])
                rows.append({"run": run_name(r), "eval_set": s, "scenario": sc, "label": lab,
                             "in_main_metrics": bool(ok[c]), "n": len(y), "n_pos": npos,
                             "prevalence": npos / len(y), "auroc": fast_auc(y[:, c], p[:, c]),
                             "auprc": average_precision_score(y[:, c], p[:, c]),
                             "f1": f1, "sensitivity": se, "specificity": sp, "ppv": ppv,
                             "threshold": th[c], "ece": ece_score(y[:, c], p[:, c]),
                             "brier": float(np.mean((p[:, c] - y[:, c]) ** 2))})
        print(f"  par classe : {run_name(r)} ok")
    df = pd.DataFrame(rows)
    num = ["n", "n_pos", "prevalence", "auroc", "auprc", "f1", "sensitivity", "specificity", "ppv", "ece", "brier"]
    g = df.groupby(["eval_set", "scenario", "label", "in_main_metrics"], sort=False)[num]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    summ["n_seeds"] = g.size().values
    return df, summ


def macro_variants(runs, min_pos=10):
    rows = []
    for r in runs:
        preds, _ = load_run(r)
        for (s, sc), v in preds.items():
            if s == "mimic_val":
                continue
            y, p = v["y"], v["prob"]
            ok = label_mask(s)
            all_ok = np.ones(len(LABELS), bool)
            l11 = eval_labels(y, ok, min_pos)
            l10 = [c for c in l11 if c != MI]
            lmi = eval_labels(y, all_ok, min_pos)  # MI compris sur LSAS
            rows.append({"run": run_name(r), "eval_set": s, "scenario": sc,
                         "macro_main": macro_auc(y, p, ok, labs=l11), "n_labels_main": len(l11),
                         "macro_10_common": macro_auc(y, p, ok, labs=l10),
                         "macro_all_available": macro_auc(y, p, all_ok, labs=lmi), "n_labels_all": len(lmi),
                         "mi_auroc": fast_auc(y[:, MI], p[:, MI]) if MI in lmi else np.nan,
                         "mi_n_pos": int(y[:, MI].sum())})
    return pd.DataFrame(rows)


# ==========================================================================
# 2. Mapping LSAS
# ==========================================================================
def lsas_mapping(runs, lsas_cache, codes_csv, min_pos=10):
    from lsas_code_check import AMBIGUOUS_LBBB, OFFICIAL
    codes = pd.read_csv(codes_csv, dtype=str, keep_default_na=False)
    cmap = {s: [c for c in v.split(",") if c] for s, v in zip(codes["stem"], codes["codes"])}
    meta = load_meta(lsas_cache)
    stems = meta["record_id"].str.replace("lsas_", "", regex=False).to_numpy()
    listed = {c: l for c, l in LSAS_SNOMED_MAP.items() if c in OFFICIAL}

    def lab(cs, mapping):
        y = np.zeros(len(LABELS), int)
        for c in cs:
            if c in mapping:
                y[LABELS.index(mapping[c])] = 1
        if cs and all(c == LSAS_SINUS_RHYTHM for c in cs):
            y[LABELS.index("NORM")] = 1
        return y

    rows = []
    ok = label_mask("lsas_external")
    for r in runs:
        preds, _ = load_run(r)
        for sc in ("no_text", "signal_only"):
            if ("lsas_external", sc) not in preds:
                continue
            v = preds[("lsas_external", sc)]
            st = stems[v["index"]]; p = v["prob"]; y_main = v["y"]
            readable = np.array([s in cmap and len(cmap[s]) > 0 for s in st])
            ambiguous = np.array([AMBIGUOUS_LBBB in cmap.get(s, []) for s in st])
            y_listed = np.stack([lab(cmap[s], listed) if rd else y_main[i] for i, (s, rd) in enumerate(zip(st, readable))])
            variants = {"main (full mapping)": (y_main, np.ones(len(st), bool)),
                        "listed codes only": (y_listed, np.ones(len(st), bool)),
                        "full, without ambiguous 164909002": (y_main, ~ambiguous),
                        "full, readable headers only": (y_main, readable)}
            for name, (y, keep) in variants.items():
                yy, pp = y[keep], p[keep]
                labs = eval_labels(yy, ok, min_pos)
                row = {"run": run_name(r), "scenario": sc, "variant": name, "n": int(keep.sum()),
                       "macro_auroc": macro_auc(yy, pp, ok, labs=labs)}
                for c in labs:
                    row[f"auroc_{LABELS[c]}"] = fast_auc(yy[:, c], pp[:, c])
                    row[f"prev_{LABELS[c]}"] = yy[:, c].mean()
                rows.append(row)
    return pd.DataFrame(rows)


# ==========================================================================
# 3. Gate : divergences, population, règle, absence simulée
# ==========================================================================
def two_prop_rule(k, n, k_ref, n_ref, alpha=0.01, ratio=1.5):
    """Taux cible > taux de référence (validation MIMIC), test exact de Fisher unilatéral,
    marge appliquée au taux de référence observé."""
    p = stats.fisher_exact([[k, n - k], [k_ref, n_ref - k_ref]], alternative="greater")[1]
    return (p < alpha) and (k / n > ratio * k_ref / n_ref), p


def gate_variants(runs, texts, n_batch=200, n_rep=300, seed=0, min_pos=10):
    """texts : {'mimic': masked texts array (index cache), 'ptbxl': ...}."""
    rng = np.random.default_rng(seed)
    rows, batch_rows = [], []
    for r in runs:
        preds, _ = load_run(r)
        if ("mimic_val", "full") not in preds:
            continue
        vf, vn = preds[("mimic_val", "full")], preds[("mimic_val", "no_text")]
        ref_has = np.array([len(t.strip()) > 0 for t in texts["mimic"][vf["index"]]])
        for s in ("mimic_internal", "ptbxl_external"):
            if (s, "full") not in preds:
                continue
            F, N = preds[(s, "full")], preds[(s, "no_text")]
            has = np.array([len(t.strip()) > 0 for t in texts[SETS[s]][F["index"]]])
            y = F["y"]; ok = label_mask(s); labs = eval_labels(y, ok, min_pos)
            # environnement simulé : la moitié des comptes rendus présents est retirée
            # (sans texte, la prédiction « complète » est exactement la prédiction sans texte)
            drop = has & (np.random.default_rng(7).random(len(has)) < 0.5)
            envs = {"original": (F["prob"], has),
                    "half reports missing": (np.where(drop[:, None], N["prob"], F["prob"]), has & ~drop)}
            for env, (pf, h) in envs.items():
                a_full = macro_auc(y, pf, ok, labs=labs); a_nt = macro_auc(y, N["prob"], ok, labs=labs)
                for dname, dfun in DIVS.items():
                    d_ref_all = dfun(vf["prob"], vn["prob"]); d = dfun(pf, N["prob"])
                    for pop in ("all ECGs", "non-empty reports"):
                        d_ref = d_ref_all[ref_has] if pop != "all ECGs" else d_ref_all
                        dd = d[h] if pop != "all ECGs" else d
                        for q in (90, 95):
                            tau = float(np.percentile(d_ref, q)); exp = 1 - q / 100
                            k, n = int((dd > tau).sum()), len(dd)
                            k_ref, n_ref = int((d_ref > tau).sum()), len(d_ref)
                            dec_b, p_b = gate_rule(k, n, exp)
                            dec_f, p_f = two_prop_rule(k, n, k_ref, n_ref)
                            rows.append({"run": run_name(r), "eval_set": s, "environment": env,
                                         "divergence": dname, "population": pop, "q": q, "tau": tau,
                                         "n": n, "rate": k / n, "expected": exp, "ref_rate": k_ref / n_ref,
                                         "p_binomial": float(p_b), "drop_binomial": bool(dec_b),
                                         "p_two_sample": float(p_f), "drop_two_sample": bool(dec_f),
                                         "auroc_full": a_full, "auroc_no_text": a_nt,
                                         "delta_text": a_full - a_nt})
                            # lots de n_batch ECG (taux de détection) pour KL et JS
                            if dname in ("skl", "js") and n >= 4 * n_batch:
                                kk = np.array([(dd[rng.choice(n, n_batch, replace=False)] > tau).sum()
                                               for _ in range(n_rep)])
                                dec, _ = gate_rule(kk, np.full(n_rep, n_batch), exp)
                                batch_rows.append({"run": run_name(r), "eval_set": s, "environment": env,
                                                   "divergence": dname, "population": pop, "q": q,
                                                   "batch": n_batch, "drop_rate": float(np.mean(dec))})
        print(f"  gate (variantes) : {run_name(r)} ok", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(batch_rows)


# ==========================================================================
# 4. Recalibration locale
# ==========================================================================
def _sample(kind, n, y, pid, rng, min_per_label=3, labs=()):
    N = len(y)
    if kind == "random ECGs":
        cal = rng.choice(N, n, replace=False)
        test = np.setdiff1d(np.arange(N), cal)
    elif kind == "patient-disjoint":
        up, inv = np.unique(pid, return_inverse=True)
        order = rng.permutation(len(up)); chosen, tot = [], 0
        counts = np.bincount(inv)
        for u in order:
            if tot >= n:
                break
            chosen.append(u); tot += counts[u]
        m = np.isin(inv, chosen)
        cal, test = np.where(m)[0], np.where(~m)[0]
    elif kind == "stratified":
        # au moins min_per_label positifs par classe (si possible), puis complément aléatoire
        sel = set()
        for c in labs:
            pos = np.where(y[:, c] == 1)[0]
            have = sum(y[i, c] for i in sel)
            if have < min_per_label and len(pos):
                sel.update(rng.choice(pos, min(min_per_label - have, len(pos)), replace=False).tolist())
        rest = np.setdiff1d(np.arange(N), list(sel))
        sel = np.array(sorted(sel) + rng.choice(rest, max(n - len(sel), 0), replace=False).tolist())
        cal = sel; test = np.setdiff1d(np.arange(N), cal)
    # protocole de l'article (« random ECGs ») : tirage par ECG ; autres variantes : les ECG des
    # patients du lot local sont retirés du test
    if kind != "random ECGs":
        test = test[~np.isin(pid[test], np.unique(pid[cal]))]
    return cal, test


def recalibration_variants(runs, metas, sizes=(100, 200, 500), repeats=20, seed=0, min_pos=10):
    from sklearn.linear_model import LogisticRegression
    rows = []
    for r in runs:
        preds, calib = load_run(r)
        for s in ("ptbxl_external", "lsas_external"):
            sc = "no_text"
            if (s, sc) not in preds:
                continue
            v = preds[(s, sc)]; y, p = v["y"], v["prob"]
            ok = label_mask(s); labs = eval_labels(y, ok, min_pos)
            pid = patient_ids(metas[SETS[s]], v["index"])
            th_m = pick_threshold(calib, sc)
            ab_m = fit_platt(preds[("mimic_val", sc)]["y"], preds[("mimic_val", sc)]["prob"])
            rng = np.random.default_rng(seed)
            for n in sizes:
                for kind in ("random ECGs", "patient-disjoint", "stratified"):
                    for rep in range(repeats):
                        cal, test = _sample(kind, n, y, pid, rng, labs=labs)
                        yc, pc, yt, pt = y[cal], p[cal], y[test], p[test]
                        npos = yc.sum(0)
                        th_loc = fit_thresholds(yc.astype(float), pc, ok)
                        th_loc = np.where(npos > 0, th_loc, th_m)
                        th_min3 = np.where(npos >= 3, th_loc, th_m)
                        lg = lambda x: np.log(_clip(x) / (1 - _clip(x)))  # noqa: E731
                        w = npos / (npos + 10.0)
                        th_shr = 1 / (1 + np.exp(-(w * lg(th_loc) + (1 - w) * lg(th_m))))
                        ab_loc = fit_platt(yc, pc); ab_loc[npos == 0] = ab_m[npos == 0]
                        ab_reg = ab_m.copy()
                        for c in labs:
                            if 0 < npos[c] < len(cal):
                                m = LogisticRegression(C=1.0, max_iter=1000).fit(lg(pc[:, c])[:, None], yc[:, c])
                                ab_reg[c] = (m.coef_[0, 0], m.intercept_[0])
                        f1 = lambda th: np.mean([binary_metrics(yt[:, c], pt[:, c], th[c])[3] for c in labs])  # noqa: E731
                        ece = lambda q: np.mean([ece_score(yt[:, c], q[:, c]) for c in labs])  # noqa: E731
                        rows.append({"run": run_name(r), "eval_set": s, "n_local": n, "sampling": kind, "rep": rep,
                                     "n_cal": len(cal), "n_test": len(test),
                                     "labels_lt3_pos": int(sum(npos[c] < 3 for c in labs)),
                                     "f1_mimic_thresholds": f1(th_m), "f1_local_thresholds": f1(th_loc),
                                     "f1_local_min3": f1(th_min3), "f1_shrunk": f1(th_shr),
                                     "f1_oracle_test": np.mean([binary_metrics(yt[:, c], pt[:, c],
                                                                oracle_threshold(yt[:, c], pt[:, c]))[3] for c in labs]),
                                     "ece_raw": ece(pt), "ece_platt_mimic": ece(apply_platt(pt, ab_m)),
                                     "ece_platt_local": ece(apply_platt(pt, ab_loc)),
                                     "ece_platt_local_reg": ece(apply_platt(pt, ab_reg))})
            print(f"  recalibration (variantes) : {run_name(r)} {s} ok", flush=True)
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c.startswith(("f1_", "ece_", "labels_", "n_cal", "n_test"))]
    g = df.groupby(["eval_set", "n_local", "sampling"])
    summ = g[num].mean()
    for c in [c for c in num if c.startswith(("f1_", "ece_"))]:
        summ[c + "_lo"] = g[c].quantile(0.025); summ[c + "_hi"] = g[c].quantile(0.975)
    summ = summ.reset_index()
    summ["gap_recovered"] = ((summ["f1_local_thresholds"] - summ["f1_mimic_thresholds"])
                             / (summ["f1_oracle_test"] - summ["f1_mimic_thresholds"]))
    return df, summ


# ==========================================================================
# 5. Bootstrap par patient, classe par classe
# ==========================================================================
def per_label_bootstrap(runs, metas, n_boot=1000, seed=0, min_pos=10,
                        pairs=(("ptbxl_external", "full", "no_text"), ("mimic_internal", "full", "no_text"),
                               ("ptbxl_external", "leadI_signal_only", "no_text"),
                               ("ptbxl_external", "leadI_no_text", "no_text"),
                               ("mimic_internal", "leadI_signal_only", "no_text"))):
    rng = np.random.default_rng(seed)
    loaded = [load_run(r)[0] for r in runs]
    rows = []
    for s, a, b in pairs:
        if not all((s, a) in p and (s, b) in p for p in loaded):
            continue
        y = loaded[0][(s, a)]["y"]; ok = label_mask(s); labs = eval_labels(y, ok, min_pos)
        pid = patient_ids(metas[SETS[s]], loaded[0][(s, a)]["index"])
        codes, inv = np.unique(pid, return_inverse=True)
        members = pd.Series(np.arange(len(pid))).groupby(inv).apply(np.array).values
        PA = [p[(s, a)]["prob"] for p in loaded]; PB = [p[(s, b)]["prob"] for p in loaded]
        point = {c: [fast_auc(y[:, c], A[:, c]) - fast_auc(y[:, c], B[:, c]) for A, B in zip(PA, PB)] for c in labs}
        boot = {c: [] for c in labs}
        for _ in range(n_boot):
            idx = np.concatenate(members[rng.integers(0, len(codes), len(codes))])
            yy = y[idx]
            for c in labs:
                if 0 < yy[:, c].sum() < len(idx):
                    boot[c].append(np.mean([fast_auc(yy[:, c], A[idx, c]) - fast_auc(yy[:, c], B[idx, c])
                                            for A, B in zip(PA, PB)]))
        for c in labs:
            lo, hi = np.percentile(boot[c], [2.5, 97.5])
            rows.append({"eval_set": s, "A": a, "B": b, "label": LABELS[c], "n_pos": int(y[:, c].sum()),
                         "delta_mean": float(np.mean(point[c])),
                         "delta_sd_seeds": float(np.std(point[c], ddof=1)) if len(point[c]) > 1 else np.nan,
                         "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
        print(f"  bootstrap par classe {s} {a}-{b} ok", flush=True)
    return pd.DataFrame(rows)


# ==========================================================================
# 6. Stratégies de déploiement
# ==========================================================================
def deployment(groups, metas, min_pos=10, n_local=200, repeats=20, seed=0):
    rows = []
    for gname, runs in groups.items():
        for r in runs:
            preds, calib = load_run(r)
            ref = ("mimic_val", "full") in preds and ("mimic_val", "no_text") in preds
            for s in ("mimic_internal", "ptbxl_external", "lsas_external"):
                y_ = None
                strat = {}
                if (s, "full") in preds and (s, "no_text") in preds:
                    F, N = preds[(s, "full")], preds[(s, "no_text")]
                    y_ = F["y"]
                    strat["always text"] = (F["prob"], "full")
                    strat["never text"] = (N["prob"], "no_text")
                    if ref:
                        d_ref = div_skl(preds[("mimic_val", "full")]["prob"], preds[("mimic_val", "no_text")]["prob"])
                        tau = np.percentile(d_ref, 90)
                        d = div_skl(F["prob"], N["prob"]); k = int((d > tau).sum())
                        drop, _ = gate_rule(k, len(d), 0.10)
                        no_text_at_site = np.allclose(F["prob"], N["prob"])
                        strat["site gate (q90)"] = ((N["prob"], "no_text") if (drop and not no_text_at_site)
                                                    else (F["prob"], "full"))
                if (s, "signal_only") in preds:
                    y_ = preds[(s, "signal_only")]["y"] if y_ is None else y_
                    strat["signal only"] = (preds[(s, "signal_only")]["prob"], "signal_only")
                if y_ is None:
                    continue
                ok = label_mask(s); labs = eval_labels(y_, ok, min_pos)
                pid = patient_ids(metas[SETS[s]], preds[(s, next(iter(strat.values()))[1])]["index"])
                res = {}
                for name, (p, sc) in strat.items():
                    th = pick_threshold(calib, sc)
                    f1m = np.mean([binary_metrics(y_[:, c], p[:, c], th[c])[3] for c in labs])
                    f1l = []
                    if s != "mimic_internal":
                        rng = np.random.default_rng(seed)
                        for _ in range(repeats):
                            cal, test = _sample("random ECGs", n_local, y_, pid, rng)
                            thl = fit_thresholds(y_[cal].astype(float), p[cal], ok)
                            thl = np.where(y_[cal].sum(0) > 0, thl, th)
                            f1l.append(np.mean([binary_metrics(y_[test, c], p[test, c], thl[c])[3] for c in labs]))
                    res[name] = {"auroc": macro_auc(y_, p, ok, labs=labs), "f1_mimic": f1m,
                                 "f1_local200": float(np.mean(f1l)) if f1l else np.nan}
                if "always text" in res:
                    best = max(("always text", "never text"), key=lambda k: res[k]["auroc"])
                    res["oracle site choice"] = dict(res[best])
                for name, m in res.items():
                    rows.append({"fusion": gname, "run": run_name(r), "eval_set": s, "strategy": name, **m})
        print(f"  déploiement : {gname} ok", flush=True)
    df = pd.DataFrame(rows)
    g = df.groupby(["fusion", "eval_set", "strategy"], sort=False)[["auroc", "f1_mimic", "f1_local200"]]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    summ["n_seeds"] = g.size().values
    return df, summ


# ==========================================================================
# 7. Raccourcis du texte
# ==========================================================================
def _struct(orig, masked):
    def ns(t):
        return len([x for x in re.split(r"(?<=[.;])\s+|\n|,\s+", t) if x.strip()])
    X = np.array([[len(m.strip()) > 0, len(m), len(m.split()), ns(m),
                   ns(o) - ns(m), len(o.split()) - len(m.split()), len(o.strip()) > 0]
                  for o, m in zip(orig, masked)], float)
    return X


STRUCT_NAMES = ["text_present", "chars", "words", "segments", "segments_removed", "words_removed", "report_present"]


def text_shortcuts(caches, min_pos=10, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def load(name):
        d = Path(caches[name]); meta = load_meta(d)
        y = np.load(d / "labels.npy").astype(int)
        valid = meta["valid"].astype(str).str.lower().eq("true").to_numpy()
        orig = meta["text"].astype(str).to_numpy()
        masked = np.array([mask_strict(t) for t in orig], dtype=object)
        return meta, y, valid, orig, masked

    mm, my, mv, mo, mk = load("mimic")
    tr = mv & (mm["split"].to_numpy() == "train"); te = mv & (mm["split"].to_numpy() == "test")
    sets = {"mimic_internal": (my[te], mo[te], mk[te])}
    if "ptbxl" in caches:
        pm, py, pv, po, pk = load("ptbxl")
        sets["ptbxl_external"] = (py[pv], po[pv], pk[pv])
    rows = []
    # part des comptes rendus vides après masquage
    for s, (y, o, k) in sets.items():
        rows.append({"eval_set": s, "model": "share empty after strict masking",
                     "value": float(np.mean([len(t.strip()) == 0 for t in k])),
                     "share_empty_before": float(np.mean([len(t.strip()) == 0 for t in o]))})
    Xtr = _struct(mo[tr], mk[tr]); sc = StandardScaler().fit(Xtr)
    feats = {"presence of masked text": [0], "length of masked text": [1, 2, 3],
             "sentences removed by masking": [4, 5], "all structural cues": list(range(len(STRUCT_NAMES)))}
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000, sublinear_tf=True).fit(mk[tr])
    Ttr = tf.transform(mk[tr])
    for fname, cols in list(feats.items()) + [("TF-IDF of masked text", None)]:
        models = []
        for c in range(len(LABELS)):
            yc = my[tr][:, c]
            if yc.sum() < min_pos:
                models.append(None); continue
            Xc = Ttr if cols is None else sc.transform(Xtr)[:, cols]
            models.append(LogisticRegression(C=1.0 if cols is None else 1e3, max_iter=2000,
                                             class_weight="balanced").fit(Xc, yc))
        for s, (y, o, k) in sets.items():
            X = tf.transform(k) if cols is None else sc.transform(_struct(o, k))[:, cols]
            p = np.zeros(y.shape)
            for c, m in enumerate(models):
                if m is not None:
                    p[:, c] = m.predict_proba(X)[:, 1]
            ok = label_mask(s) & np.array([m is not None for m in models])
            labs = eval_labels(y, ok, min_pos)
            row = {"eval_set": s, "model": fname, "value": macro_auc(y, p, ok, labs=labs)}
            for c in labs:
                row[f"auroc_{LABELS[c]}"] = fast_auc(y[:, c], p[:, c])
            rows.append(row)
        print(f"  raccourcis : {fname} ok", flush=True)
    return pd.DataFrame(rows)


# ==========================================================================
def cmd_offline2(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    caches = parse_caches(a.cache)
    metas = {k: load_meta(v) for k, v in caches.items()}
    final = [r for r in a.final if (Path(r) / "eval").exists()]
    dropout = [r for r in a.runs if (Path(r) / "eval").exists()]
    groups = {"label queries (final)": final}
    for g in a.group or []:
        name, rs = g.split("=", 1)
        rs = [x for x in rs.split(",") if x and (Path(x) / "eval").exists()]
        if rs:
            groups[name] = rs
    print(f"[offline2] final={len(final)} dropout={len(dropout)} groupes={ {k: len(v) for k, v in groups.items()} }")
    sec = set(a.sections or ["1", "2", "3", "4", "5", "6", "7", "8"])

    if "1" in sec:
        def s1():
            print("\n[1] tableau par classe")
            allruns = list(dict.fromkeys(final + [r for v in groups.values() for r in v]))
            d, sm = per_class_table(final)
            save(d, out / "per_class_all_seeds.csv"); save(sm, out / "per_class_table.csv")
            save(macro_variants(allruns), out / "macro_variants.csv")
        _safe(s1)
    if "2" in sec and a.lsas_codes:
        def s2():
            print("\n[2] mapping LSAS")
            save(lsas_mapping(final + groups.get("signal only", []), caches["lsas"], a.lsas_codes),
                 out / "lsas_mapping_sensitivity.csv")
        _safe(s2)
    if "3" in sec:
        def s3():
            print("\n[3] gate : variantes")
            texts = {k: masked_texts(caches[k])[0] for k in ("mimic", "ptbxl") if k in caches}
            allr = list(dict.fromkeys(dropout + [r for k, v in groups.items() if k != "signal only" for r in v]))
            g, b = gate_variants(allr, texts)
            save(g, out / "gate_variants.csv"); save(b, out / "gate_variants_batches.csv")
        _safe(s3)
    if "4" in sec:
        def s4():
            print("\n[4] recalibration : variantes")
            d, sm = recalibration_variants(final, metas)
            save(d, out / "recalibration_variants_all.csv"); save(sm, out / "recalibration_variants.csv")
        _safe(s4)
    if "5" in sec:
        def s5():
            print("\n[5] bootstrap par patient, par classe")
            save(per_label_bootstrap(final, metas, n_boot=a.n_boot), out / "bootstrap_per_label.csv")
        _safe(s5)
    if "6" in sec:
        def s6():
            print("\n[6] stratégies de déploiement")
            d, sm = deployment(groups, metas)
            save(d, out / "deployment_all.csv"); save(sm, out / "deployment_strategies.csv")
        _safe(s6)
    if "7" in sec:
        def s7():
            print("\n[7] raccourcis du texte")
            save(text_shortcuts(caches), out / "text_shortcuts.csv")
        _safe(s7)
    if "8" in sec:
        def s8():
            print("\n[8] bootstrap par patient (macro) : 5 graines, dérivations sans mesures")
            from revision_analyses import patient_bootstrap
            pairs = [(s_, "full", "no_text") for s_ in ("ptbxl_external", "mimic_internal")]
            pairs += [(s_, "no_text", sc) for s_ in ("ptbxl_external", "lsas_external", "mimic_internal")
                      for sc in ("leadI_signal_only", "limb6_signal_only", "leadsI+II_signal_only",
                                 "leadI_no_text", "limb6_no_text", "signal_only")]
            gr = {"final": final}
            for k in ("late fusion", "concatenation"):
                if k in groups:
                    gr[k] = groups[k]
            save(patient_bootstrap(gr, metas, pairs, n_boot=a.n_boot), out / "bootstrap_macro_5seeds.csv")
        _safe(s8)
    print(f"\n[offline2] terminé -> {out}")


# ==========================================================================
# GPU : comptes rendus permutés
# ==========================================================================
def cmd_shuffle(a):
    import torch
    import yaml
    from ecgfusion import metrics as M
    from ecgfusion.data.dataset import SCENARIOS, ECGMultimodalDataset, FeatureNormalizer
    from ecgfusion.engine import apply_overrides, build_model, build_tokenizer, make_loader, predict
    from evaluate import pick_calibration

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    caches = parse_caches(a.cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for r in a.runs:
        r = Path(r)
        cfg = yaml.safe_load(open(r / "config.yaml"))
        ov = [f"data.eval_sets.{s}.cache={caches[k]}" for s, k in SETS.items()
              if k in caches and s in cfg["data"]["eval_sets"]]
        cfg = apply_overrides(cfg, ov); cfg["train"]["num_workers"] = a.workers
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(r / "best.pt", map_location=device, weights_only=True)); model.eval()
        tok = build_tokenizer(cfg); fn = FeatureNormalizer.load(r / "feature_norm.json")
        calib = json.load(open(r / "calibration.json")); sn = cfg["data"].get("signal_norm", "lead")
        for s in ("mimic_internal", "ptbxl_external"):
            spec = cfg["data"]["eval_sets"][s]
            res = {}
            for kind in ("original", "shuffled", "no_text"):
                scen = "no_text" if kind == "no_text" else "full"
                ds = ECGMultimodalDataset(spec["cache"], spec["split"], fn, text_policy=cfg["data"]["text_policy"],
                                          scenario=SCENARIOS[scen], signal_norm=sn,
                                          drop_features=list(cfg["data"].get("drop_features") or []))
                if kind == "shuffled":  # permutation des comptes rendus entre les ECG évalués
                    t = ds.texts.copy(); perm = np.random.default_rng(0).permutation(ds.idx)
                    t[ds.idx] = ds.texts[perm]; ds.texts = t
                pr = predict(model, make_loader(ds, tok, cfg, shuffle=False), device)
                cal = pick_calibration(calib, SCENARIOS[scen])
                res[kind] = (M.sigmoid(pr["logits"] / np.array(cal["temperature"])), pr["labels"])
            y = res["original"][1]; ok = label_mask(s); labs = eval_labels(y, ok)
            row = {"run": r.name, "eval_set": s}
            for kind, (p, _) in res.items():
                row[f"auroc_{kind}"] = macro_auc(y, p, ok, labs=labs)
            rows.append(row)
            print(f"  {r.name} {s} : {row}", flush=True)
    save(pd.DataFrame(rows), out / "text_shuffled.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline2")
    o.add_argument("--runs", nargs="+", required=True, help="tous les runs entraînés avec abandon de modalité")
    o.add_argument("--final", nargs="+", required=True)
    o.add_argument("--group", nargs="*", default=None, help="nom=run1,run2 (autres fusions)")
    o.add_argument("--cache", nargs="+", required=True)
    o.add_argument("--lsas_codes", default=None)
    o.add_argument("--n_boot", type=int, default=1000)
    o.add_argument("--sections", nargs="*", default=None)
    o.add_argument("--out", required=True)
    s = sub.add_parser("shuffle")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--cache", nargs="+", required=True)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"offline2": cmd_offline2, "shuffle": cmd_shuffle}[a.cmd](a)


if __name__ == "__main__":
    main()
