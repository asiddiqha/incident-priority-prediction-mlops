"""Statistical toolkit used across the notebooks: descriptives, tests, effect sizes, intervals.

Every test returns a tidy dict/DataFrame so results can be logged, tabled and corrected
for multiple comparisons (Benjamini-Hochberg) in one place.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar as _mcnemar
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


# ---------------------------------------------------------------- descriptives
def describe(df, cols):
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        q1, q3 = x.quantile([0.25, 0.75])
        rows.append({"feature": c, "n": int(x.notna().sum()), "missing_%": round(100 * x.isna().mean(), 2),
                     "mean": x.mean(), "median": x.median(), "std": x.std(), "min": x.min(),
                     "q1": q1, "q3": q3, "iqr": q3 - q1, "max": x.max(),
                     "skew": x.skew(), "kurtosis": x.kurt(),
                     "cv": x.std() / x.mean() if x.mean() else np.nan})
    return pd.DataFrame(rows).set_index("feature").round(3)


def normality(x, max_n=5000, seed=42):
    """Shapiro-Wilk (on a sample, it is over-powered for huge n), D'Agostino K^2 and Anderson-Darling."""
    x = pd.Series(x).dropna().astype(float)
    sample = x.sample(min(max_n, len(x)), random_state=seed)
    sw = stats.shapiro(sample)
    k2 = stats.normaltest(x)
    ad = stats.anderson(x, dist="norm")
    return {"n": len(x), "shapiro_W": round(sw.statistic, 4), "shapiro_p": sw.pvalue,
            "dagostino_K2": round(k2.statistic, 2), "dagostino_p": k2.pvalue,
            "anderson_A2": round(ad.statistic, 2), "anderson_crit_5%": ad.critical_values[2],
            "normal_at_5%": bool(sw.pvalue > 0.05 and k2.pvalue > 0.05)}


def wilson_ci(k, n, alpha=0.05):
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


# ---------------------------------------------------------------- categorical vs target
def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, k = table.shape
    # Bias-corrected Cramer's V (Bergsma 2013)
    phi2 = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(min(kc - 1, rc - 1), 1e-9)))


def categorical_association(df, cat_cols, target, min_count=1):
    rows = []
    for c in cat_cols:
        table = pd.crosstab(df[c].fillna("Unknown"), df[target])
        table = table[table.sum(axis=1) >= min_count]
        chi2, p, dof, expected = stats.chi2_contingency(table)
        row = {"feature": c, "levels": table.shape[0], "chi2": round(chi2, 1), "dof": dof, "p_value": p,
               "cramers_v": round(cramers_v(table), 4),
               "cells_expected_lt5_%": round(100 * (expected < 5).mean(), 1)}
        rows.append(row)
    out = pd.DataFrame(rows).set_index("feature")
    out["p_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    out["significant_bh_5%"] = out["p_bh"] < 0.05
    return out.sort_values("cramers_v", ascending=False)


def fisher_2x2(df, flag_col, target):
    """Fisher exact test + odds ratio for a binary flag, exact even when cells are sparse."""
    t = pd.crosstab(df[flag_col], df[target]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    odds, p = stats.fisher_exact(t.values)
    return {"feature": flag_col, "odds_ratio": round(float(odds), 3), "p_value": p,
            "rate_flag0": t.loc[0, 1] / t.loc[0].sum(), "rate_flag1": t.loc[1, 1] / max(t.loc[1].sum(), 1)}


# ---------------------------------------------------------------- numeric vs target
def numeric_vs_binary(df, num_cols, target):
    """Mann-Whitney U (+ rank-biserial effect), Welch t, KS and point-biserial correlation."""
    rows = []
    for c in num_cols:
        x = pd.to_numeric(df[c], errors="coerce")
        a, b = x[df[target] == 1].dropna(), x[df[target] == 0].dropna()
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        rank_biserial = 1 - 2 * mw.statistic / (len(a) * len(b))
        welch = stats.ttest_ind(a, b, equal_var=False)
        ks = stats.ks_2samp(a, b)
        valid = x.notna()
        pb = stats.pointbiserialr(df.loc[valid, target], x[valid])
        pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        rows.append({"feature": c, "median_pos": a.median(), "median_neg": b.median(),
                     "mean_pos": a.mean(), "mean_neg": b.mean(),
                     "mannwhitney_p": mw.pvalue, "rank_biserial": round(-rank_biserial, 4),
                     "welch_t": round(welch.statistic, 3), "welch_p": welch.pvalue,
                     "cohens_d": round((a.mean() - b.mean()) / pooled, 4) if pooled else np.nan,
                     "ks_stat": round(ks.statistic, 4), "ks_p": ks.pvalue,
                     "point_biserial_r": round(pb.statistic, 4)})
    out = pd.DataFrame(rows).set_index("feature")
    out["mannwhitney_p_bh"] = multipletests(out["mannwhitney_p"], method="fdr_bh")[1]
    return out


# ---------------------------------------------------------------- k-group comparisons
def compare_groups(df, value_col, group_col, log=True):
    """Levene (equal variances?), one-way ANOVA, Welch ANOVA via Kruskal fallback, and Tukey HSD."""
    d = df[[value_col, group_col]].dropna()
    d = d[d[value_col] > 0] if log else d
    y = np.log1p(d[value_col]) if log else d[value_col]
    groups = [y[d[group_col] == g] for g in sorted(d[group_col].unique())]
    groups = [g for g in groups if len(g) >= 3]
    lev = stats.levene(*groups, center="median")
    anova = stats.f_oneway(*groups)
    kw = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eta_sq = (anova.statistic * (k - 1)) / (anova.statistic * (k - 1) + (n - k))
    eps_sq = (kw.statistic - k + 1) / (n - k)
    keep = d[group_col].map(d[group_col].value_counts()) >= 3
    tukey = pairwise_tukeyhsd(y[keep], d.loc[keep, group_col].astype(str), alpha=0.05)
    tukey_df = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
    summary = {"levene_p": lev.pvalue, "anova_F": round(anova.statistic, 2), "anova_p": anova.pvalue,
               "eta_squared": round(eta_sq, 4), "kruskal_H": round(kw.statistic, 2), "kruskal_p": kw.pvalue,
               "epsilon_squared": round(eps_sq, 4), "groups": k, "n": n,
               "transform": "log1p" if log else "none"}
    return summary, tukey_df


def correlations(df, cols):
    d = df[cols].apply(pd.to_numeric, errors="coerce")
    return d.corr(method="pearson").round(3), d.corr(method="spearman").round(3)


# ---------------------------------------------------------------- model-level statistics
def bootstrap_ci(metric_fn, y_true, y_score, n_boot=1000, alpha=0.05, seed=42, stratified=True):
    """Percentile bootstrap CI for any metric(y_true, y_score); stratified so every resample has positives."""
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    pos, neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    vals = []
    for _ in range(n_boot):
        if stratified:
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:
            idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(metric_fn(y_true[idx], y_score[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric_fn(y_true, y_score)), float(lo), float(hi)


def mcnemar_test(y_true, pred_a, pred_b):
    """Do two classifiers make significantly different errors on the same test rows?"""
    a_ok, b_ok = np.asarray(pred_a) == np.asarray(y_true), np.asarray(pred_b) == np.asarray(y_true)
    table = [[int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
             [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))]]
    res = _mcnemar(table, exact=False, correction=True)
    return {"a_right_b_wrong": table[0][1], "a_wrong_b_right": table[1][0],
            "statistic": round(float(res.statistic), 3), "p_value": float(res.pvalue)}


def cohens_h(p1, p2):
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))
