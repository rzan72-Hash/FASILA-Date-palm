"""
Fasila pilot study - descriptive statistics, group comparison and sample-size estimation.

Run:  python fasila_stats.py <out folder containing pilot_features.csv> [cultivar cultivar cultivar]
"""
import sys, os, itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower, FTestAnovaPower
from statsmodels.stats.multitest import multipletests

FEATURES = {
    "max_width_cm": "Frond width (cm)",
    "length_width_ratio": "Length / width ratio",
    "leaflet_angle_deg": "Leaflet angle to rachis (deg)",
    "leaf_fill_ratio": "Leaflet density (fill ratio)",
    "max_width_position": "Position of max width (0=base, 1=tip)",
    "L_lightness": "Colour lightness L*",
    "a_green_red": "Colour a* (green-red)",
    "b_blue_yellow": "Colour b* (blue-yellow)",
}
ORDER = ["Ajwa", "Safawi", "Rothanah"]
ALPHA, POWER, MARGIN = 0.05, 0.80, 0.20
N_CAP = 500   # above this a feature is treated as not separating the pair
# palms left out of the analysis, with the reason (kept in the data and in pilot_features.csv)
EXCLUDE = {}   # palm_id: reason


def pooled_sd(a, b):
    na, nb = len(a), len(b)
    return np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))


def sd_upper(sd, df, conf=0.80):
    """Upper one-sided confidence limit of an SD (conservative planning value)."""
    return sd * np.sqrt(df / stats.chi2.ppf(1 - conf, df))


def n_for_d(d):
    if not np.isfinite(d) or d < 0.05:
        return np.inf
    n = TTestIndPower().solve_power(effect_size=d, alpha=ALPHA, power=POWER, alternative="two-sided")
    return float(np.ceil(n)) if np.isfinite(n) else 2.0


def run(out, order=None):
    global ORDER
    if order:
        ORDER = list(order)
    df = pd.read_csv(os.path.join(out, "pilot_features.csv"))
    excluded = df[df.palm_id.isin(EXCLUDE)].assign(reason=lambda d: d.palm_id.map(EXCLUDE))
    df = df[~df.palm_id.isin(EXCLUDE) & df.cultivar.isin(ORDER)].copy()
    df["cultivar"] = pd.Categorical(df["cultivar"], ORDER, ordered=True)

    # 1. descriptive statistics
    desc = []
    for f, label in FEATURES.items():
        for cv in ORDER:
            x = df.loc[df.cultivar == cv, f]
            desc.append(dict(feature=label, cultivar=cv, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                             min=x.min(), max=x.max(), range=x.max() - x.min(),
                             cv_percent=100 * x.std(ddof=1) / abs(x.mean())))
    desc = pd.DataFrame(desc)

    # 2. comparison between the three cultivars
    comp, pair_rows = [], []
    for f, label in FEATURES.items():
        groups = [df.loc[df.cultivar == cv, f].values for cv in ORDER]
        F, p = stats.f_oneway(*groups)
        H, pk = stats.kruskal(*groups)
        allv = np.concatenate(groups)
        ss_b = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
        ss_t = ((allv - allv.mean()) ** 2).sum()
        eta2 = ss_b / ss_t
        cohen_f = np.sqrt(eta2 / (1 - eta2)) if eta2 < 1 else np.inf
        n_anova = np.inf
        if cohen_f > 0.05:
            n_tot = FTestAnovaPower().solve_power(effect_size=cohen_f, alpha=ALPHA, power=POWER, k_groups=3)
            n_anova = float(np.ceil(n_tot / 3)) if np.isfinite(n_tot) else 2.0   # effect so large the solver drops below 2 per group
        comp.append(dict(feature=label, anova_F=F, anova_p=p, kruskal_H=H, kruskal_p=pk,
                         eta_squared=eta2, cohen_f=cohen_f, n_per_cultivar_anova=n_anova))

        for a, b in itertools.combinations(ORDER, 2):
            xa = df.loc[df.cultivar == a, f].values
            xb = df.loc[df.cultivar == b, f].values
            t, pt = stats.ttest_ind(xa, xb, equal_var=False)
            sp = pooled_sd(xa, xb)
            dfree = len(xa) + len(xb) - 2
            diff = abs(xa.mean() - xb.mean())
            d_obs = diff / sp
            d_cons = diff / sd_upper(sp, dfree)
            pair_rows.append(dict(feature=label, pair=f"{a} vs {b}", mean_difference=xa.mean() - xb.mean(),
                                  pooled_sd=sp, cohen_d=d_obs, welch_p=pt,
                                  n_per_cultivar_observed=n_for_d(d_obs),
                                  n_per_cultivar_conservative=n_for_d(d_cons)))
    comp = pd.DataFrame(comp)
    pairs = pd.DataFrame(pair_rows)
    pairs["welch_p_holm"] = np.nan
    for f in pairs.feature.unique():
        idx = pairs.feature == f
        pairs.loc[idx, "welch_p_holm"] = multipletests(pairs.loc[idx, "welch_p"], method="holm")[1]

    # 3. sample size decision
    #    keep features that differ between cultivars (ANOVA p < 0.05);
    #    for each pair, the best of those features sets the need; the hardest pair sets the final number
    kept = comp.loc[comp.anova_p < ALPHA, "feature"].tolist()
    dec = []
    for pr in pairs.pair.unique():
        sub = pairs[(pairs.pair == pr) & pairs.feature.isin(kept)]
        sub = sub[sub.n_per_cultivar_conservative <= N_CAP]
        if len(sub) == 0:
            dec.append(dict(pair=pr, best_feature="none", n_observed=np.inf, n_conservative=np.inf))
            continue
        best = sub.sort_values("n_per_cultivar_conservative").iloc[0]
        dec.append(dict(pair=pr, best_feature=best.feature, cohen_d=best.cohen_d,
                        n_observed=best.n_per_cultivar_observed,
                        n_conservative=best.n_per_cultivar_conservative))
    dec = pd.DataFrame(dec)
    n_final = dec.n_conservative.max()
    n_final_margin = int(np.ceil(n_final * (1 + MARGIN))) if np.isfinite(n_final) else None

    with pd.ExcelWriter(os.path.join(out, "pilot_results.xlsx")) as xw:
        df.to_excel(xw, sheet_name="features_per_palm", index=False)
        excluded.to_excel(xw, sheet_name="excluded_palms", index=False)
        desc.round(3).to_excel(xw, sheet_name="descriptive_stats", index=False)
        comp.round(4).to_excel(xw, sheet_name="cultivar_comparison", index=False)
        pairs.round(4).replace(np.inf, "> " + str(N_CAP)).to_excel(xw, sheet_name="pairwise_and_power", index=False)
        dec.round(3).replace(np.inf, "not separable").to_excel(xw, sheet_name="sample_size_decision", index=False)
    desc.to_csv(os.path.join(out, "descriptive_stats.csv"), index=False, encoding="utf-8-sig")
    comp.to_csv(os.path.join(out, "cultivar_comparison.csv"), index=False, encoding="utf-8-sig")
    pairs.to_csv(os.path.join(out, "pairwise_and_power.csv"), index=False, encoding="utf-8-sig")
    dec.to_csv(os.path.join(out, "sample_size_decision.csv"), index=False, encoding="utf-8-sig")
    return df, desc, comp, pairs, dec, n_final, n_final_margin, kept


if __name__ == "__main__":
    df, desc, comp, pairs, dec, n, nm, kept = run(sys.argv[1], sys.argv[2:] or None)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(comp.round(4).to_string())
    print(pairs[["feature", "pair", "cohen_d", "welch_p_holm", "n_per_cultivar_observed", "n_per_cultivar_conservative"]].round(3).to_string())
    print(dec.to_string())
    print("kept:", kept)
    print("n per cultivar (conservative):", n, " with 20% margin:", nm)
