"""LaTeX tables, figures, pgfplots data, and result macros of the article.

Reads results/metrics/ and the selection files, and writes generated/*.tex (tables, result
macros, plot data) and figures/*.tex into the output folder (default results/latex/). Every
number reported in the article comes from these files.

Usage: python scripts/10_build_paper_assets.py [--out FOLDER] [--preview]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vigil.conformal import binomial_interval, calibration_aware_interval
from vigil.utils import REPO_ROOT, SYSTEMS, load_json, results_dir

METRICS = results_dir() / "metrics"
GEN = results_dir() / "latex" / "generated"   # set by write()
FIG = results_dir() / "latex" / "figures"
ORDER = ["BDD", "FASE", "BDD+FASE", "IForest", "USAD", "GDN", "TranAD", "CR-GAE", "ARMA-GNN", "DLLD",
         "VIGIL-GNN", "VIGIL-linear", "VIGIL"]
BASELINES = ORDER[:10]
OURS = ("VIGIL-GNN", "VIGIL-linear", "VIGIL")
KEY = {"VIGIL": "vigil", "VIGIL-GNN": "vigilgnn", "VIGIL-linear": "linear", "VIGIL-linear-S": "linears",
       "BDD": "bdd", "FASE": "fase", "BDD+FASE": "bddfase", "IForest": "iforest", "USAD": "usad",
       "GDN": "gdn", "TranAD": "tranad", "CR-GAE": "gae", "ARMA-GNN": "arma", "DLLD": "dlld"}
MK = {"VIGIL": "Vigil", "VIGIL-GNN": "VigilGnn", "VIGIL-linear": "Linear", "VIGIL-linear-S": "LinearS",
      "BDD": "Bdd", "FASE": "Fase", "BDD+FASE": "BddFase", "IForest": "Iforest", "USAD": "Usad",
      "GDN": "Gdn", "TranAD": "Tranad", "CR-GAE": "Gae", "ARMA-GNN": "Arma", "DLLD": "Dlld"}
LABEL = {"VIGIL": "VIGIL (ours)", "VIGIL-GNN": "VIGIL-GNN", "VIGIL-linear": "VIGIL-linear",
         "VIGIL-linear-S": "VIGIL-linear, no history", "BDD": "BDD-$\\chi^2$", "FASE": "FASE",
         "BDD+FASE": "BDD+FASE", "IForest": "IForest", "USAD": "USAD", "GDN": "GDN", "TranAD": "TranAD",
         "CR-GAE": "CR-GAE", "ARMA-GNN": "ARMA GNN$^{\\ast}$", "DLLD": "DLLD$^{\\ast}$"}
PLAIN = {k: v.replace(" (ours)", "").replace("$^{\\ast}$", "") for k, v in LABEL.items()}
SYS = {"case14": "Xiv", "case57": "Lvii", "case118": "Cxviii"}
SYS_LABEL = {"case14": "IEEE 14", "case57": "IEEE 57", "case118": "IEEE 118"}
FAM = {"F1": "FOne", "F1R": "FOneR", "F2": "FTwo", "F3": "FThree", "F4": "FFour", "F5": "FFive", "F6": "FSix"}
EP = {"ep_F1_step": "FOneStep", "ep_F2_step": "FTwoStep", "ep_F3_step": "FThreeStep", "ep_F6_step": "FSixStep",
      "ep_F1_ramp8": "FOneRampE", "ep_F2_ramp8": "FTwoRampE", "ep_F1_ramp24": "FOneRampT"}
EP_LABEL = {"ep_F1_step": "F1", "ep_F2_step": "F2", "ep_F3_step": "F3", "ep_F6_step": "F6",
            "ep_F1_ramp8": "F1, $R{=}8$", "ep_F2_ramp8": "F2, $R{=}8$", "ep_F1_ramp24": "F1, $R{=}24$"}
METRIC_NAME = {"auroc": "Auroc", "auroc_st": "StAuroc", "auprc": "Auprc", "tpr": "Tpr", "fpr": "Fpr"}
LOC_NAME = {"precision": "Precision", "recall": "Recall", "f1": "F", "fdr": "Fdr", "fdr_ext": "FdrOut",
            "target_recall": "Tgt", "empty": "Empty"}
MACROS: dict[str, str] = {}
PLOT: list[str] = []


def macro(name: str, value) -> None:
    if not name.isalpha():
        raise ValueError(name)
    MACROS[name] = f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)


def thousands(x: int) -> str:
    return f"{int(x):,}".replace(",", "\\,")


def mark(values: dict[str, float], higher: bool = True) -> dict[str, str]:
    """Best and second-best values at the printed precision; ties share the mark."""
    shown = {k: round(float(v), 3) for k, v in values.items() if not np.isnan(v)}
    levels = sorted(set(shown.values()), reverse=higher)
    out = {k: "" for k in values}
    for k, v in shown.items():
        if levels and v == levels[0]:
            out[k] = "best"
        elif len(levels) > 1 and v == levels[1]:
            out[k] = "second"
    return out


def cell(v: float, m: str = "", sup: str = "") -> str:
    core = f"{v:.3f}"
    if m == "best":
        core = f"\\textbf{{{core}}}"
    elif m == "second":
        core = f"\\underline{{{core}}}"
    return core + (f"$^{{{sup}}}$" if sup else "")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS / f"{name}.csv")


# --------------------------------------------------------------------------- data

TABLE_TEXT = {
    "tab_data": ("Systems and Data Statistics",
                 r"One year at 15-minute resolution; each test family attacks 20\% of the test steps; "
                 r"falsified gateways and targets are means per attacked step."),
    "tab_main": ("Detection Results on the Three Systems",
                 r"Mean over five seeds (AUROC standard deviation at most \MaxAurocStd). AUROC, AUPRC, TPR, and FPR: "
                 r"families F1 to F5 mixed; St.: AUROC on the stealthy families F1 to F3; TPR and FPR at $\alpha=0.01$. "
                 r"Bold: best; underlined: second best; $^{\dagger}$: the bootstrap interval of the difference to the "
                 r"strongest baseline excludes zero; $^{\ast}$: supervised, trained on F1."),
    "tab_family": ("Detection per Attack Family on IEEE 118",
                   r"Mean over five seeds; TPR at $\alpha=0.01$. F1, F1R, F2, F3, and F6 are stealthy; "
                   r"$^{s}$: family seen during model selection; $^{\ast}$: supervised, trained on F1."),
    "tab_persist": ("Detection of Persistent and Ramped Attacks on IEEE 118",
                    r"TPR at $\alpha=0.01$ on attacked steps 9 to 24 of each episode, whose history window holds only "
                    r"attacked steps; \NEpisodes\ episodes per column, three seeds; $R$: ramp length."),
    "tab_loc": ("Bus-Level Localization on IEEE 118",
                r"BH at every attacked step ($q=0.1$), all families, five seeds. P, R, F1: pooled precision, recall, "
                r"and F1; FDR: mean FDP; FDR$_1$: flags outside the one-hop region of the falsified gateways; Tgt.: "
                r"recall of the state targets; $\emptyset$: fraction of empty sets; $^{\ast}$: native outputs above 0.5."),
    "tab_ablation": ("Ablation on IEEE 118",
                     r"Number of seeds in brackets; $\Delta$: AUROC change against the reference on the same seeds; "
                     r"St.: AUROC on F1 to F3; TPR and FPR at $\alpha=0.01$."),
    "tab_eff": ("Computational Cost on IEEE 118",
                r"Seed 0. Parameters include the ridge coefficients; training time with two or three processes sharing "
                r"two cores; latency: median single-thread time per step, including bus p-values and BH; 0: not applicable."),
    "tab_baselines": ("Baseline Implementations", r"Selected configuration per system: IEEE 14 / 57 / 118."),
}


def save_table(name: str, lines: list[str]) -> None:
    """Write a table with its short caption and its symbol notes under the tabular."""
    caption, note = TABLE_TEXT[name]
    lines = [rf"\caption{{{caption}}}" if line.startswith(r"\caption{") else line for line in lines]
    i = next(k for k, line in enumerate(lines) if line.startswith(r"\begin{tabular}"))
    j = max(k for k, line in enumerate(lines) if line.startswith(r"\end{tabular}"))
    lines = (lines[:i] + [r"\begin{threeparttable}"] + lines[i:j + 1]
             + [r"\begin{tablenotes}[flushleft]\scriptsize", rf"\item[] {note}", r"\end{tablenotes}",
                r"\end{threeparttable}"] + lines[j + 1:])
    (GEN / f"{name}.tex").write_text("\n".join(lines) + "\n")


def table_data() -> None:
    rows = {s: (load_json(results_dir() / f"data_stats_{s}.json"),
                load_json(results_dir() / f"dataset_stats_{s}.json"),
                load_json(results_dir() / f"attack_stats_{s}.json")) for s in SYSTEMS}
    spec = [("Buses $n$ / branches $m$", lambda d, ds, r: f"{d['n_bus']} / {d['n_branch']}"),
            ("Channels $D$", lambda d, ds, r: thousands(d["n_channels"])),
            ("Redundancy $D/(2n-1)$", lambda d, ds, r: f"{d['n_channels'] / (2 * d['n_bus'] - 1):.1f}"),
            ("Colors $K$ (largest class)", lambda d, ds, r: f"{d['n_colors']} ({max(d['color_sizes'])})"),
            ("Loads / DER units", lambda d, ds, r: f"{d['n_loads']} / {d['n_der']}"),
            ("DER energy share (\\%)", lambda d, ds, r: f"{100 * d['der_energy_share']:.1f}"),
            ("Power flow time (ms/step)", lambda d, ds, r: f"{d['pf_ms_per_step']:.1f}"),
            ("Training steps", lambda d, ds, r: thousands(ds["split_sizes"]["train"])),
            ("Validation / calibration steps", lambda d, ds, r: " / ".join(
                thousands(ds["split_sizes"][k]) for k in ("val", "cal"))),
            ("Test steps (clean)", lambda d, ds, r: thousands(ds["split_sizes"]["test"])),
            ("F1R target buses", lambda d, ds, r: f"{r['restricted_target_buses']}")]
    for fam in ("F1", "F1R", "F2", "F3", "F6", "F4", "F5"):
        spec.append((f"{fam}: falsified gateways / targets",
                     lambda d, ds, r, f=fam: f"{r[f'test_{f}']['mean_true_buses']:.1f} / {r[f'test_{f}']['mean_targets']:.1f}"))
    lines = [r"\begin{table}[!t]",
             r"\caption{Systems and Data Statistics (One Year at 15-Minute Resolution). Each Test Family Attacks 20\% of the Test Steps; Falsified Gateways and Targets Are Means per Attacked Step}",
             r"\label{tab:data}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             "Quantity & " + " & ".join(SYS_LABEL[s] for s in SYSTEMS) + r" \\", r"\midrule"]
    for label, f in spec:
        lines.append(label + " & " + " & ".join(f(*rows[s]) for s in SYSTEMS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_data", lines)
    d118, ds118, r118 = rows["case118"]
    macro("NTestAttackFamily", thousands(ds118["test_F1"]["n"]))
    macro("NTestClean", thousands(ds118["split_sizes"]["test"]))
    macro("NCal", thousands(ds118["split_sizes"]["cal"]))
    macro("NEpisodes", r118["n_episodes"])
    macro("PfMsCxviii", f"{d118['pf_ms_per_step']:.1f}")
    macro("PfMinCxviii", f"{d118['pf_seconds'] / 60:.0f}")
    macro("RedundancyCxviii", f"{d118['n_channels'] / (2 * d118['n_bus'] - 1):.1f}")
    n, q = d118["n_bus"], 0.1
    macro("ResBhMin", thousands(int(np.ceil(n / q))))
    n_cal = ds118["split_sizes"]["cal"]
    macro("ResByK", int(np.ceil(n * np.sum(1.0 / np.arange(1, n + 1)) / (q * (n_cal + 1)))))
    for fam in ("F1", "F2", "F3", "F6"):
        macro(f"Gw{FAM[fam]}", f"{r118[f'test_{fam}']['mean_true_buses']:.1f}")
        macro(f"Tg{FAM[fam]}", f"{r118[f'test_{fam}']['mean_targets']:.1f}")


# --------------------------------------------------------------------------- detection

def table_main() -> None:
    det = read("detection")
    boot = read("bootstrap")
    g = det.groupby(["system", "method"]).agg(["mean", "std"]).fillna(0.0)
    metrics = ("auroc", "auroc_st", "auprc", "tpr", "fpr")
    cells = {}
    max_std = 0.0
    for s in SYSTEMS:
        avail = [m for m in ORDER if (s, m) in g.index]
        rivals = {m: g.loc[(s, m), ("auroc", "mean")] for m in avail if m in BASELINES}
        best = max(rivals, key=rivals.get)
        rivals_st = {m: g.loc[(s, m), ("auroc_st", "mean")] for m in avail if m in BASELINES}
        best_st = max(rivals_st, key=rivals_st.get)
        macro(f"BestRival{SYS[s]}", PLAIN[best])
        macro(f"BestRivalAuroc{SYS[s]}", float(rivals[best]))
        tprs = {m: g.loc[(s, m), ("tpr", "mean")] for m in avail if m in BASELINES}
        macro(f"BestRivalTpr{SYS[s]}", float(max(tprs.values())))
        macro(f"BestRivalTprName{SYS[s]}", PLAIN[max(tprs, key=tprs.get)])
        macro(f"BestRivalSt{SYS[s]}", PLAIN[best_st])
        macro(f"BestRivalStAuroc{SYS[s]}", float(rivals_st[best_st]))
        b = boot[(boot.system == s) & (boot.metric == "all")].set_index("method")
        bs = boot[(boot.system == s) & (boot.metric == "stealthy")].set_index("method")
        for tag, frame, ref in (("", b, best), ("St", bs, best_st), ("Lin", b, "VIGIL-linear"),
                                ("LinSt", bs, "VIGIL-linear"), ("Gnn", b, "VIGIL-GNN")):
            if ref in frame.index:
                macro(f"Boot{tag}Diff{SYS[s]}", float(frame.loc[ref, "diff"]))
                macro(f"Boot{tag}Lo{SYS[s]}", float(frame.loc[ref, "lo"]))
                macro(f"Boot{tag}Hi{SYS[s]}", float(frame.loc[ref, "hi"]))
        present = [m for m in BASELINES if m in b.index]
        macro(f"BootExclCount{SYS[s]}", int(sum(b.loc[m, "lo"] > 0 for m in present)))
        macro("NBaselines", len(present))
        for metric in metrics:
            vals = {m: g.loc[(s, m), (metric, "mean")] for m in avail}
            mk = mark(vals) if metric != "fpr" else {m: "" for m in vals}
            for m in avail:
                sup = ""
                if m == "VIGIL" and metric in ("auroc", "auroc_st"):
                    frame, ref = (b, best) if metric == "auroc" else (bs, best_st)
                    if ref in frame.index and frame.loc[ref, "lo"] > 0:
                        sup = "\\dagger"
                cells[(s, m, metric)] = cell(vals[m], mk[m], sup)
                macro(f"{METRIC_NAME[metric]}{MK[m]}{SYS[s]}", float(vals[m]))
                if metric.startswith("auroc"):
                    max_std = max(max_std, float(g.loc[(s, m), (metric, "std")]))
    macro("MaxAurocStd", float(max_std))
    sd = det.groupby(["system", "method"])["auroc"].std()
    macro("MaxStdVigil", f"{float(sd.xs('VIGIL', level='method').max()):.4f}")
    macro("MaxStdLinear", f"{float(sd.xs('VIGIL-linear', level='method').max()):.4f}")
    head1 = " & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{SYS_LABEL[s]}}}" for s in SYSTEMS) + r" \\"
    head2 = r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-16}"
    head3 = "Method & " + " & ".join(["AUROC", "St.", "AUPRC", "TPR", "FPR"] * 3) + r" \\"
    lines = [r"\begin{table*}[!t]",
             r"\caption{Detection on the Three Systems (Mean Over Five Seeds; AUROC Standard Deviations at Most \MaxAurocStd). AUROC, AUPRC, TPR, and FPR Mix the Five Families F1 to F5; St.: AUROC on the Stealthy Families F1 to F3. TPR and FPR Use the Conformal Threshold at $\alpha=0.01$. Best Value per Column in Bold, Second Best Underlined; $^{\dagger}$: the 95\% Day-Block Bootstrap Interval of the Difference to the Strongest Baseline Excludes Zero; $^{\ast}$: Supervised, Trained on F1}",
             r"\label{tab:main}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{@{}l" + "ccccc" * 3 + "@{}}", r"\toprule", head1, head2, head3, r"\midrule"]
    for m in ORDER:
        if m == "VIGIL-GNN":
            lines.append(r"\midrule")
        lines.append(" & ".join([LABEL[m]] + [cells.get((s, m, k), "--") for s in SYSTEMS for k in metrics]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    save_table("tab_main", lines)
    # VIGIL vs VIGIL-linear gap
    gaps = [abs(g.loc[(s, "VIGIL"), ("auroc", "mean")] - g.loc[(s, "VIGIL-linear"), ("auroc", "mean")]) for s in SYSTEMS]
    macro("LinGapMax", float(max(gaps)))


def table_family() -> None:
    fam = read("family")
    fam = fam[fam.system == "case118"]
    g = fam.groupby(["method", "family"])[["auroc", "tpr"]].mean()
    fams = ["F1", "F1R", "F2", "F3", "F6", "F4", "F5"]
    cells = {}
    for f in fams:
        for metric in ("auroc", "tpr"):
            vals = {m: g.loc[(m, f), metric] for m in ORDER if (m, f) in g.index}
            mk = mark(vals)
            for m, v in vals.items():
                cells[(m, f, metric)] = cell(v, mk[m])
                macro(f"Fam{metric.title()}{MK[m]}{FAM[f]}", float(v))
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{f}{'$^{s}$' if f in ('F1', 'F4') else ''}}}" for f in fams)
    lines = [r"\begin{table*}[!t]",
             r"\caption{Detection per Attack Family on IEEE 118 (Mean Over Five Seeds). F1, F1R, F2, F3, and F6 Are Stealthy; $^{s}$: Family Seen During Model Selection, All Others Are Never Used Before the Test (F1R and F3 Reuse the Mechanism of F1). TPR at $\alpha=0.01$; $^{\ast}$: Supervised, Trained on F1}",
             r"\label{tab:family}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{@{}l" + "cc" * len(fams) + "@{}}", r"\toprule",
             r" & \multicolumn{10}{c}{Stealthy} & \multicolumn{4}{c}{Not stealthy} \\",
             r"\cmidrule(lr){2-11}\cmidrule(l){12-15}",
             " & " + head + r" \\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(fams))),
             "Method & " + " & ".join(["AUROC", "TPR"] * len(fams)) + r" \\", r"\midrule"]
    for m in ORDER:
        if m == "VIGIL-GNN":
            lines.append(r"\midrule")
        lines.append(" & ".join([LABEL[m]] + [cells.get((m, f, k), "--") for f in fams for k in ("auroc", "tpr")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    save_table("tab_family", lines)
    # stealthy averages (F1-F3) for the text
    for m in ORDER:
        if all((m, f) in g.index for f in ("F1", "F2", "F3")):
            macro(f"StMean{MK[m]}", float(np.mean([g.loc[(m, f), "auroc"] for f in ("F1", "F2", "F3")])))
    best_f2 = max((m for m in BASELINES if (m, "F2") in g.index), key=lambda m: g.loc[(m, "F2"), "auroc"])
    macro("BestFTwoRival", PLAIN[best_f2])
    macro("BestFTwoRivalAuroc", float(g.loc[(best_f2, "F2"), "auroc"]))


# --------------------------------------------------------------------------- localization

def table_localization() -> None:
    loc = read("localization")
    loc = loc[(loc.system == "case118")]
    bh = loc[loc.rule == "bh"]
    g = bh.groupby(["method", "steps"]).mean(numeric_only=True)
    methods = [m for m in ORDER if (m, "all") in g.index]
    cols = [("precision", True), ("recall", True), ("f1", True), ("fdr", False), ("fdr_ext", False),
            ("target_recall", True), ("empty", False)]
    cells = {}
    for metric, higher in cols:
        vals = {m: g.loc[(m, "all"), metric] for m in methods}
        mk = mark(vals, higher) if metric not in ("empty",) else {m: "" for m in vals}
        for m in methods:
            cells[(m, metric)] = cell(vals[m], mk[m])
            macro(f"Loc{LOC_NAME[metric]}{MK[m]}", float(vals[m]))
            macro(f"Loc{LOC_NAME[metric]}Gated{MK[m]}", float(g.loc[(m, "gated"), metric]))
    lines = [r"\begin{table}[!t]",
             r"\caption{Bus-Level Localization on IEEE 118 With BH at Every Attacked Step ($q=0.1$), All Families Mixed, Five Seeds. P, R, F1: Pooled Precision, Recall, F1; FDR: Mean FDP (Empty Set Counts Zero); FDR$_1$: Flags Outside the One-Hop Region of the Falsified Gateways; Tgt.: Recall of the State Targets; $\emptyset$: Fraction of Empty Sets; $^{\ast}$: Native Outputs Above 0.5}",
             r"\label{tab:loc}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.0pt}",
             r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r"Method & P & R & F1 & FDR & FDR$_1$ & Tgt. & $\emptyset$ \\", r"\midrule"]
    for m in methods:
        if m == "VIGIL-GNN":
            lines.append(r"\midrule")
        lines.append(" & ".join([LABEL[m].replace("BDD-$\\chi^2$", "BDD")] + [cells[(m, k)] for k, _ in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_loc", lines)
    clean = read("localization_clean")
    c = clean[(clean.system == "case118") & (clean.rule == "bh")].groupby("method").mean(numeric_only=True)
    for m in c.index:
        if m in MK:
            macro(f"LocCleanNonempty{MK[m]}", float(c.loc[m, "p_nonempty"]))
            macro(f"LocCleanAlarmNonempty{MK[m]}", float(c.loc[m, "p_alarm_and_nonempty"]))
            macro(f"LocFalseAlarmNonempty{MK[m]}", float(c.loc[m, "nonempty_given_false_alarm"]))
            macro(f"LocFalseAlarmSize{MK[m]}", f"{c.loc[m, 'size_given_false_alarm']:.1f}")
    for rule in ("by", "ebh"):
        r = loc[(loc.rule == rule) & (loc.steps == "all") & (loc.method == "VIGIL")]
        if len(r):
            for col, name in (("recall", "Recall"), ("empty", "Empty"), ("f1", "F"), ("fdr", "Fdr"),
                              ("precision", "Precision")):
                macro(f"Loc{rule.title()}{name}Vigil", float(r[col].mean()))
    for s in ("case14", "case57"):
        r = loc[(loc.system == s)] if s == "case118" else read("localization")
        r = r[(r.system == s) & (r.rule == "bh") & (r.steps == "all")].groupby("method")["f1"].mean()
        if len(r):
            best = r.drop(index=[m for m in r.index if m in OURS], errors="ignore")
            macro(f"LocFVigil{SYS[s]}", float(r.get("VIGIL", np.nan)))
            macro(f"LocFBestRival{SYS[s]}", float(best.max()))
            macro(f"LocBestRival{SYS[s]}", PLAIN[best.idxmax()])


# --------------------------------------------------------------------------- episodes

def table_persistent() -> None:
    summ = read("episodes_summary")
    summ = summ[summ.system == "case118"]
    g = summ.groupby(["method", "set"]).mean(numeric_only=True)
    sets = list(EP)
    methods = [m for m in ORDER if (m, "ep_F1_step") in g.index]
    cells = {}
    for st in sets:
        vals = {m: g.loc[(m, st), "tpr_late"] for m in methods}
        mk = mark(vals)
        for m in methods:
            cells[(m, st)] = cell(vals[m], mk[m])
    for (m, st), row in g.iterrows():
        if m not in MK:
            continue
        for col, tag in (("tpr_onset", "Onset"), ("tpr_late", "Late"), ("tpr_after", "After"),
                         ("detected_by_8", "ByEight"), ("detected_by_24", "ByTf"),
                         ("cusum_detected_by_24", "CusumByTf"), ("cusum_fpr", "CusumFpr"),
                         ("cusum_tpr_after", "CusumAfter")):
            macro(f"Ep{tag}{MK[m]}{EP[st]}", float(row[col]))
    lines = [r"\begin{table}[!t]",
             r"\caption{Persistent and Ramped Attacks on IEEE 118: TPR at $\alpha=0.01$ on Attacked Steps 9 to 24 of Each Episode, When the History Window Holds Only Attacked Steps (\NEpisodes\ Episodes per Column; Three Seeds). Step Episodes Hold the Attack at Full Magnitude From the Onset; $R$: Ramp Length}",
             r"\label{tab:persist}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.0pt}",
             r"\begin{tabular}{@{}l" + "c" * len(sets) + "@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Step episodes} & \multicolumn{3}{c}{Ramp episodes} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
             "Method & " + " & ".join(EP_LABEL[s] for s in sets) + r" \\", r"\midrule"]
    for m in methods:
        if m == "VIGIL-GNN":
            lines.append(r"\midrule")
        lines.append(" & ".join([LABEL[m].replace("BDD-$\\chi^2$", "BDD")] + [cells[(m, s)] for s in sets]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_persist", lines)
    learned = {m: g.loc[(m, "ep_F1_step"), "tpr_late"] for m in methods
               if m in BASELINES and m not in ("BDD", "FASE", "BDD+FASE")}
    if learned:
        bm = max(learned, key=learned.get)
        macro("EpLateBestLearned", float(learned[bm]))
        macro("EpLateBestLearnedName", PLAIN[bm])
    # curves for the figure
    ep = read("episodes")
    ep = ep[ep.system == "case118"]
    cur = ep.groupby(["set", "k", "method"])["tpr"].mean().unstack()
    fig_methods = [m for m in ["VIGIL", "VIGIL-linear", "FASE", "BDD", "GDN", "TranAD", "ARMA-GNN"] if m in cur.columns]
    for st, name in (("ep_F1_step", "tabEpStep"), ("ep_F1_ramp24", "tabEpRamp")):
        sub = cur.loc[st]
        body = "\n".join(f"{k} " + " ".join(f"{sub.loc[k, m]:.4f}" for m in fig_methods) for k in sub.index)
        PLOT.append(f"\\pgfplotstableread{{\nx {' '.join(KEY[m] for m in fig_methods)}\n{body}\n}}\\{name}")
    FIGMETHODS["persist"] = fig_methods
    # other systems: late TPR of VIGIL and FASE on F1 step episodes
    allsum = read("episodes_summary")
    for s in SYSTEMS:
        sub = allsum[(allsum.system == s)].groupby(["method", "set"]).mean(numeric_only=True)
        for m in ("VIGIL", "VIGIL-linear", "FASE"):
            if (m, "ep_F1_step") in sub.index:
                macro(f"EpLate{MK[m]}FOneStep{SYS[s]}", float(sub.loc[(m, "ep_F1_step"), "tpr_late"]))
                macro(f"EpOnset{MK[m]}FOneStep{SYS[s]}", float(sub.loc[(m, "ep_F1_step"), "tpr_onset"]))


FIGMETHODS: dict[str, list[str]] = {}


# --------------------------------------------------------------------------- ablation

ABL = [("full", "VIGIL (reference)"), (None, None),
       ("no-mask", "No masking (reconstruction)"), ("random-mask", "Random masks"),
       ("gnn-only", "No ridge base (VIGIL-GNN)"), ("linear", "Ridge base only (VIGIL-linear)"),
       ("linear-spatial", "Ridge base, no own history"), (None, None),
       ("no-temporal", "No temporal encoders"), ("no-kcl-loss", "No KCL loss"),
       ("no-kcl-proj", "No KCL projection"), ("uniform-adj", "Uniform adjacency"),
       ("homoscedastic", "Homoscedastic loss"), ("const-var", "Constant variances (scoring)"), (None, None),
       ("agg-max", "Aggregation: maximum"), ("agg-sum", "Aggregation: sum")]


def table_ablation() -> None:
    ab = read("ablation")
    g = ab.groupby("variant")[["auroc", "auroc_st", "tpr", "fpr"]].mean()
    n_seeds = ab.groupby("variant")["seed"].nunique()
    present = [v for v, _ in ABL if v is not None and v in g.index]
    vals = {v: g.loc[v, "auroc"] for v in present}
    svals = {v: g.loc[v, "auroc_st"] for v in present}
    ref = ab[ab.variant == "full"].set_index("seed")["auroc"]
    delta = {}
    for v in present:                                   # paired with the reference on the same seeds
        sv = ab[ab.variant == v].set_index("seed")["auroc"]
        common = sv.index.intersection(ref.index)
        delta[v] = float((sv[common] - ref[common]).mean())
    lines = [r"\begin{table}[!t]",
             r"\caption{Ablation on IEEE 118 at the Full Training Budget, All Families Mixed (Mean Over the Seeds in Brackets). $\Delta$: AUROC Change Against the Reference on the Same Seeds; St.: AUROC on F1 to F3; TPR and FPR at $\alpha=0.01$}",
             r"\label{tab:ablation}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r"Variant & AUROC & $\Delta$ & St. & TPR & FPR \\", r"\midrule"]
    for v, label in ABL:
        if v is None:
            lines.append(r"\midrule")
            continue
        if v not in g.index:
            continue
        d = "" if v == "full" else f"${delta[v]:+.3f}$".replace("+0.000", "0.000").replace("-0.000", "0.000")
        lines.append(f"{label} [{n_seeds[v]}] & {vals[v]:.3f} & {d} & {svals[v]:.3f} & "
                     f"{g.loc[v, 'tpr']:.3f} & {g.loc[v, 'fpr']:.3f} \\\\")
        name = "".join(p.title() for p in v.replace("-", " ").split())
        macro(f"Abl{name}Auroc", float(vals[v]))
        macro(f"Abl{name}StAuroc", float(svals[v]))
        macro(f"Abl{name}Tpr", float(g.loc[v, "tpr"]))
        macro(f"Abl{name}Fpr", float(g.loc[v, "fpr"]))
    lines = [ln for k, ln in enumerate(lines) if not (ln == r"\midrule" and k + 1 < len(lines) and lines[k + 1] in (r"\midrule", r"\bottomrule"))]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_ablation", lines)
    small = [abs(delta[v]) for v in ("no-kcl-loss", "no-kcl-proj", "uniform-adj", "no-temporal") if v in delta]
    if small:
        macro("AblSmallDiff", float(max(small)))
    if "linear" in vals:
        macro("AblGnnGain", float(vals["full"] - vals["linear"]))
    nll = ab.groupby("variant")["val_nll"].mean()
    if "homoscedastic" in nll.index and "full" in nll.index:
        macro("AblFullNll", float(nll["full"]))
        macro("AblHomoscedasticNll", float(nll["homoscedastic"]))


# --------------------------------------------------------------------------- calibration, chrono, operator

def calibration_assets() -> None:
    cal = read("calibration")
    bands = load_json(METRICS / "fpr_bands.json")["bands"]
    n_neg, n_cal = bands["case118"]["n_test"], bands["case118"]["n_cal"]
    rows = {"conf": ("VIGIL", "conformal"), "trainq": ("VIGIL", "train-quantile"),
            "bdd": ("BDD", "native"), "gae": ("CR-GAE", "native"), "lin": ("VIGIL-linear", "conformal")}
    gm = cal.groupby(["method", "variant", "alpha"])["fpr"].mean()
    alphas = sorted(cal.alpha.unique())
    body = []
    for a in alphas:
        b = binomial_interval(n_neg, a)
        c = calibration_aware_interval(n_cal, n_neg, a)
        vals = [max(gm.get((m, v, a), np.nan), 1e-4) for m, v in rows.values()]
        body.append(f"{a:g} " + " ".join(f"{x:.6f}" for x in vals)
                    + f" {max(b[0], 1e-4):.6f} {b[1]:.6f} {max(c[0], 1e-4):.6f} {c[1]:.6f}")
    PLOT.append("\\pgfplotstableread{\nalpha " + " ".join(rows) + " lo hi clo chi\n" + "\n".join(body) + "\n}\\tabCalib")
    for key, (m, v) in rows.items():
        for a, tag in ((0.01, ""), (0.05, "Five")):
            if (m, v, a) in gm.index:
                macro(f"Calib{tag}{key.title()}", float(gm[(m, v, a)]))
    for s, b in bands.items():
        macro(f"FprBinLo{SYS[s]}", float(b["binomial"][0]))
        macro(f"FprBinHi{SYS[s]}", float(b["binomial"][1]))
        macro(f"FprBandLo{SYS[s]}", float(b["calibration_aware"][0]))
        macro(f"FprBandHi{SYS[s]}", float(b["calibration_aware"][1]))
    perm = read("bands")
    for _, r in perm.iterrows():
        if r["method"] in MK:
            macro(f"PermLo{MK[r['method']]}{SYS[r['system']]}", float(r["perm_lo"]))
            macro(f"PermHi{MK[r['method']]}{SYS[r['system']]}", float(r["perm_hi"]))
            macro(f"PermFpr{MK[r['method']]}{SYS[r['system']]}", float(r["fpr_seed0"]))
    perm = perm[perm.method != "VIGIL-linear-S"]          # the pairs of the main detection table
    inside = perm[(perm.fpr_seed0 >= perm.perm_lo) & (perm.fpr_seed0 <= perm.perm_hi)]
    macro("PermInside", f"{len(inside)}")
    macro("PermTotal", f"{len(perm)}")
    macro("PermInsidePhrase", f"all {len(perm)}" if len(inside) == len(perm) else f"{len(inside)} of the {len(perm)}")
    outside = perm[(perm.fpr_seed0 < perm.perm_lo) | (perm.fpr_seed0 > perm.perm_hi)]
    macro("PermOutsideList", ", ".join(f"{PLAIN[r['method']]} on {SYS_LABEL[r['system']]}" for _, r in outside.iterrows()) or "none")
    # chrono
    ch = read("chrono")
    for _, r in ch.iterrows():
        tag = f"{MK[r['method']]}{SYS[r['system']]}"
        for col in ("auroc", "fpr_fixed", "fpr_rolling", "tpr_fixed", "tpr_rolling", "max_week_fpr_fixed",
                    "max_week_fpr_rolling"):
            name = "Chrono" + "".join(p.title() for p in col.split("_"))
            macro(f"{name}{tag}", float(r[col]))
    wk = read("chrono_weekly")
    sub = wk[(wk.system == "case118")]
    piv_f = sub.pivot(index="week", columns="method", values="fpr_fixed")
    piv_r = sub.pivot(index="week", columns="method", values="fpr_rolling")
    meths = [m for m in ("VIGIL", "VIGIL-linear", "BDD") if m in piv_f.columns]
    body = "\n".join(f"{w + 1} " + " ".join(f"{piv_f.loc[w, m]:.5f} {piv_r.loc[w, m]:.5f}" for m in meths)
                     for w in piv_f.index)
    PLOT.append("\\pgfplotstableread{\nx " + " ".join(f"{KEY[m]}f {KEY[m]}r" for m in meths) + "\n" + body + "\n}\\tabChrono")
    FIGMETHODS["chrono"] = meths


def operator_macros() -> None:
    op = read("operator")
    g = op.groupby(["system", "method"]).mean(numeric_only=True)
    for (s, m), r in g.iterrows():
        if m not in MK or s != "case118":
            continue
        macro(f"AlarmsPerDay{MK[m]}", f"{r['alarms_per_day']:.2f}")
        macro(f"AlarmEventsPerDay{MK[m]}", f"{r['alarm_events_per_day']:.2f}")
        macro(f"MeanRun{MK[m]}", f"{r['mean_run']:.2f}")
        macro(f"PpvA{MK[m]}", float(r["ppv_0.01"]))
        macro(f"PpvB{MK[m]}", float(r["ppv_0.001"]))
        macro(f"PpvC{MK[m]}", float(r["ppv_0.0001"]))
    if ("case118", "VIGIL") in g.index:
        r = g.loc[("case118", "VIGIL")]
        macro("AlarmsPerDayVigil", f"{r['alarms_per_day']:.2f}")
        macro("PpvVigilA", float(r["ppv_0.01"]))
        macro("PpvVigilB", float(r["ppv_0.001"]))
        macro("PpvVigilC", float(r["ppv_0.0001"]))


# --------------------------------------------------------------------------- misc

def misc_macros() -> None:
    sel = pd.read_csv(results_dir() / "selection.csv")
    v = sel[sel.method == "VIGIL"]
    for s in SYSTEMS:
        macro(f"VigilValRuns{SYS[s]}", int((v.system == s).sum()))
        row = load_json(results_dir() / "selected.json")[s]["VIGIL"]
        macro(f"VigilIters{SYS[s]}", thousands(row["hp"]["iters"]))
    st = read("stealth")
    for _, r in st[st.system == "case118"].iterrows():
        macro(f"TvMed{FAM[r['family']]}", float(r["tv_median"]))
        macro(f"TvPninetyFive{FAM[r['family']]}", float(r["tv_p95"]))
    nl = read("nll_compare")
    for _, r in nl.iterrows():
        macro(f"NllVigil{SYS[r['system']]}", float(r["nll_vigil"]))
        macro(f"NllLinear{SYS[r['system']]}", float(r["nll_linear"]))
    mech = read("mechanism")
    for _, r in mech[(mech.system == "case118")].iterrows():
        mdl = MK[r["model"]]
        setname = "Clean" if r["set"] == "test" else FAM[r["set"].replace("test_", "")]
        for t in ("P", "Q", "V"):
            macro(f"Mech{t}{setname}{mdl}", f"{r[t]:.1f}")
    for s in SYSTEMS:
        sr = read("selection_nll")
        r = sr[sr.system == s].iloc[0]
        macro(f"NllPick{SYS[s]}", r["by_nll"])
    sens = read("sensitivity")
    g = sens.groupby(["kind", "value", "method"])["tpr"].mean().unstack()
    det = read("detection")
    means = det[det.system == "case118"].groupby("method")["auroc"].mean()
    comp = [m for m in means[[m for m in means.index if m in BASELINES]].sort_values(ascending=False).index[:3]]
    cols = ["VIGIL", "VIGIL-linear"] + comp
    FIGMETHODS["sens"] = cols
    for kind, name in (("rho", "tabSensRho"), ("tau", "tabSensTau")):
        sub = g.loc[kind]
        body = "\n".join(f"{x:g} " + " ".join(f"{sub.loc[x, m]:.4f}" for m in cols) for x in sub.index)
        PLOT.append(f"\\pgfplotstableread{{\nx {' '.join(KEY[m] for m in cols)}\n{body}\n}}\\{name}")
        for k, x in enumerate(sub.index):
            tag = kind.title() + "ABCDE"[k]
            macro(f"Sens{tag}Vigil", float(sub.loc[x, "VIGIL"]))
            macro(f"Sens{tag}Best", float(max(sub.loc[x, m] for m in comp)))
    # localization versus k
    lk = read("localization_k")
    lk = lk[lk.system == "case118"]
    sub = lk.groupby(["k", "method"])["f1"].mean().unstack()
    loc = read("localization")
    f1 = loc[(loc.system == "case118") & (loc.rule == "bh") & (loc.steps == "all")].groupby("method")["f1"].mean()
    comp5 = [m for m in f1[[m for m in f1.index if m in BASELINES]].sort_values(ascending=False).index[:3]]
    cols = ["VIGIL", "VIGIL-linear"] + comp5
    body = "\n".join(f"{k} " + " ".join(f"{sub.loc[k, m]:.4f}" for m in cols) for k in sub.index)
    PLOT.append(f"\\pgfplotstableread{{\nx {' '.join(KEY[m] for m in cols)}\n{body}\n}}\\tabLocK")
    FIGMETHODS["lock"] = cols
    for k in sub.index:
        word = {1: "One", 2: "Two", 4: "Four", 8: "Eight"}[int(k)]
        macro(f"LocKF{word}Vigil", float(sub.loc[k, "VIGIL"]))
        macro(f"LocKF{word}Best", float(max(sub.loc[k, m] for m in comp5)))
    # telemetry loss
    e6 = read("telemetry_loss")
    loss = e6[e6.kind == "loss"].groupby(["value", "method"])["auroc"].mean().unstack()
    comp6 = [m for m in loss.columns if m != "VIGIL"]
    cols = ["VIGIL"] + comp6
    body = "\n".join(f"{x:g} " + " ".join(f"{loss.loc[x, m]:.4f}" for m in cols) for x in loss.index)
    PLOT.append(f"\\pgfplotstableread{{\nx {' '.join(KEY[m] for m in cols)}\n{body}\n}}\\tabLoss")
    FIGMETHODS["loss"] = cols
    fpr = e6.groupby(["kind", "value", "method"])["fpr"].mean()
    au = e6.groupby(["kind", "value", "method"])["auroc"].mean()
    words = {0.0: "Zero", 0.05: "Five", 0.1: "Ten", 0.2: "Twenty", 0.3: "Thirty"}
    for x in loss.index:
        tag = "P" + words[round(float(x), 2)]
        macro(f"Loss{tag}Vigil", float(loss.loc[x, "VIGIL"]))
        macro(f"Loss{tag}Best", float(max(loss.loc[x, m] for m in comp6)))
    macro("LossFprMax", float(max(fpr.loc[(k, x, mm)] for k, x, mm in fpr.index if mm == "VIGIL")))
    for m in cols:
        macro(f"Outage{MK[m]}", float(au.loc[("outage", 0.05, m)]))
    macro("LossCompList", ", ".join(PLAIN[m] for m in comp6))


def table_efficiency() -> None:
    e8 = read("efficiency").set_index("method")
    lines = [r"\begin{table}[!t]",
             r"\caption{Efficiency on IEEE 118 (Seed 0): Parameters (Network and Ridge Coefficients), Training Time (Two or Three Processes Sharing Two Cores), Stored Size, and Median Single-Thread CPU Latency per Time Step (Scoring, Bus p-Values, and BH); 0: Not Applicable}",
             r"\label{tab:eff}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Method & Params & Train (s) & Size (kB) & Latency (ms) \\", r"\midrule"]
    for m in ORDER:
        if m not in e8.index:
            continue
        r = e8.loc[m]
        params = thousands(r["params"]) if r["params"] > 0 else "0"
        lines.append(f"{LABEL[m]} & {params} & {r['train_s']:.0f} & {r['size_kb']:.0f} & {r['latency_ms']:.2f} \\\\")
        macro(f"Lat{MK[m]}", f"{r['latency_ms']:.2f}")
        macro(f"Size{MK[m]}", f"{r['size_kb']:.0f}")
        macro(f"Train{MK[m]}", f"{r['train_s']:.0f}")
        macro(f"Params{MK[m]}", params)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_eff", lines)


def table_baselines() -> None:
    with open(REPO_ROOT / "configs" / "experiments.yaml", encoding="utf-8") as fh:
        grid = yaml.safe_load(fh)["baselines"]
    sel = load_json(results_dir() / "selected.json")
    desc = {
        "BDD": "AC WLS (Gauss-Newton), score $J(\\hat{\\mathbf{x}})$; bus: largest normalized residual",
        "FASE": "WLS estimates of $W$ past steps, Holt smoothing ($a$, $b$), normalized innovations; grid ($a$/$b$/aggregation) 1: 1/0/mean; 2: 0.8/0.2/mean; 3: 0.8/0.2/top-3",
        "BDD+FASE": "Fisher combination of the BDD and FASE p-values against clean validation scores",
        "IForest": "current values and first differences; no bus scores; grid (n\\_estimators, max\\_samples, max\\_features) 1: 200/256/1.0; 2: 200/1024/1.0; 3: 400/256/0.5",
        "USAD": "window ending at $t$, min-max scaling, sigmoid decoders, hidden 256",
        "GDN": "forecast from 5 past steps, top-$k$ learned graph, max normalized error",
        "TranAD": "window ending at $t$, input projection to $d_{\\mathrm{model}}$, no meta learning (ample training data)",
        "CR-GAE": "Chebyshev convolution, gated recurrent unit, attention; 7 features per bus",
        "ARMA-GNN": "2 stacks, 2 iterations per ARMA layer; graph and bus heads",
        "DLLD": "two 1-D convolution blocks, multilabel bus outputs; no BDD stage",
    }
    lines = [r"\begin{table}[!t]",
             r"\caption{Baseline Implementations and Validation Grids. Every Learned Baseline Trains for 3\,000 (IEEE 14) or 2\,000 (IEEE 57, 118) Iterations; Selected Configuration per System: IEEE 14 / 57 / 118}",
             r"\label{tab:baselines}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}p{0.15\columnwidth}p{0.62\columnwidth}p{0.15\columnwidth}@{}}",
             r"\toprule", r"Method & Implementation and grid & Selected \\", r"\midrule"]
    for m in BASELINES:
        text = desc[m]
        chosen = "n/a"
        if m in grid:
            keys = list(grid[m][0]["hp"].keys())
            vals = "; ".join(f"{k + 1}: " + "/".join(str(r["hp"][kk]) for kk in keys) for k, r in enumerate(grid[m]))
            text += f"; grid ({', '.join(keys)}) {vals}".replace("_", "\\_")
            chosen = " / ".join(str(int(load_best(s, m)[1:])) for s in SYSTEMS)
        elif m == "IForest":
            chosen = " / ".join(sel[s]["IForest"]["tag"][1:] for s in SYSTEMS)
        elif m == "FASE":
            chosen = " / ".join(str(int(load_best(s, m)[1:])) for s in SYSTEMS)
        lines.append(f"{LABEL[m]} & {text} & {chosen} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    save_table("tab_baselines", lines)


def load_best(system: str, method: str) -> str:
    rows = [load_json(p) for p in sorted((results_dir() / "selection_baselines").glob(f"{system}_{method}_*.json"))]
    return sorted(rows, key=lambda r: (-r["auroc"], r["tag"]))[0]["tag"]


# --------------------------------------------------------------------------- figures

def legend_cmds(methods: list[str]) -> str:
    return "\n".join(f"\\addlegendimage{{m {KEY[m]}}}\\addlegendentry{{{PLAIN[m] if m != 'VIGIL' else 'VIGIL'}}}"
                     for m in methods)


def fig_two(name, label, caption, ta, tb, ma, mb, xa, xb, ya, yb, ea="", eb="", xta="", xtb="", ycol=None):
    legend = []
    for m in ma + mb:
        if m not in legend:
            legend.append(m)
    pa = "\n".join(f"\\addplot[m {KEY[m]}] table[x=x,y={KEY[m]}]{{\\{ta}}};" for m in reversed(ma))
    pb = "\n".join(f"\\addplot[m {KEY[m]}] table[x=x,y={KEY[m]}]{{\\{tb}}};" for m in reversed(mb))
    text = f"""\\begin{{figure}}[!t]
\\centering
\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=11mm}}, vigil axis,
  width=0.52\\columnwidth, height=0.5\\columnwidth]
\\nextgroupplot[xlabel={{{xa}}}, ylabel={{{ya}}}, {xta} {ea}
  legend to name={name}Legend, legend columns=3, legend style={{/tikz/every even column/.append style={{column sep=3pt}}}}]
{legend_cmds(legend)}
{pa}
\\nextgroupplot[xlabel={{{xb}}}, ylabel={{{yb}}}, {xtb} {eb}]
{pb}
\\end{{groupplot}}
\\node[font=\\footnotesize] at ($(group c1r1.south)+(0,-11mm)$) {{(a)}};
\\node[font=\\footnotesize] at ($(group c2r1.south)+(0,-11mm)$) {{(b)}};
\\end{{tikzpicture}}\\\\[1mm]
\\pgfplotslegendfromname{{{name}Legend}}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{figure}}
"""
    (FIG / f"{name}.tex").write_text(text)


def fig_one(name, label, caption, table, methods, xlabel, ylabel, opts, legend_cols):
    plots = "\n".join(f"\\addplot[m {KEY[m]}] table[x=x,y={KEY[m]}]{{\\{table}}};" for m in reversed(methods))
    text = f"""\\begin{{figure}}[!t]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[vigil axis, height=0.46\\columnwidth, xlabel={{{xlabel}}}, ylabel={{{ylabel}}}, {opts}
  legend to name={name}Legend, legend columns={legend_cols}, legend style={{/tikz/every even column/.append style={{column sep=4pt}}}}]
{legend_cmds(methods)}
{plots}
\\end{{axis}}
\\end{{tikzpicture}}\\\\[0.5mm]
\\pgfplotslegendfromname{{{name}Legend}}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{figure}}
"""
    (FIG / f"{name}.tex").write_text(text)


def figures() -> None:
    pm = FIGMETHODS["persist"]
    fig_two("fig3_persistent", "fig:persist",
            "Persistent F1 attacks on IEEE 118: TPR at $\\alpha=0.01$ at the $k$-th attacked step of (a) step episodes and (b) ramps over 24 steps.",
            "tabEpStep", "tabEpRamp", pm, pm, "Steps since onset $k$", "Steps since onset $k$",
            "TPR at $\\alpha=0.01$", "TPR at $\\alpha=0.01$", "ymin=0, ymax=1.02,", "ymin=0, ymax=1.02,",
            "xtick={1,8,16,24},", "xtick={1,8,16,24},")
    cols = FIGMETHODS["sens"]
    fig_two("fig4_sensitivity", "fig:sens",
            "TPR at $\\alpha=0.01$ on IEEE 118 versus attack magnitude: (a) F1 with two targets; (b) F2.",
            "tabSensRho", "tabSensTau", cols, cols, "F1 magnitude $\\rho$", "F2 bound $\\tau$",
            "TPR at $\\alpha=0.01$", "TPR at $\\alpha=0.01$", "ymin=0, ymax=1.02,", "ymin=0, ymax=1.02,",
            "xtick={0.05,0.2,0.3,0.5}, xticklabels={0.05,0.2,0.3,0.5},", "xtick={0.1,0.3,0.5}, xticklabels={0.1,0.3,0.5},")
    meths = FIGMETHODS["chrono"]
    style = {"VIGIL": ("okVerm", "*", "o"), "VIGIL-linear": ("okBlue", "square*", "square")}
    chrono_plots = "\n".join(
        f"\\addplot[{style[m][0]}, solid, line width=1.1pt, mark={style[m][1]}] table[x=x,y={KEY[m]}f]{{\\tabChrono}};"
        f"\\addlegendentry{{{PLAIN[m]}, fixed}}\n"
        f"\\addplot[{style[m][0]}, dashed, line width=0.9pt, mark={style[m][2]}, mark options={{solid}}] table[x=x,y={KEY[m]}r]{{\\tabChrono}};"
        f"\\addlegendentry{{{PLAIN[m]}, rolling}}"
        for m in meths if m in style)
    sep = "legend style={/tikz/every even column/.append style={column sep=4pt}}"
    calib = f"""\\begin{{figure}}[!t]
\\centering
\\begin{{tikzpicture}}
\\begin{{loglogaxis}}[vigil axis, height=0.56\\columnwidth, xlabel={{Nominal level $\\alpha$}}, ylabel={{Empirical FPR (test)}},
  xmin=0.0008, xmax=0.13, ymin=0.0004, ymax=0.3, legend to name=calibLegendA, legend columns=2, {sep}]
\\addplot[name path=chi, draw=none, forget plot] table[x=alpha,y=chi]{{\\tabCalib}};
\\addplot[name path=clo, draw=none, forget plot] table[x=alpha,y=clo]{{\\tabCalib}};
\\addplot[gray!15, forget plot] fill between[of=chi and clo];
\\addplot[name path=hi, draw=none, forget plot] table[x=alpha,y=hi]{{\\tabCalib}};
\\addplot[name path=lo, draw=none, forget plot] table[x=alpha,y=lo]{{\\tabCalib}};
\\addplot[gray!35, forget plot] fill between[of=hi and lo];
\\addplot[black!60, thin, domain=0.0008:0.13, samples=2, forget plot] {{x}};
\\addplot[m vigil] table[x=alpha,y=conf]{{\\tabCalib}}; \\addlegendentry{{VIGIL, conformal}}
\\addplot[m vigilfix] table[x=alpha,y=trainq]{{\\tabCalib}}; \\addlegendentry{{VIGIL, training quantile}}
\\addplot[m bdd] table[x=alpha,y=bdd]{{\\tabCalib}}; \\addlegendentry{{BDD, $\\chi^2$ quantile}}
\\addplot[m gae] table[x=alpha,y=gae]{{\\tabCalib}}; \\addlegendentry{{CR-GAE, Gaussian rule}}
\\end{{loglogaxis}}
\\end{{tikzpicture}}\\\\[0.5mm]
\\pgfplotslegendfromname{{calibLegendA}}\\\\[0.5mm]
{{\\footnotesize (a)}}\\\\[2mm]
\\begin{{tikzpicture}}
\\begin{{axis}}[vigil axis, height=0.42\\columnwidth, xlabel={{Test week (October to December)}}, ylabel={{Weekly FPR}},
  scaled y ticks=false, yticklabel style={{/pgf/number format/fixed, /pgf/number format/precision=2}},
  ymin=0, xmin=0.5, xmax={len(read('chrono_weekly').week.unique()) + 0.5:.1f}, legend to name=calibLegendB, legend columns=2, {sep}]
\\addplot[black!60, thin, domain=0:20, samples=2, forget plot] {{0.01}};
{chrono_plots}
\\end{{axis}}
\\end{{tikzpicture}}\\\\[0.5mm]
\\pgfplotslegendfromname{{calibLegendB}}\\\\[0.5mm]
{{\\footnotesize (b)}}
\\caption{{False alarm calibration on IEEE 118: (a) empirical versus nominal FPR; (b) weekly FPR at $\\alpha=0.01$ on the chronological split.}}
\\label{{fig:calib}}
\\end{{figure}}
"""
    (FIG / "fig5_calibration.tex").write_text(calib)
    fig_one("fig6_loc_k", "fig:lock", "Localization F1 on IEEE 118 versus the number of F1 targets.",
            "tabLocK", FIGMETHODS["lock"], "Number of targets $k$", "Localization F1",
            "ymin=0, ymax=1.02, xmode=log, log basis x=2, xtick={1,2,4,8}, xticklabels={1,2,4,8},", 3)
    fig_one("fig7_loss", "fig:loss", "AUROC on IEEE 118 versus the telemetry loss rate.",
            "tabLoss", FIGMETHODS["loss"], "Loss rate $p$", "AUROC",
            "xtick={0,0.1,0.2,0.3}, xticklabels={0,0.1,0.2,0.3},", 4)


def write(out: Path, preview: bool = False) -> None:
    global GEN, FIG
    GEN, FIG = out / "generated", out / "figures"
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for step in (table_data, table_main, table_family, table_localization, table_persistent, table_ablation,
                 calibration_assets, operator_macros, misc_macros, table_efficiency, table_baselines, figures):
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            if not preview:
                raise
            print(f"preview: {step.__name__} skipped ({type(exc).__name__}: {exc})")
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items()))
    (GEN / "macros.tex").write_text("% Generated by scripts/10_build_paper_assets.py\n" + body + "\n")
    (GEN / "plotdata.tex").write_text("% Generated by scripts/10_build_paper_assets.py\n" + "\n".join(PLOT) + "\n")
    print(f"{len(MACROS)} macros")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=results_dir() / "latex",
                    help="folder that receives generated/ and figures/")
    ap.add_argument("--preview", action="store_true", help="skip the steps whose inputs are missing")
    args = ap.parse_args()
    write(args.out, args.preview)
