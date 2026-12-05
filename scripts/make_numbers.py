"""Turn results/*.json into results/numbers.tex: every number quoted in the paper, as LaTeX macros.

Nothing in the paper is typed by hand; tables and the figure \\input this file.
Usage (from release/): python scripts/make_numbers.py [--results DIR] [--extended DIR with the *.jsonl files of
run_extended.py (default: --results)]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from _common import RESULTS
from wqhwp.instances import INSTANCES, sk_instance, spins, energy
from wqhwp.quantize import quantize, magnitudes, level_sizes
from wqhwp.resources import tcount, TROT

med = lambda v: float(np.median(v))
NAMES = {12: "Twelve", 14: "Fourteen", 16: "Sixteen", 18: "Eighteen", 20: "Twenty", 22: "Twentytwo", 24: "Twentyfour"}


def resources_macros(rt):
    out = []
    NS, NT = (16, 32, 64, 128, 256), 64
    k16, k64, kinf = f"n{NT}_b2_B16", f"n{NT}_b2_B64", f"n{NT}_b2_BNone"
    out.append("\\providecommand{\\labPerTerm}{per-term (rounded $H$)}\\providecommand{\\labSandersPG}{Sanders direct + PG}"
               "\\providecommand{\\labValue}{\\textbf{value}}\\providecommand{\\labPlane}{plane}\\providecommand{\\labPG}{pg}")
    cons = [("PER_TERM_LP", k16, "\\labPerTerm"), ("S_DIRECT_PG_LP", k16, "\\labSandersPG"),
            ("VALUE", k16, "\\labValue, $B{=}16$"), ("PLANE", k16, "\\labPlane, $B{=}16$"),
            ("JOINT_PG", k16, "\\labPG, $B{=}16$"), ("VALUE", k64, "\\labValue, $B{=}64$"),
            ("PLANE", kinf, "\\labPlane, $B{=}\\infty$")]
    rows = []
    for c, key, label in cons:
        r, t, a = rt[key]["resources"][c]
        rows.append(f"{label} & {r:.0f} & {t:.0f} & {a:.0f} & {rt[key]['M1'][c]['red_Lp']:.1f} & "
                    f"{rt[key]['M2'][c]['red_Lp']:.1f}\\\\")
    out.append("\\newcommand{\\tabsanders}{" + "\n".join(rows) + "}")
    out += [f"\\newcommand{{\\sanN}}{{{NT}}}", f"\\newcommand{{\\sanL}}{{{NT * (NT - 1) // 2}}}",
            f"\\newcommand{{\\sanZero}}{{{100 * rt[k16]['zero_frac']:.0f}}}",
            f"\\newcommand{{\\sanBdir}}{{{rt[k16]['b_dir']}}}"]
    for B, tag in ((16, "s"), (64, "l")):
        for base, bt in (("red_Lp", "Lp"), ("red_L", "L")):
            v = [rt[f"n{n}_b2_B{B}"]["M1"]["VALUE"][base] for n in NS]
            out += [f"\\newcommand{{\\val{tag}{bt}min}}{{{min(v):.1f}}}", f"\\newcommand{{\\val{tag}{bt}max}}{{{max(v):.1f}}}"]
        anc = [rt[f"n{n}_b2_B{B}"]["resources"]["VALUE"][2] for n in NS]
        out += [f"\\newcommand{{\\val{tag}Amin}}{{{min(anc):.0f}}}", f"\\newcommand{{\\val{tag}Amax}}{{{max(anc):.0f}}}"]
    sd = [rt[f"n{n}_b2_B16"][m]["S_DIRECT_PG_LP"]["red_Lp"] for n in NS for m in ("M1", "M2")]
    out.append(f"\\newcommand{{\\sdMax}}{{{max(sd):.1f}}}")
    vp = [rt[f"n{n}_b2_B16"]["M1"]["VALUE"]["red_Lp"] / rt[f"n{n}_b2_B16"]["M1"]["PLANE"]["red_Lp"] for n in NS]
    out += [f"\\newcommand{{\\vpMin}}{{{min(vp):.2f}}}", f"\\newcommand{{\\vpMax}}{{{max(vp):.2f}}}"]
    for b, bw in ((2, "Qtwo"), (3, "Qthree")):
        vs = [rt[f"n{n}_b{b}_B16"]["M1"]["VALUE"] for n in (32, 64, 128, 256)]
        for key, tag in (("red_L", "TredLarge"), ("red_Lp", "TredRoundedLarge")):
            out.append(f"\\newcommand{{\\{tag}{bw}}}{{{min(v[key] for v in vs):.1f}\\text{{--}}{max(v[key] for v in vs):.1f}}}")
    return out


def preservation_macros(pr):
    out, ns = [], sorted({r["n"] for r in pr})
    rows = []
    for a, lab in (("Q1", "Q1"), ("Q2", "\\textbf{Q2}"), ("Q3", "Q3"), ("Q4", "Q4"),
                   ("CLUSTER_4", "CLUSTER$_4$"), ("GRID_4", "GRID$_4$")):
        fr = [np.mean([r["arms"][a]["preserved"] for r in pr if r["n"] == n]) for n in ns]
        rows.append(lab + " & " + f"{med([r['arms'][a]['eps'] for r in pr]):.2f}" + " & "
                    + " & ".join(f"{x:.2f}" for x in fr) + "\\\\")
        t = {"Q1": "Qone", "Q2": "Qtwo", "Q3": "Qthree", "Q4": "Qfour", "CLUSTER_4": "Cluster", "GRID_4": "Grid"}[a]
        out += [f"\\newcommand{{\\presMin{t}}}{{{min(fr):.2f}}}", f"\\newcommand{{\\presMax{t}}}{{{max(fr):.2f}}}",
                f"\\newcommand{{\\presLast{t}}}{{{fr[-1]:.2f}}}"]
    out.append("\\newcommand{\\tabpresrows}{" + "\n".join(rows) + "}")
    out.append("\\newcommand{\\tabpreshead}{" + " & ".join(f"${n}$" for n in ns) + "}")
    out.append("\\newcommand{\\tabprescnt}{" + ", ".join(str(sum(r["n"] == n for r in pr)) for n in ns) + "}")
    out += [f"\\newcommand{{\\presN}}{{{len(pr)}}}", f"\\newcommand{{\\presNmin}}{{{ns[0]}}}", f"\\newcommand{{\\presNmax}}{{{ns[-1]}}}"]
    return out


def tradeoff_macros(tr):
    S = {"Q1": "Qone", "Q2": "Qtwo", "Q3": "Qthree", "CLUSTER_4": "Cluster", "GRID_4": "Grid"}
    acc = {a: {"ell": [], "dr": [], "P": [], "eps": [], "lay": 0, "T": 0, "L": 0, "Lnz": 0, "anc": 0} for a in S}
    r0s, ns, gains = [], [], []
    for r in tr:
        edges, w = sk_instance(r["seed"], r["n"])
        f = -energy(spins(r["n"]), edges, w)
        r0 = (f.mean() - f.min()) / (f.max() - f.min())          # r of uniform sampling
        g = lambda a, p="3": r["arms"][a]["p"][p]["r"] - r0
        lay = 1 - g("EXACT", "2") / g("EXACT")
        r0s.append(r0); ns.append(r["n"]); gains.append(100 * (g("EXACT") - g("EXACT", "2")))
        for a in S:
            x = acc[a]
            ell = 1 - g(a) / g("EXACT")
            x["ell"].append(ell); x["lay"] += ell < lay
            x["dr"].append(100 * (g("EXACT") - g(a)))              # Delta r in % of the energy range
            x["eps"].append(r["arms"][a]["eps"])
            x["P"].append(r["arms"][a]["p"]["3"]["P_opt"] / r["arms"]["EXACT"]["p"]["3"]["P_opt"])
            if a.startswith("Q"):
                b = int(a[1:])
                mag, _ = magnitudes(w, b)
                T, pk = tcount([int((mag == v).sum()) for v in range(1, 2 ** b)], 16)
                assert T == r["arms"][a]["T_value_B16"]
                x["Lnz"] += int((mag > 0).sum())
            else:
                T, pk = tcount(level_sizes(quantize(a, w)), 16)
                x["Lnz"] += len(w)
            x["T"] += T; x["L"] += len(w); x["anc"] = max(x["anc"], pk)
    nsu = sorted(set(ns))
    out = []
    for a, tag in S.items():
        x = acc[a]
        P, dr = np.array(x["P"]), np.array(x["dr"])
        out += [f"\\newcommand{{\\epsMed{tag}}}{{{med(x['eps']):.2f}}}",
                f"\\newcommand{{\\nNeg{tag}}}{{{int((100 * np.asarray(x['ell']) < 0).sum())}}}",
                f"\\newcommand{{\\nBelowGain{tag}}}{{{x['lay']}}}",
                f"\\newcommand{{\\PretMed{tag}}}{{{np.median(P):.2f}}}",
                f"\\newcommand{{\\PretQone{tag}}}{{{np.quantile(P, 0.25):.2f}}}",
                f"\\newcommand{{\\PretQthree{tag}}}{{{np.quantile(P, 0.75):.2f}}}",
                f"\\newcommand{{\\Tred{tag}}}{{{x['L'] * TROT / x['T']:.2f}}}",
                f"\\newcommand{{\\TredRounded{tag}}}{{{x['Lnz'] * TROT / x['T']:.2f}}}",
                f"\\newcommand{{\\ancMax{tag}}}{{{x['anc']}}}",
                f"\\newcommand{{\\drMed{tag}}}{{{np.median(dr):.2f}}}",
                f"\\newcommand{{\\drNinety{tag}}}{{{np.quantile(dr, 0.9):.2f}}}",
                f"\\newcommand{{\\drMax{tag}}}{{{dr.max():.2f}}}"]
        for n, nt in ((n, NAMES[n]) for n in nsu):
            out.append(f"\\newcommand{{\\drMed{tag}{nt}}}{{{med([d for d, nn in zip(x['dr'], ns) if nn == n]):.2f}}}")
    out += [f"\\newcommand{{\\nInst}}{{{len(tr)}}}",
            "\\newcommand{\\instCounts}{" + ", ".join(str(ns.count(n)) for n in nsu) + "}",
            "\\newcommand{\\instSizes}{" + ", ".join(str(n) for n in nsu) + "}",
            f"\\newcommand{{\\layerGain}}{{{med(gains):.1f}}}", f"\\newcommand{{\\rUniform}}{{{med(r0s):.2f}}}"]
    ret = lambda r, a, k, p="3": r["arms"][a]["p"][p][k] / r["arms"]["EXACT"]["p"][p][k]
    D = [ret(r, "Q2", "P_opt") - ret(r, "CLUSTER_4", "P_opt") for r in tr]
    out += [f"\\newcommand{{\\pairWins}}{{{int(sum(d > 0 for d in D))}}}",
            f"\\newcommand{{\\pairN}}{{{len(D)}}}", f"\\newcommand{{\\pairMedDiff}}{{{float(np.median(D)):+.2f}}}"]
    # fit 1 - r_hat/r = c eps^2 through the origin, pooled over the rounded arms
    for p, name in (("1", "Pone"), ("2", "Ptwo"), ("3", "Pthree")):
        xs = np.array([r["arms"][a]["eps"] ** 2 for r in tr for a in S])
        ys = np.array([1 - ret(r, a, "r", p) for r in tr for a in S])
        c = (xs @ ys) / (xs @ xs)
        r2 = 1 - ((ys - c * xs) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
        out += [f"\\newcommand{{\\cFit{name}}}{{{c:.2f}}}", f"\\newcommand{{\\rsqFit{name}}}{{{r2:.2f}}}"]
        if p == "3":                     # sign changes and how the scatter around c eps^2 grows with eps
            res_ = ys - c * xs
            k = np.polyfit(np.log(np.sqrt(xs)), np.log(np.abs(res_) + 1e-12), 1)[0]
            out += [f"\\newcommand{{\\fitNeg}}{{{int((ys < 0).sum())}}}", f"\\newcommand{{\\fitPairs}}{{{len(ys)}}}",
                    f"\\newcommand{{\\residExp}}{{{k:.1f}}}"]
    rows = []
    for n in nsu:
        rn = [r for r in tr if r["n"] == n]
        cells = [f"{med([r['arms'][a]['p']['3']['r'] for r in rn]):.3f} & {med([r['arms'][a]['p']['3']['P_opt'] for r in rn]):.3f}"
                 for a in ("EXACT", "Q1", "Q2", "Q3")]
        rows.append(f"{n} & " + " & ".join(cells) + "\\\\")
    out.append("\\newcommand{\\tabAbsRows}{" + "\n".join(rows) + "}")
    return out

FAMILY = {"sk": "sk", "reg": "regular3"}
ARMTAG = {"Q1": "Qone", "Q2": "Qtwo", "Q3": "Qthree", "CLUSTER_4": "Cluster", "GRID_4": "Grid",
          "MAGKM_2": "MagTwo", "MAGKM_3": "MagThree", "PRUNE_2": "PruneTwo"}


def arm_macros(tr, prows, fam):
    """Per-arm summary at p = 3 for one instance family, macros \\<fam><Arm><Stat>, plus a table body \\<fam>ArmRows."""
    out, body = [], []
    for a in [a for a in tr[0]["arms"] if a != "EXACT"]:
        t = fam + ARMTAG[a]
        eps = [r["arms"][a]["eps"] for r in tr]
        dr = np.array([100 * (r["arms"]["EXACT"]["p"]["3"]["r"] - r["arms"][a]["p"]["3"]["r"]) for r in tr])
        P = [r["arms"][a]["p"]["3"]["P_opt"] / r["arms"]["EXACT"]["p"]["3"]["P_opt"] for r in tr]
        pres = sum(x["preserved"] for x in prows if x["arm"] == a)
        if a.startswith(("Q", "MAGKM")):
            T = sum(r["arms"][a]["T_value_B16"] for r in tr)
        elif a.startswith("PRUNE"):                                  # per-term rotations on the kept edges
            T = sum(r["arms"][a]["L_nz"] * TROT for r in tr)
        else:                                                        # one group per signed level, no sign absorption
            T = sum(tcount(level_sizes(quantize(a, INSTANCES[FAMILY[fam]](r["seed"], r["n"])[1])), 16)[0] for r in tr)
        tred = f"{sum(r['L'] for r in tr) * TROT / T:.2f}"
        zero = 1 - sum(r["arms"][a].get("L_nz", r["L"]) for r in tr) / sum(r["L"] for r in tr)
        vals = {"Eps": f"{med(eps):.2f}", "Dr": f"{np.median(dr):.2f}", "DrNinety": f"{np.quantile(dr, 0.9):.2f}",
                "Pret": f"{med(P):.2f}", "Pres": str(pres), "Tred": tred, "Zero": f"{100 * zero:.0f}"}
        out += [f"\\newcommand{{\\{t}{k}}}{{{v}}}" for k, v in vals.items()]
        body.append(f"{a.replace('_', '$_{') + '}$' if '_' in a else a} & {vals['Eps']} & {vals['Zero']} & {tred} & "
                    f"{vals['Dr']} & {vals['DrNinety']} & {vals['Pret']} & {pres}/{len(tr)}\\\\")
    xs = np.array([r["arms"][a]["eps"] ** 2 for r in tr for a in r["arms"] if a != "EXACT"])
    ys = np.array([1 - r["arms"][a]["p"]["3"]["r"] / r["arms"]["EXACT"]["p"]["3"]["r"] for r in tr for a in r["arms"] if a != "EXACT"])
    c = (xs @ ys) / (xs @ xs)
    out += ["\\newcommand{\\" + fam + "ArmRows}{" + "\n".join(body) + "}",
            f"\\newcommand{{\\{fam}cFit}}{{{c:.2f}}}",
            f"\\newcommand{{\\{fam}rsqFit}}{{{1 - ((ys - c * xs) ** 2).sum() / ((ys - ys.mean()) ** 2).sum():.2f}}}",
            f"\\newcommand{{\\{fam}N}}{{{len(tr)}}}"]
    loss = lambda r, a: 100 * (r["arms"]["EXACT"]["p"]["3"]["r"] - r["arms"][a]["p"]["3"]["r"])
    for a, ref, tag in (("MAGKM_2", "Q2", "Two"), ("MAGKM_3", "Q3", "Three")):   # paired: MAGKM_b against Q_b
        d = [loss(r, a) - loss(r, ref) for r in tr]
        out += [f"\\newcommand{{\\{fam}MagWins{tag}}}{{{sum(x < 0 for x in d)}}}",
                f"\\newcommand{{\\{fam}MagDiff{tag}}}{{{med(d):+.2f}}}".replace("-0.00", "0.00").replace("+0.00", "0.00")]
    share = med([loss(r, "PRUNE_2") for r in tr]) / med([loss(r, "Q2") for r in tr])
    out.append(f"\\newcommand{{\\{fam}PruneShare}}{{{100 * share:.0f}}}")
    return out


# ------------------------------------------------------------------------------------------------------------------
# Follow-up analyses: equal T budget, deeper circuits, more weight families, coarse synthesis, synthesis precision,
# optimizer noise, uncomputation cost. Inputs: tradeoff*.json, noise_exact.json and the *.jsonl files of
# run_extended.py. A missing n = 20 file gives placeholder macros (red "??") so that the paper still compiles.
# ------------------------------------------------------------------------------------------------------------------
WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
PENDING = "\\textcolor{red}{??}"
nc = lambda name, val: f"\\newcommand{{\\{name}}}{{{val}}}"
pct = lambda v, q: float(np.quantile(v, q))


def layer_T(inst, arm):
    """M1 T-count of one phase-separator layer (VALUE, B = 16 for rounded arms; per-term rotation for EXACT)."""
    return inst["L"] * TROT if arm == "EXACT" else inst["arms"][arm]["T_value_B16"]


def equal_budget_macros(tr, fam):
    """b-bit rounding at p = 3 against exact weights at p = 1 and p = 2 (tradeoff json, p <= 3).
    Cost = cumulative T-count in units of one exact-weight layer; 'Mx' adds the mixer (n R_x rotations per layer)."""
    out = []
    for mixer, mt in ((False, "Ps"), (True, "Mx")):
        for arm, bt in (("Q2", "Two"), ("Q3", "Three")):
            t = f"eb{fam}{bt}{mt}"
            cost = []
            for i in tr:
                m = TROT * i["n"] if mixer else 0
                cost.append(3 * (layer_T(i, arm) + m) / (layer_T(i, "EXACT") + m))
            out.append(nc(t + "Cost", f"{med(cost):.2f}"))
            for pe in (1, 2):
                cheaper = sum(c <= pe + 1e-12 for c in cost)
                d = [100 * (i["arms"][arm]["p"]["3"]["r"] - i["arms"]["EXACT"]["p"][str(pe)]["r"]) for i in tr]
                out += [nc(t + "Cheaper" + WORD[pe], cheaper), nc(t + "Wins" + WORD[pe], sum(x > 0 for x in d)),
                        nc(t + "Diff" + WORD[pe], f"{med(d):.1f}"), nc(t + "Min" + WORD[pe], f"{min(d):.1f}")]
    out.append(nc(f"eb{fam}N", len(tr)))
    return out


def deep_macros(tr, ext):
    """Deeper circuits (deep_n*.jsonl, p = 4..6, continuing the p <= 3 chains of tradeoff.json).
    Dominance test: the rounded circuit at depth p costs c exact-weight layers; it is compared with the exact-weight
    circuit of depth ceil(c), which costs at least as much. Only instances with every depth of every arm are used."""
    deep = {}
    for f in sorted(ext.glob("deep_n*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line); n, idx, arm, p = r["key"]; deep[(n, idx, arm, p)] = r
    T = {(i["n"], i["idx"]): i for i in tr}
    arms = ("EXACT", "Q2", "Q3")
    full = lambda P: [k for k in T if all((k[0], k[1], a, p) in deep for a in arms for p in range(4, P + 1))]
    pmax = max([P for P in range(4, 7) if full(P) and len(full(P)) == len(full(4))], default=3)
    keys = full(pmax) if pmax > 3 else list(T)
    r_of = lambda k, a, p: T[k]["arms"][a]["p"][str(p)]["r"] if p <= 3 else deep[(k[0], k[1], a, p)]["r"]
    sizes = sorted({k[0] for k in keys})
    out = [nc("deepN", len(keys)), nc("deepPmax", pmax), nc("deepSizes", ", ".join(map(str, sizes))),
           nc("deepNmax", sizes[-1])]
    for mixer, mt in ((False, "Ps"), (True, "Mx")):
        for arm, bt in (("Q2", "Two"), ("Q3", "Three")):
            t = f"deep{bt}{mt}"
            wins = cnt = wins3 = cnt3 = 0; meds, costs = [], []
            for p in range(2, pmax + 1):
                d, cp = [], []
                for k in keys:
                    m = TROT * T[k]["n"] if mixer else 0
                    c = p * (layer_T(T[k], arm) + m) / (layer_T(T[k], "EXACT") + m)
                    pe = math.ceil(c - 1e-9)
                    cp.append(c)
                    if pe > pmax:
                        continue
                    d.append(100 * (r_of(k, arm, p) - r_of(k, "EXACT", pe)))
                wins += sum(x > 0 for x in d); cnt += len(d); costs.append(med(cp))
                out.append(nc(t + WORD[p], f"{med(d):.1f}" if d else "--"))
                if p >= 3:
                    meds.append(med(d)); wins3 += sum(x > 0 for x in d); cnt3 += len(d)
            out += [nc(t + "Wins", wins), nc(t + "Count", cnt), nc(t + "WinsUp", wins3), nc(t + "CountUp", cnt3), nc(t + "Lo", f"{min(meds):.1f}"),
                    nc(t + "Hi", f"{max(meds):.1f}"), nc(t + "CostMax", f"{costs[-1]:.2f}")]
    return out


FAMLAB = {"sk": "SK, Gaussian", "reg": "3-regular, uniform", "tf": "complete, Student-$t_5$",
          "lu": "complete, log-uniform"}


def family_rows(insts, fam):
    """One row per bit width for a weight family. insts: list of {L, n, arms: {arm: {p: {p: {r, P_opt}}, eps, L_nz,
    T}}}. Returns macros \\g<Fam><Bits><Stat> and table rows."""
    out, rows = [], []
    F = fam.capitalize()
    for arm, bt in (("Q1", "One"), ("Q2", "Two"), ("Q3", "Three"), ("MAGKM_2", "MagTwo"), ("MAGKM_3", "MagThree")):
        if not all(arm in i["arms"] for i in insts):
            continue
        A = lambda i: i["arms"][arm]
        dr = np.array([100 * (i["arms"]["EXACT"]["p"]["3"]["r"] - A(i)["p"]["3"]["r"]) for i in insts])
        eps = med([A(i)["eps"] for i in insts])
        zero = 100 * (1 - sum(A(i)["L_nz"] for i in insts) / sum(i["L"] for i in insts))
        tred = sum(i["L"] for i in insts) * TROT / sum(A(i)["T"] for i in insts)
        pret = med([A(i)["p"]["3"]["P_opt"] / i["arms"]["EXACT"]["p"]["3"]["P_opt"] for i in insts])
        wins = sum(A(i)["p"]["3"]["r"] > i["arms"]["EXACT"]["p"]["2"]["r"] and 3 * A(i)["T"] <= 2 * i["L"] * TROT
                   for i in insts)
        t = f"g{F}{bt}"
        out += [nc(t + "Eps", f"{eps:.2f}"), nc(t + "Zero", f"{zero:.0f}"), nc(t + "Tred", f"{tred:.1f}"),
                nc(t + "Dr", f"{np.median(dr):.2f}"), nc(t + "DrNinety", f"{pct(dr, 0.9):.2f}"),
                nc(t + "Pret", f"{pret:.2f}"), nc(t + "Wins", wins)]
        if arm.startswith("Q"):
            b = int(arm[1:])
            first = f"\\multirow{{3}}{{*}}{{{FAMLAB[fam]}}}" if b == 1 else ""
            rows.append(f"{first} & {b} & {eps:.2f} & {zero:.0f} & {tred:.1f} & {np.median(dr):.2f} & "
                        f"{pct(dr, 0.9):.2f} & {pret:.2f} & {wins}/{len(insts)}\\\\")
    out.append(nc(f"g{F}N", len(insts)))
    return out, rows


def from_tradeoff(tr):
    return [{"L": i["L"], "n": i["n"], "arms": {a: {"p": v["p"], "eps": v.get("eps", 0.0), "L_nz": v.get("L_nz", i["L"]),
                                                     "T": v.get("T_value_B16", i["L"] * TROT)}
                                                 for a, v in i["arms"].items()}} for i in tr]


def from_chain(path, fam=None):
    """families.jsonl / sk_n20.jsonl lines (key [family, n, idx, arm, p]) -> instance dicts as in from_tradeoff."""
    D = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line); f, n, idx, arm, p = r["key"]
            if fam is None or f == fam:
                D.setdefault((n, idx), {"L": r["L"], "n": n, "arms": {}})["arms"].setdefault(
                    arm, {"p": {}, "eps": r["eps"], "L_nz": r["L_nz"], "T": r["T_layer"]})["p"][str(p)] = r
    return [i for i in D.values() if all(len(a["p"]) == 3 for a in i["arms"].values())]


def coarse_synthesis_macros(tr, path):
    """coarse_synthesis.jsonl: per-term rotation of the original weights with a uniform phase error |dphi| <= 2 delta per rotation
    (diagonal model). Delta of equal quality with b-bit rounding, and the T-count of that baseline vs. VALUE."""
    T = {(i["n"], i["idx"]): i for i in tr}
    E = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line); n, idx, d = r["key"]; E.setdefault((n, idx), {})[d] = r["r"]
    deltas = sorted(next(iter(E.values())))
    out = []
    for j, d in enumerate(deltas):
        v = [100 * (T[k]["arms"]["EXACT"]["p"]["3"]["r"] - med(E[k][d])) for k in E]
        out.append(nc("csDr" + "ABCDEFGH"[j], f"{med(v):.2f}"))
    out.append(nc("csDeltas", ", ".join(f"{d:g}" for d in deltas)))
    for arm, bt in (("Q2", "Two"), ("Q3", "Three")):
        ratios, deq, ns = [], [], []
        for k, x in E.items():
            t = T[k]["arms"]; r0 = t["EXACT"]["p"]["3"]["r"]
            target = 100 * (r0 - t[arm]["p"]["3"]["r"])
            curve = [(d, 100 * (r0 - med(x[d]))) for d in deltas]
            if target <= curve[0][1]:
                de = deltas[0]
            elif target >= curve[-1][1]:
                de = deltas[-1]
            else:
                for (d1, a1), (d2, a2) in zip(curve, curve[1:]):
                    if a1 <= target <= a2:
                        f = (target - a1) / (a2 - a1) if a2 > a1 else 0
                        de = math.exp(math.log(d1) + f * (math.log(d2) - math.log(d1))); break
            deq.append(de); ns.append(k[0])
            ratios.append(T[k]["L"] * math.ceil(3 * math.log2(1 / de)) / t[arm]["T_value_B16"])
        t = "cs" + bt
        out += [nc(t + "Delta", f"{med(deq):.3f}"), nc(t + "Trot", math.ceil(3 * math.log2(1 / med(deq)))),
                nc(t + "Ratio", f"{med(ratios):.2f}"), nc(t + "RatioLo", f"{pct(ratios, 0.25):.2f}"),
                nc(t + "RatioHi", f"{pct(ratios, 0.75):.2f}"), nc(t + "Above", sum(x > 1 for x in ratios)),
                nc(t + "N", len(ratios))]
        for n in sorted(set(ns)):
            out.append(nc(t + "Ratio" + NAMES[n], f"{med([x for x, m in zip(ratios, ns) if m == n]):.2f}"))
    return out


def synthesis_macros(tr):
    """b = 2, VALUE (B = 16) against per-term rotation of the original weights when both use the same synthesis
    precision delta; and the M1 reduction when each temporary AND is uncomputed with a Toffoli (8 T instead of 4)."""
    from wqhwp.resources import value_count
    out, cnt = [], {}
    for i in tr:
        w = sk_instance(i["seed"], i["n"])[1]
        for b in (1, 2, 3):
            cnt[(i["n"], i["idx"], b)] = (len(w),) + value_count(magnitudes(w, b)[0], b, 16)[:2]
    for d, tag in ((1e-2, "A"), (1e-3, "B"), (1e-4, "C"), (1e-6, "D")):
        tr_ = math.ceil(3 * math.log2(1 / d))
        v = [L * tr_ / (rot * tr_ + 4 * tof) for (n, idx, b), (L, rot, tof) in cnt.items() if b == 2]
        out.append(nc("synRed" + tag, f"{med(v):.1f}"))
    drops = []
    for b in (1, 2, 3):
        C = [x for (n, idx, bb), x in cnt.items() if bb == b]
        m1 = sum(L for L, _, _ in C) * TROT / sum(rot * TROT + 4 * tof for _, rot, tof in C)
        m1u = sum(L for L, _, _ in C) * TROT / sum(rot * TROT + 8 * tof for _, rot, tof in C)
        out.append(nc("uncomp" + WORD[b], f"{m1u:.2f}")); drops.append(100 * (1 - m1u / m1))
    out += [nc("uncompDropLo", f"{min(drops):.0f}"), nc("uncompDropHi", f"{max(drops):.0f}")]
    return out


def noise_macros(tr, noise):
    """Two re-optimizations of EXACT from independent random starts (noise_exact.json)."""
    T = {(i["n"], i["idx"]): i for i in tr}
    d, best = [], {}
    for x in noise:
        t = T[(x["n"], x["idx"])]["arms"]
        for rep in x["replicas"].values():
            d.append(100 * abs(t["EXACT"]["p"]["3"]["r"] - rep["3"]["r"]))
        best[(x["n"], x["idx"])] = max([t["EXACT"]["p"]["3"]["r"]] + [rep["3"]["r"] for rep in x["replicas"].values()])
    out = [nc("noiseRuns", len(d)), nc("noiseChanged", sum(v >= 1e-4 for v in d)), nc("noiseMax", f"{max(d):.1f}")]
    for arm, bt in (("Q2", "Two"), ("Q3", "Three")):
        db = [100 * (best[k] - T[k]["arms"][arm]["p"]["3"]["r"]) for k in best]
        out += [nc("noiseDr" + bt, f"{med(db):.2f}"), nc("noiseNeg" + bt, sum(v < 0 for v in db))]
    return out


def followup_macros(res, ext):
    tr = json.loads((res / "tradeoff.json").read_text())["instances"]
    out = ["% ---- follow-up analyses (equal T budget, extended experiments, synthesis precision, optimizer noise)"]
    out += equal_budget_macros(tr, "Sk")
    reg = None
    if (res / "tradeoff_regular3.json").exists():
        reg = json.loads((res / "tradeoff_regular3.json").read_text())["instances"]
        out += equal_budget_macros(reg, "Reg")
    out += deep_macros(tr, ext)
    rows = []
    for fam, insts in (("sk", from_tradeoff(tr)), ("reg", from_tradeoff(reg) if reg else None),
                       ("tf", from_chain(ext / "families.jsonl", "t5") if (ext / "families.jsonl").exists() else None),
                       ("lu", from_chain(ext / "families.jsonl", "logu") if (ext / "families.jsonl").exists() else None)):
        if insts:
            o, r = family_rows(insts, fam); out += o
            rows += (["\\midrule"] if rows else []) + r
    out.append("\\newcommand{\\famRows}{" + "\n".join(rows) + "}")
    e4 = ext / "sk_n20.jsonl"
    E4 = from_chain(e4) if e4.exists() else []
    if E4:
        o, _ = family_rows(E4, "nt"); out += o
        out.append(nc("eFourSize", E4[0]["n"]))
    else:
        out += [nc(f"gNt{bt}{s}", PENDING) for bt in ("Two", "Three")
                for s in ("Eps", "Zero", "Tred", "Dr", "DrNinety", "Pret", "Wins")] + [nc("gNtN", PENDING),
                                                                                       nc("eFourSize", "20")]
    if (ext / "coarse_synthesis.jsonl").exists():
        out += coarse_synthesis_macros(tr, ext / "coarse_synthesis.jsonl")
    out += synthesis_macros(tr)
    if (res / "noise_exact.json").exists():
        out += noise_macros(tr, json.loads((res / "noise_exact.json").read_text())["instances"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--extended", default=None, help="directory with the *.jsonl files of run_extended.py (default: --results)")
    args = ap.parse_args()
    res = Path(args.results)
    ext = Path(args.extended) if args.extended else res
    J = lambda f: json.loads((res / f).read_text())
    out = ["% GENERATED by scripts/make_numbers.py from results/*.json -- do not edit."]
    out += resources_macros(J("resources.json")["table"])
    out += preservation_macros(J("preservation.json")["instances"])
    out += tradeoff_macros(J("tradeoff.json")["instances"])
    v = J("verify.json")
    out += [f"\\newcommand{{\\verN}}{{{v['n_configs']}}}", f"\\newcommand{{\\verOK}}{{{sum(r['ok'] for r in v['rows'])}}}",
            "\\newcommand{\\verErr}{" + f"{v['max_phase_error']:.0e}".replace("e-", "\\times10^{-") + "}}"]
    rows = J("preservation_tradeoff.json")["rows"]
    orig = ("Q1", "Q2", "Q3", "CLUSTER_4", "GRID_4")          # arms of the main comparison
    for sel, tag in ((orig, "All"), (("Q2",), "Qtwo")):
        R = [x for x in rows if x["arm"] in sel]
        P = [x["P_ret"] for x in R if x["preserved"]]
        N = [x["P_ret"] for x in R if not x["preserved"]]
        out += [f"\\newcommand{{\\PretPreserved{tag}}}{{{med(P):.2f}}}",
                f"\\newcommand{{\\PretNotPreserved{tag}}}{{{med(N):.2f}}}",
                f"\\newcommand{{\\nPreserved{tag}}}{{{len(P)}}}",
                f"\\newcommand{{\\nNotPreserved{tag}}}{{{len(N)}}}",
                f"\\newcommand{{\\nPairs{tag}}}{{{len(R)}}}"]
    out += arm_macros(J("tradeoff.json")["instances"], rows, "sk")
    if (res / "tradeoff_regular3.json").exists():
        out += arm_macros(J("tradeoff_regular3.json")["instances"], J("preservation_tradeoff_regular3.json")["rows"], "reg")
    out += followup_macros(res, ext)
    (res / "numbers.tex").write_text("\n".join(out) + "\n")
    print("wrote", res / "numbers.tex", len(out), "lines")


if __name__ == "__main__":
    main()
