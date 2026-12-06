"""新しい 3 本（Kawasaki 2011、Handzel 2026 Graefes、Arshinoff 1992）で集中定数モデルを検証する。

係数は validate_lumped.py と同じ値で固定し、新しいデータに合わせ込まない。
  豚眼 K = 0.00606 /µL（Klados 2024）、C_d = ∞（隔膜が自由に動く側。P = P0·exp(K·ΔV)）
  ヒト K = 0.0495（Friedenwald、摘出眼）、0.0222（Dastiridou）、0.0290（Pallikaris）
Arshinoff 1992 は数値がないのでコードでは扱わない（output\\validation_new3.md に抽出だけ書く）。

実行（リポジトリ直下で）:
    $env:PYTHONIOENCODING='utf-8'
    python validate_new3.py
"""
import csv
import math
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
K_PIG = 0.00606
K_HUMAN = {"Friedenwald": 0.0495, "Dastiridou": 0.0222, "Pallikaris": 0.0290}
CMH2O = 0.73556  # mmHg / cmH2O


def load():
    d = {}
    for r in csv.DictReader(open(os.path.join(HERE, "validation_new3_data.csv"), encoding="utf-8")):
        d[(r["source"], r["group"], r["quantity"])] = (float(r["mean"]), float(r["sd"]), int(r["n"]))
    return d


def welch(a, b):
    (m1, s1, n1), (m2, s2, n2) = a, b
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    se = math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    t = stats.t.ppf(0.975, df)
    return m1 - m2, m1 - m2 - t * se, m1 - m2 + t * se, float(2 * stats.t.sf(abs(m1 - m2) / se, df))


def pool(gs):
    n = sum(g[2] for g in gs)
    m = sum(g[0] * g[2] for g in gs) / n
    ss = sum((g[2] - 1) * g[1] ** 2 + g[2] * (g[0] - m) ** 2 for g in gs)
    return m, math.sqrt(ss / (n - 1)), n


def t_logistic(pb, p0, f, c):
    """指数の P–V（P = P0 e^{KV}）＋線形の流入抵抗 R：dP/dt = (K/R)·P·(Pb − P)。
    P0 から Pb の割合 f に届く時間。c = R/K（mmHg·s）"""
    return c / pb * math.log((pb / p0 - 1) * f / (1 - f))


def main():
    d = load()
    L = []
    p = L.append
    K = "Kawasaki2011"

    # ---------- Kawasaki 実験 1：瓶の高さと平衡圧・到達時間 ----------
    hs = [45, 85, 145, 285]
    pb = {h: d[(K, f"{h}cm", "plateau_IOP")][0] for h in hs}
    tp = {h: d[(K, f"{h}cm", "t_plateau")] for h in hs}
    p("## Kawasaki 2011 実験 1（BSS の灌流、20 秒、閉じた眼）")
    p("| 瓶の高さ | 水頭（mmHg） | 平衡圧（実測） | 到達時間（実測、s） |")
    p("|---|---|---|---|")
    for h in hs:
        p(f"| {h} cm | {h * CMH2O:.1f} | {pb[h]:.1f} ± {d[(K, f'{h}cm', 'plateau_IOP')][1]:.1f} | {tp[h][0]:.1f} ± {tp[h][1]:.1f} |")
    p("")
    p("指数の P–V＋線形の抵抗では、到達時間 ∝ (R/K)/Pb·ln((Pb/P0−1)·f/(1−f))。R/K を 285 cm の 1 点で較正し、残る 3 点を予測した（K と R を別々には決めない）。")
    p("")
    p("| P0 | f | 45 cm 予測 | 85 cm 予測 | 145 cm 予測 | 45 cm の z |")
    p("|---|---|---|---|---|---|")
    pred_main = None
    for p0 in [3.0, 5.0, 8.0]:
        for f in [0.90, 0.95]:
            c = tp[285][0] / t_logistic(pb[285], p0, f, 1.0)
            pr = {h: t_logistic(pb[h], p0, f, c) for h in hs}
            z = (pr[45] - tp[45][0]) / (tp[45][1] / math.sqrt(10))
            if p0 == 5.0 and f == 0.95:
                pred_main = pr
            p(f"| {p0:.0f} | {f} | {pr[45]:.1f} | {pr[85]:.1f} | {pr[145]:.1f} | {z:+.0f} |")
    # 針だけの抵抗（仮定：27G、内径 0.21 mm、長さ 12.7 mm、水 1.0 mPa·s。管の抵抗は足さない＝下限）
    r_needle = 128 * 1.0e-3 * 12.7e-3 / (math.pi * (0.21e-3) ** 4) * 1e-9 / 133.322  # mmHg·s/µL
    p("")
    p(f"参考（仮定の多い下限）：27G・½ インチの針の Poiseuille 抵抗 {r_needle:.2f} mmHg·s/µL（針の長さ・内径・管は論文に記載なし）。"
      "この抵抗以上なら、実測の到達時間に要る K の下限（P0 5、f 0.95）は：")
    for h in hs:
        kmin = r_needle * math.log((pb[h] / 5.0 - 1) * 19) / (pb[h] * tp[h][0])
        p(f"- {h} cm：K ≥ {kmin:.4f} /µL（固定値 {K_PIG}）")
    p("")

    # ---------- Kawasaki 実験 2：OVD 0.4 mL → CCC → 液圧剥離 ----------
    ovds = ["OVD-A", "OVD-B", "OVD-C", "OVD-D", "OVD-E"]
    p("## Kawasaki 2011 実験 2（OVD 0.4 mL → CCC → 液圧剥離）")
    for p0 in [5.0, 10.0]:
        p(f"- 0.4 mL がすべて残った場合の静的な眼圧（初期 {p0:.0f} mmHg）：{p0 * math.exp(K_PIG * 400):.0f} mmHg。"
          "実測の液圧剥離前の眼圧は 3.6–4.3 mmHg（過充填は CCC までに失われた）")
    p("")
    p("| OVD | 液圧剥離前 | ピーク | ピークに要る保持量 ln(ピーク/前)/K（µL） | 注入した BSS 全量（µL） |")
    p("|---|---|---|---|---|")
    for o in ovds:
        i0, pk, bss = (d[(K, o, q)] for q in ["initial_IOP", "peak_IOP_hydrodissection", "BSS_injected"])
        p(f"| {o} | {i0[0]:.2f} ± {i0[1]:.2f} | {pk[0]:.1f} ± {pk[1]:.1f} | {math.log(pk[0] / i0[0]) / K_PIG:.0f} | {bss[0] * 1000:.0f} ± {bss[1] * 1000:.0f} |")
    tD = d[(K, "OVD-D example", "t_start_to_peak")][0]
    need = math.log(137.80 / 7.0) / K_PIG
    p("")
    p(f"- 図 4D の代表例：開始から約 {tD:.2f} s でピーク 137.8 mmHg（開始前 約 7 mmHg、図の読み取り）。"
      f"名目の注入速度 300 µL/s なら注入量は約 {300 * tD:.0f} µL。K = {K_PIG} で要る保持量は {need:.0f} µL"
      f"（漏れ 0 でも足りない）。名目どおりなら要る K は {math.log(137.80 / 7.0) / (300 * tD):.4f} /µL 以上")
    p("")

    # ---------- Handzel 2026 Graefes ----------
    H = "Handzel2026Graefes"
    p("## Handzel 2026 Graefes（ヒト 142 眼）")
    p("| 比較 | 差（mmHg、95%CI、Welch） | p |")
    p("|---|---|---|")
    rows_fig = []
    for lab, a, b in [("ACV <100 − ≥100", "ACV<100", "ACV>=100"), ("ACD <2.5 − ≥2.5", "ACD<2.5", "ACD>=2.5")]:
        for q in ["IOP_drop_CCC", "IOP_T1", "IOP_T2", "IOP_T3"]:
            w = welch(d[(H, a, q)], d[(H, b, q)])
            rows_fig.append((lab, q, w))
            p(f"| {lab}：{q} | {w[0]:+.1f}（{w[1]:+.1f}〜{w[2]:+.1f}） | {w[3]:.3f} |")
    p("")
    p("静的モデル（C_d = ∞、閉じた眼）での換算：CCC 中の流出量 = ln(T2/T3)/K（前房容積は式に入らない）。T2 は iCare の範囲外。")
    p("")
    p("| 群 | T2/T3 | 流出（Friedenwald / Pallikaris / Dastiridou、µL） |")
    p("|---|---|---|")
    for g in ["ACV<100", "ACV>=100", "ACD<2.5", "ACD>=2.5"]:
        t2, t3 = d[(H, g, "IOP_T2")][0], d[(H, g, "IOP_T3")][0]
        v = [math.log(t2 / t3) / K_HUMAN[k] for k in ["Friedenwald", "Pallikaris", "Dastiridou"]]
        p(f"| {g} | {t2:.1f}/{t3:.1f} | {v[0]:.0f} / {v[1]:.0f} / {v[2]:.0f} |")
    r = math.log(77.7 / 19.1) / math.log(81.0 / 17.2)
    p(f"\n小さい前房の流出 ÷ 大きい前房の流出 = {r:.2f}（K によらない）")
    p("")

    # 集団の同一性：図 4 の数値化と Int Ophthalmol Table 3、Fig 1 の n との整合、部分集合の可能性
    cells = ["HA RN", "HA UF", "HPMC RN", "HPMC UF", "SST RN", "SST UF"]
    io = {c: d[("Handzel2026IntOphthalmol", c, "IOP_drop_CCC")] for c in cells}
    fig4 = {c: d[(H, c, "IOP_drop_CCC_fig")][0] for c in cells}
    p("### 集団の同一性")
    p("| セル | Graefes 2026 図 4（数値化） | Int Ophthalmol Table 3 | Graefes 2026 図 1 の解析 n |")
    p("|---|---|---|---|")
    for c in cells:
        p(f"| {c} | {fig4[c]:.1f} | {io[c][0]:.1f}（n {io[c][2]}） | {d[(H, c, 'n_analyzed')][0]:.0f} |")
    p(f"\n図 4 と Int Ophthalmol の差の最大 {max(abs(fig4[c] - io[c][0]) for c in cells):.1f} mmHg（数値化の誤差 ±0.2 程度）。")
    p("")
    p("| OVD | 図 4 の平均を図 1 の n で重み付け | Graefes 2026 Table 3 の合計 | 261 眼から Graefes の群を除いた残り（n・平均・SD） |")
    p("|---|---|---|---|")
    for o in ["HA", "HPMC", "SST"]:
        cs = [f"{o} RN", f"{o} UF"]
        nn = [d[(H, c, "n_analyzed")][0] for c in cs]
        wm = sum(fig4[c] * n for c, n in zip(cs, nn)) / sum(nn)
        g = d[(H, o, "IOP_drop_CCC")]
        m_all, s_all, n_all = pool([io[c] for c in cs])
        n_r = n_all - g[2]
        m_r = (n_all * m_all - g[2] * g[0]) / n_r
        ss_r = (n_all - 1) * s_all ** 2 - ((g[2] - 1) * g[1] ** 2 + g[2] * (g[0] - m_all) ** 2) - n_r * (m_r - m_all) ** 2
        sd_r = math.sqrt(ss_r / (n_r - 1)) if ss_r > 0 else float("nan")
        p(f"| {o} | {wm:.1f} | {g[0]:.1f} ± {g[1]:.1f}（n {g[2]}） | {n_r}・{m_r:.1f}・{sd_r:.1f}（261 眼の {o}：{m_all:.1f} ± {s_all:.1f}、n {n_all}） |")
    p("\n残りの SD が実数で正なら、Graefes 2026 の群が 261 眼の部分集合であることと数値上は矛盾しない。")

    os.makedirs(OUT, exist_ok=True)
    print("\n".join(L))  # 表は output\validation_new3.md に転記した

    # ---------- 図 ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    a.errorbar(hs, [tp[h][0] for h in hs], yerr=[1.96 * tp[h][1] / math.sqrt(10) for h in hs], fmt="ks", capsize=3,
               label="observed (mean, 95% CI)")
    a.plot(hs, [pred_main[h] for h in hs], "o--", color="C1", mfc="white",
           label="exp. P-V + linear R, R/K fit at 285 cm\n(P0 5 mmHg, f 0.95)")
    a.axhline(20, color="gray", lw=0.7, ls=":")
    a.text(50, 20.8, "perfusion ended at 20 s", fontsize=7, color="gray")
    a.set(xlabel="bottle height (cm)", ylabel="time to plateau IOP (s)",
          title="A  Kawasaki 2011 exp. 1 (porcine, BSS)\nmodel calibrated at 285 cm, 45-145 cm predicted")
    a.legend(fontsize=7)
    a = ax[1]
    labs = []
    for i, (lab, q, w) in enumerate([r for r in rows_fig if r[1] in ("IOP_drop_CCC", "IOP_T3")]):
        a.errorbar(w[0], -i, xerr=[[w[0] - w[1]], [w[2] - w[0]]], fmt="o", color="C3" if q == "IOP_drop_CCC" else "C0", capsize=3)
        labs.append(f"{lab}: {'drop T2-T3' if q == 'IOP_drop_CCC' else 'T3'}")
    a.set_yticks([-i for i in range(len(labs))], labs, fontsize=8)
    a.axvline(0, color="k", lw=0.8)
    a.set(xlabel="difference, small minus large AC (mmHg, 95% CI)",
          title="B  Handzel 2026 Graefes (human)\nmodel at equal outflow: 0; red uses T2 > iCare range")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_new3.png"), dpi=150)
    print("出力:", os.path.join(OUT, "fig7_new3.png"))


if __name__ == "__main__":
    main()
