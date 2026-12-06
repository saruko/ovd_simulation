"""集中定数モデル（lumped_model.py）を公表データで検証する。

主張：前嚢を押す力（隔膜をはさむ圧差）と前房深度は過充填量（前房圧）で決まり、OVD の種類によらない。

方針：自由なパラメータ（隔膜のコンプライアンス C_d、前房深度への換算係数 g）は 1 つのデータで決め、
ほかのデータは予測として当てる。豚眼の眼球剛性は Klados 2024 で固定し、合わせ込まない。
抽出した数値と出典は validation_data.csv。

実行（リポジトリ直下で）:
    $env:PYTHONIOENCODING='utf-8'
    python validate_lumped.py
出力：tools\\ovd_simulation\\output\\fig5_validation.png・validation.md・validation.json
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats
from scipy.optimize import brentq, least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lumped_model as lm  # noqa: E402  （パラメータはこのスクリプト側で上書きする）
import matplotlib.pyplot as plt  # noqa: E402  （lumped_model が Agg を設定済み）

plt.rcParams["font.family"] = "DejaVu Sans"
OUT = os.path.join(HERE, "output")

# ---------------- 固定する係数（合わせ込まない） ----------------
K_PIG = 0.00606        # 豚眼、自然対数の Friedenwald 係数 /µL（Klados 2024 Table 2、0–200 µL）
PHI = 0.10             # 角膜の分担（README と同じ。豚眼では角膜の曲率が眼圧で変わらない：0.02 で感度）
P_FLOOR = 1.0          # 初期眼圧 0 mmHg の群の後方圧の下限（Friedenwald は 0 で特異。0.5・3 で感度）
K_HUMAN = {"Friedenwald 1937 (Schiotz)": lm.K,   # 0.0495
           "Dastiridou 2013 (manometry)": 0.0222,
           "Pallikaris 2005 (manometry)": math.log(10) * 0.0126}
G_README = 2.0 / (math.pi * lm.R_DOME ** 2)     # 0.0314 mm/µL（放物面、半径 4.5 mm）
V_AC_LIST = [110, 126, 140, 157, 196]           # µL（文献の白内障年齢 110–140、README 157、Watanabe 196）


def load_data():
    rows = list(csv.DictReader(open(os.path.join(HERE, "validation_data.csv"), encoding="utf-8")))
    d = {}
    for r in rows:
        d[(r["source"], r["group"], r["quantity"])] = (float(r["mean"]), float(r["sd"]), int(r["n"]))
    return d


# ---------------- モデル（豚眼・ヒト共通の 2 区画） ----------------
def x_open(p_i, p_a, cd, k, phi=PHI):
    """前房が開いていて前房圧 p_a が決まっているとき、隔膜の前方移動体積 x (µL)。

    後方は初期圧 p_i から Friedenwald：P_p = p_i·exp(−K x/(1−φ))。隔膜：x = C_d (P_p − p_a)。
    lumped_model._x_of_pa と同じ式（P0 = p_i）。括弧を広くとるため自前で解く。
    """
    p_i = max(p_i, P_FLOOR)
    kp = k / (1 - phi)
    if math.isinf(cd):
        return math.log(p_i / p_a) / kp
    f = lambda x: x - cd * (p_i * math.exp(min(-kp * x, 700.0)) - p_a)
    return brentq(f, -cd * p_a - 1.0, cd * p_i + 1.0, xtol=1e-10)


def closed_static(w, p0, cd, k, phi=PHI):
    """閉じた眼で前房の内容量を w µL 増やしたときの (P_a, P_p, x)。lumped_model.solve_static と同じ式"""
    kp = k / (1 - phi)
    if math.isinf(cd):
        pa = p0 * math.exp(k * w)
        return pa, pa, -(1 - phi) / k * math.log(pa / p0)
    pa_of = lambda x: p0 * math.exp(-kp * x) - x / cd
    w_of = lambda x: (phi / k) * math.log(pa_of(x) / p0) - x
    x_hi = brentq(lambda x: pa_of(x) - 1e-3, -1.0, 5000.0)
    x_lo = brentq(lambda x: pa_of(x) - 1e4, -3000.0, 0.0)
    x = brentq(lambda x: w_of(x) - w, x_lo, x_hi, xtol=1e-10)
    return pa_of(x), p0 * math.exp(-kp * x), x


def check_against_lumped():
    """自前の解法が lumped_model と一致することの検算（ヒトの既定値）"""
    lm.P0, lm.K = 24.4, math.log(10) * 0.0215
    err = []
    for w in [5.0, 15.9, 30.0]:
        for cd in [0.5, 2.0]:
            a = lm.solve_static(w, cd, PHI)
            b = closed_static(w, 24.4, cd, lm.K)
            err.append(max(abs(a[0] - b[0]), abs(a[2] - b[2])))
            xa = lm._x_of_pa(a[0], cd, PHI)
            err.append(abs(xa - x_open(24.4, a[0], cd, lm.K)))
    return max(err)


# ---------------- 豚眼の観測（開いた前房） ----------------
def porcine_obs(d):
    obs = []
    for p_i in [0, 10, 20, 30, 40]:
        g = f"initIOP{p_i}"
        ma, sa, na = d[("Holmen2001", g, "ACD_after_overfill")]
        mb, sb, nb = d[("Holmen2001", g, "ACD_before")]
        pa, spa, npa = d[("Holmen2001", g, "IOP_after_overfill")]
        obs.append(dict(id=f"H01_{p_i}", src="Holmen 2001", p_i=float(p_i), p_a=pa, p_a_se=spa / math.sqrt(npa),
                        dacd=ma - mb, se=math.sqrt(sa ** 2 / na + sb ** 2 / nb), sd=math.sqrt(sa ** 2 + sb ** 2),
                        label=f"Holmen01 init {p_i}"))
    for sys_ in ["UVCS", "CAS"]:
        drop, sdrop, _ = d[("Suzuki2026", sys_, "IOP_baseline_minus_min")]
        rate, _, _ = d[("Suzuki2026", sys_, "IOP_reduction_rate")]
        dacd, sd, n = d[("Suzuki2026", sys_, "ACD_change")]
        base = drop / (rate / 100.0)
        obs.append(dict(id=f"SU_{sys_}", src="Suzuki 2026", p_i=base, p_a=base - drop, p_a_se=sdrop / math.sqrt(n),
                        dacd=-dacd, se=sd / math.sqrt(n), sd=sd, label=f"Suzuki26 {sys_}"))
    return obs


def predict(o, cd, g, k=K_PIG, phi=PHI):
    return -g * x_open(o["p_i"], o["p_a"], cd, k, phi)


def fit(obs_cal, fix_g=None, k=K_PIG, phi=PHI):
    """較正点で C_d（と g）を最小二乗。残差は SE で割る"""
    def res(th):
        cd = math.exp(th[0])
        g = fix_g if fix_g is not None else math.exp(th[1])
        return [(predict(o, cd, g, k, phi) - o["dacd"]) / o["se"] for o in obs_cal]
    x0 = [math.log(2.0)] + ([] if fix_g is not None else [math.log(0.01)])
    best = None
    for c0 in [0.3, 2.0, 20.0]:
        for g0 in ([None] if fix_g is not None else [0.003, 0.01, 0.03]):
            th0 = [math.log(c0)] + ([] if g0 is None else [math.log(g0)])
            r = least_squares(res, th0, bounds=([math.log(1e-3)] + ([] if fix_g else [math.log(1e-4)]),
                                                 [math.log(1e3)] + ([] if fix_g else [math.log(1.0)])))
            if best is None or r.cost < best.cost:
                best = r
    cd = math.exp(best.x[0])
    g = fix_g if fix_g is not None else math.exp(best.x[1])
    return cd, g, float(2 * best.cost)


SCHEMES = [
    ("S1", "Holmen01 init 0 & 40", ["H01_0", "H01_40"], None),
    ("S2", "Holmen01 all 5", ["H01_0", "H01_10", "H01_20", "H01_30", "H01_40"], None),
    ("S3", "Suzuki26 UVCS & CAS", ["SU_UVCS", "SU_CAS"], None),
    ("S4", "Holmen01 init 10 & 30", ["H01_10", "H01_30"], None),
    ("S5", "Suzuki26 CAS, g from AC radius 6.8 mm", ["SU_CAS"], 2.0 / (math.pi * 6.8 ** 2)),
]


def run_schemes(obs, k=K_PIG, phi=PHI):
    out = []
    byid = {o["id"]: o for o in obs}
    for sid, desc, cal_ids, fix_g in SCHEMES:
        cd, g, chi2 = fit([byid[i] for i in cal_ids], fix_g, k, phi)
        pts = []
        for o in obs:
            p = predict(o, cd, g, k, phi)
            z = (p - o["dacd"]) / o["se"]
            pts.append(dict(id=o["id"], role="calibration" if o["id"] in cal_ids else "prediction",
                            obs=o["dacd"], se=o["se"], sd=o["sd"], pred=p, z=z,
                            verdict=("calibration" if o["id"] in cal_ids else
                                     ("agree (|z|<=2)" if abs(z) <= 2 else
                                      ("within 1 SD" if abs(p - o["dacd"]) <= o["sd"] else "disagree")))))
        r_eff = math.sqrt(2.0 / (math.pi * g))
        out.append(dict(scheme=sid, calibrated_on=desc, C_d=cd, g_mm_per_uL=g, R_paraboloid_equiv_mm=r_eff,
                        chi2_cal=chi2, points=pts))
    return out


# ---------------- 統計（群の要約値から） ----------------
def pool(groups):
    n = sum(g[2] for g in groups)
    m = sum(g[0] * g[2] for g in groups) / n
    ss = sum((g[2] - 1) * g[1] ** 2 + g[2] * (g[0] - m) ** 2 for g in groups)
    return m, math.sqrt(ss / (n - 1)), n


def welch(a, b, level=0.95):
    (m1, s1, n1), (m2, s2, n2) = a, b
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    se = math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    t = stats.t.ppf(0.5 + level / 2, df)
    d = m1 - m2
    return dict(diff=d, lo=d - t * se, hi=d + t * se, p=float(2 * stats.t.sf(abs(d) / se, df)), df=df)


def anova(groups):
    n = sum(g[2] for g in groups)
    gm = sum(g[0] * g[2] for g in groups) / n
    ssb = sum(g[2] * (g[0] - gm) ** 2 for g in groups)
    ssw = sum((g[2] - 1) * g[1] ** 2 for g in groups)
    k = len(groups)
    F = (ssb / (k - 1)) / (ssw / (n - k))
    return dict(F=F, df1=k - 1, df2=n - k, p=float(stats.f.sf(F, k - 1, n - k)))


def main():
    global P_FLOOR
    os.makedirs(OUT, exist_ok=True)
    d = load_data()
    res = {"fixed": dict(K_PIG=K_PIG, PHI=PHI, P_FLOOR=P_FLOOR, K_HUMAN=K_HUMAN, G_README=G_README)}
    res["check_vs_lumped_model_max_abs_err"] = check_against_lumped()
    print(f"検算：自前の解法と lumped_model の差の最大 {res['check_vs_lumped_model_max_abs_err']:.2e}")

    # --- 豚眼の剛性：Klados 2024 Table 1 に Friedenwald を当てた残差（係数は Table 2 の値で固定） ---
    vols = [0, 50, 100, 150, 200]
    kl = [d[("Klados2024", "control", f"IOP_at_{v}uL")] for v in vols]
    k_fit = np.polyfit(vols, np.log([m for m, _, _ in kl]), 1)[0]
    res["klados"] = dict(K_table2=K_PIG, K_loglinear_fit_means=float(k_fit),
                         pred_vs_obs=[(v, 10 * math.exp(K_PIG * v), m) for v, (m, _, _) in zip(vols, kl)])
    print(f"Klados：Table 2 の K {K_PIG}、平均値への当てはめ {k_fit:.5f} /µL")

    # --- (a) 前房深度は前房圧（過充填）で決まる：較正と予測 ---
    obs = porcine_obs(d)
    res["porcine_obs"] = obs
    schemes = run_schemes(obs)
    res["schemes"] = schemes
    print("\n== (a) 豚眼の前房深度：較正と予測（ΔACD mm、正 = 深くなる） ==")
    for s in schemes:
        print(f"{s['scheme']}（{s['calibrated_on']}）: C_d {s['C_d']:.3g} µL/mmHg, g {s['g_mm_per_uL']:.4f} mm/µL "
              f"(放物面換算 R {s['R_paraboloid_equiv_mm']:.1f} mm), 較正点の χ² {s['chi2_cal']:.2f}")
        for p in s["points"]:
            print(f"   {p['id']:8s} {p['role'][:5]} obs {p['obs']:+.3f}±{p['se']:.3f}  pred {p['pred']:+.3f}  z {p['z']:+5.1f}  {p['verdict']}")

    # C_d の下限：S2 の較正で、C_d を固定して g だけ合わせたときの χ² の増え方（Δχ² = 4 を 95% の目安）
    byid = {o["id"]: o for o in obs}
    cal2 = [byid[f"H01_{p}"] for p in [0, 10, 20, 30, 40]]
    prof = []
    for cdv in [0.3, 1, 2, 5, 10, 20, 50, 100, 1000]:
        r = least_squares(lambda th: [(predict(o, cdv, math.exp(th[0])) - o["dacd"]) / o["se"] for o in cal2], [math.log(0.003)])
        prof.append((cdv, float(2 * r.cost), math.exp(r.x[0])))
    chi_min = min(p[1] for p in prof)
    cd_lb = min(p[0] for p in prof if p[1] - chi_min <= 4.0)
    beta = schemes[1]["g_mm_per_uL"] * (1 - PHI) / K_PIG
    res["cd_profile_S2"] = dict(profile=prof, cd_lower_bound_dchi2_4=cd_lb, beta_mm_per_ln=beta)
    print("C_d の輪郭（S2、C_d, χ², g）:", [(c_, round(x_, 2), round(g_, 4)) for c_, x_, g_ in prof])
    print(f"  Δχ² ≤ 4 の C_d の下限 ≈ {cd_lb} µL/mmHg。C_d = ∞ では ΔACD = β ln(P_a/P_i)、β = g(1−φ)/K = {beta:.3f} mm（同定できるのは g/K の組）")

    # 感度：φ、P_FLOOR、Fig.6 の前房圧の ±SE
    sens = []
    for phi in [0.02, 0.10]:
        for pf in [0.5, 1.0, 3.0]:
            P_FLOOR = pf
            s2 = run_schemes(obs, phi=phi)
            sens.append(dict(phi=phi, P_FLOOR=pf,
                             S2=dict(C_d=s2[1]["C_d"], g=s2[1]["g_mm_per_uL"],
                                     z_SU=[p["z"] for p in s2[1]["points"] if p["id"].startswith("SU")]),
                             S3=dict(C_d=s2[2]["C_d"], g=s2[2]["g_mm_per_uL"],
                                     z_H01=[p["z"] for p in s2[2]["points"] if p["id"].startswith("H01")])))
    P_FLOOR = 1.0
    for shift in [-1, 1]:
        obs_s = [dict(o, p_a=o["p_a"] + shift * o["p_a_se"]) if o["id"].startswith("H01") else o for o in obs]
        s2 = run_schemes(obs_s)
        sens.append(dict(H01_Pa_shift_SE=shift, S2=dict(C_d=s2[1]["C_d"], g=s2[1]["g_mm_per_uL"],
                                                        z_SU=[p["z"] for p in s2[1]["points"] if p["id"].startswith("SU")])))
    res["sensitivity"] = sens
    print("\n感度（S2 → Suzuki の z、S3 → Holmén の z）：")
    for s in sens:
        print("  ", {k: (np.round(v, 3).tolist() if isinstance(v, (list, float)) else v) for k, v in s.items()})

    # --- Mansoor 2020：閉じた眼、0.30 mL。量が残ったかは不明 → 上限と逆算 ---
    s2 = schemes[1]
    cd2, g2 = s2["C_d"], s2["g_mm_per_uL"]
    ovds = ["Viscoat", "Provisc", "Healon", "Healon GV", "HPMC"]
    mans = {o: pool([d[("Mansoor2020", f"{e} {o}", "ACD_increase_after_OVD")] for e in ["90%", "150%"]]) for o in ovds}
    m_all = pool(list(mans.values()))
    mans_model = []
    for p0 in [5.0, 10.0, 15.0]:
        pa300, pp300, x300 = closed_static(300.0, p0, cd2, K_PIG)
        w_need = brentq(lambda w: -g2 * closed_static(w, p0, cd2, K_PIG)[2] - m_all[0], 0.01, 300.0) \
            if -g2 * x300 > m_all[0] else None
        rec = dict(P0=p0, dACD_if_300uL_retained=-g2 * x300, Pa_if_300uL=pa300, Pp_if_300uL=pp300)
        if w_need is not None:
            pa_n, pp_n, _ = closed_static(w_need, p0, cd2, K_PIG)
            rec.update(W_retained_for_obs=w_need, Pa_at_obs=pa_n, Pp_at_obs=pp_n)
        mans_model.append(rec)
    k_need = K_PIG * m_all[0] / mans_model[1]["dACD_if_300uL_retained"]
    su_ratio = {p["id"]: p["obs"] / p["pred"] for p in s2["points"] if p["id"].startswith("SU")}
    res["suzuki_obs_over_static_pred_S2"] = su_ratio
    print(f"Suzuki 実測 / 静的予測（S2）: {su_ratio}（サージの持続 0.16 / 0.38 s）")
    res["mansoor"] = dict(K_needed_if_300uL_retained=k_need, pooled={o: dict(mean=m, sd=s, n=n) for o, (m, s, n) in mans.items()},
                          all=dict(mean=m_all[0], sd=m_all[1], n=m_all[2]), model_S2=mans_model)
    print("\n== Mansoor（S2 のパラメータ、閉じた眼） ==")
    for r in mans_model:
        print("  ", {k: round(v, 3) for k, v in r.items()})
    print(f"  実測（全 OVD を合わせて）{m_all[0]:.3f} ± {m_all[1]:.3f} mm（n={m_all[2]}）。全量が残ったとして合うのに要る豚眼の K = {k_need:.5f} /µL")

    # --- (b) OVD の種類によらない ---
    print("\n== (b) OVD の種類 ==")
    b = {}
    b["mansoor_anova"] = anova(list(mans.values()))
    pairs = []
    for i in range(len(ovds)):
        for j in range(i + 1, len(ovds)):
            w = welch(mans[ovds[i]], mans[ovds[j]], 0.90)
            pairs.append(dict(a=ovds[i], b=ovds[j], **w))
    b["mansoor_pairs_90ci"] = pairs
    b["mansoor_max_abs_90ci_bound"] = max(max(abs(p["lo"]), abs(p["hi"])) for p in pairs)
    # 粘度（Pa·s）：Mansoor 本文（Provisc 100、Healon 300、Healon GV 2500、HPMC 2.6–7 → 幾何平均）、Viscoat は Arshinoff 1999 Table 1（41）
    eta = {"Viscoat": 41.0, "Provisc": 100.0, "Healon": 300.0, "Healon GV": 2500.0, "HPMC": math.sqrt(2.6 * 7.0)}
    xs = np.array([math.log10(eta[o]) for o in ovds])
    ys = np.array([mans[o][0] for o in ovds])
    ws = np.array([mans[o][2] / mans[o][1] ** 2 for o in ovds])
    xw = (ws * xs).sum() / ws.sum()
    slope = (ws * (xs - xw) * (ys - (ws * ys).sum() / ws.sum())).sum() / (ws * (xs - xw) ** 2).sum()
    se_sl = math.sqrt(1.0 / (ws * (xs - xw) ** 2).sum())
    b["mansoor_slope_per_decade_viscosity"] = dict(slope=slope, lo95=slope - 1.96 * se_sl, hi95=slope + 1.96 * se_sl,
                                                   eta_Pa_s=eta)
    print(f"Mansoor ANOVA F={b['mansoor_anova']['F']:.2f} p={b['mansoor_anova']['p']:.3f}；"
          f"2 群の差の 90%CI の端の最大 {b['mansoor_max_abs_90ci_bound']:.2f} mm；"
          f"粘度 10 倍あたり {slope:+.3f} mm（95%CI {slope - 1.96 * se_sl:+.3f}〜{slope + 1.96 * se_sl:+.3f}）")

    ba = {}
    for ins in ["Utrata", "23G"]:
        for q in ["IOP_drop_CCC", "IOP_after_CCC"]:
            w = welch(d[("BenAbdallah2024", f"HA {ins}", q)], d[("BenAbdallah2024", f"HPMC {ins}", q)])
            ba[f"{q} {ins} HA-HPMC"] = w
    b["ben_abdallah_95ci"] = ba
    hz = {}
    for ins in ["RN", "UF"]:
        for other in ["HPMC", "SST"]:
            hz[f"drop {ins} HA-{other}"] = welch(d[("Handzel2026IntOphthalmol", f"HA {ins}", "IOP_drop_CCC")],
                                                 d[("Handzel2026IntOphthalmol", f"{other} {ins}", "IOP_drop_CCC")])
    hz["T3 HA-HPMC (BMJ Open)"] = welch(d[("Handzel2026BMJOpen", "HA", "IOP_T3")], d[("Handzel2026BMJOpen", "HPMC", "IOP_T3")])
    hz["drop HA-HPMC (Graefes 2026 shallow AC)"] = welch(d[("Handzel2026Graefes", "HA", "IOP_drop_CCC")],
                                                         d[("Handzel2026Graefes", "HPMC", "IOP_drop_CCC")])
    hz["drop HA-SST (Graefes 2026 shallow AC)"] = welch(d[("Handzel2026Graefes", "HA", "IOP_drop_CCC")],
                                                        d[("Handzel2026Graefes", "SST", "IOP_drop_CCC")])
    b["handzel_95ci"] = hz
    for k_, w in {**ba, **hz}.items():
        print(f"  {k_:42s} 差 {w['diff']:+5.1f} mmHg（95%CI {w['lo']:+5.1f}〜{w['hi']:+5.1f}、p={w['p']:.3f}）")

    h03 = ["Healon", "Biolon Prime", "Healon GV", "Viscoat", "Healon5", "Amvisc Plus", "Provisc", "Biolon"]
    b["holmen2003_anova_injection"] = anova([d[("Holmen2003", o, "ACD_change_after_injection")] for o in h03])
    b["holmen2003_anova_ccc"] = anova([d[("Holmen2003", o, "ACD_change_after_CCC")] for o in h03])
    print(f"Holmén 2003 ANOVA（数値化した値）注入後 F={b['holmen2003_anova_injection']['F']:.1f} p={b['holmen2003_anova_injection']['p']:.1e}、"
          f"CCC 後 F={b['holmen2003_anova_ccc']['F']:.1f} p={b['holmen2003_anova_ccc']['p']:.1e}")
    res["b"] = b

    # --- Holmén 2003：眼圧の記載なし → モデルで逆算した前房圧。Healon は Holmén 2001 からの予測と比べる ---
    acd0 = d[("Holmen2001", "all", "ACD_baseline")][0]
    p_i03 = 12.5
    inv = {}
    for o in h03:
        rec = {}
        for q in ["ACD_change_after_injection", "ACD_change_after_CCC"]:
            target = d[("Holmen2003", o, q)][0] / 100 * acd0
            f = lambda pa: predict(dict(p_i=p_i03, p_a=pa), cd2, g2) - target
            rec[q] = brentq(f, 0.5, 1e6)
        inv[o] = rec
    pa_h01 = float(np.interp(p_i03, [10, 20], [d[("Holmen2001", "initIOP10", "IOP_after_overfill")][0],
                                               d[("Holmen2001", "initIOP20", "IOP_after_overfill")][0]]))
    pred_healon = predict(dict(p_i=p_i03, p_a=pa_h01), cd2, g2) / acd0 * 100
    hm, hs, hn = d[("Holmen2003", "Healon", "ACD_change_after_injection")]
    res["holmen2003"] = dict(P_i=p_i03, ACD0=acd0, implied_Pa_S2=inv,
                             healon_pred_from_H01_pct=pred_healon, healon_Pa_used=pa_h01,
                             healon_obs_pct=(hm, hs, hn), z=(pred_healon - hm) / (hs / math.sqrt(hn)))
    print(f"\nHolmén 2003 Healon：Holmén 2001（前房圧 {pa_h01:.1f}）からの予測 {pred_healon:+.1f}%、実測 {hm:.1f}±{hs:.1f}%")
    for o, r in inv.items():
        print(f"  {o:12s} 逆算した前房圧：注入後 {r['ACD_change_after_injection']:6.1f}、CCC 後 {r['ACD_change_after_CCC']:6.1f} mmHg")

    # --- (c) CCC 中の眼圧低下と流出量：静的モデルの換算（実測の流出量はない） ---
    c = []
    for name, k in K_HUMAN.items():
        for cd in [0.5, cd2, math.inf]:
            lm.P0, lm.K = 24.4, k
            row = dict(K=name, C_d=cd)
            for ins, (t2, t3) in {"RN": (78.6, 22.1), "UF": (76.5, 9.4)}.items():
                w2 = closed_w(t2, 24.4, cd, k)
                w3 = closed_w(t3, 24.4, cd, k)
                x2 = closed_static(w2, 24.4, cd, k)[2]
                x3 = closed_static(w3, 24.4, cd, k)[2]
                row[ins] = dict(W_T2=w2, W_T3=w3, outflow=w2 - w3, dACD_T2_README_dome=-G_README * x2,
                                dACD_T3_README_dome=-G_README * x3)
            row["W_T2_pct_of_VAC"] = {v: 100 * row["RN"]["W_T2"] / v for v in V_AC_LIST}
            c.append(row)
    pig_c = []
    for grp, (t1, t2, t3) in {"Utrata": (11.45, 63.65, 11.25), "23G": (14.2, 65.35, 36.55)}.items():
        w2 = closed_w(t2, t1, cd2, K_PIG)
        w3 = closed_w(t3, t1, cd2, K_PIG)
        pig_c.append(dict(group=grp, W_T2=w2, W_T3=w3, outflow=w2 - w3,
                          dACD_T2=-g2 * closed_static(w2, t1, cd2, K_PIG)[2],
                          dACD_T3=-g2 * closed_static(w3, t1, cd2, K_PIG)[2]))
    res["c_human"] = c
    res["c_pig_benabdallah"] = pig_c
    print("\n== (c) 静的モデルによる換算（流出量の実測はない） ==")
    for r in c:
        cdl = "inf" if math.isinf(r["C_d"]) else f"{r['C_d']:.3g}"
        print(f"  {r['K']:26s} C_d {cdl:>5s}: 過充填 {r['RN']['W_T2']:5.1f} µL（前房容積 110–157 µL の "
              f"{r['W_T2_pct_of_VAC'][157]:.0f}–{r['W_T2_pct_of_VAC'][110]:.0f}%）、流出 RN {r['RN']['outflow']:5.1f} / UF {r['UF']['outflow']:5.1f} µL、"
              f"T2 の前嚢後退 {r['RN']['dACD_T2_README_dome']:.2f} mm（README のドーム）")
    for r in pig_c:
        print(f"  豚眼 Ben Abdallah {r['group']}: 過充填 {r['W_T2']:.0f} µL、流出 {r['outflow']:.0f} µL、"
              f"前房深度 T2 {r['dACD_T2']:+.2f} → T3 {r['dACD_T3']:+.2f} mm")

    with open(os.path.join(OUT, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: None if o is None else float(o))
    make_figure(res, obs, schemes, mans, eta, ba, hz, d, h03)
    print("\n出力:", OUT)
    return res


def closed_w(pa, p0, cd, k, phi=PHI):
    """閉じた眼で前房圧 pa にする前房の内容量の増分 µL"""
    if math.isinf(cd):
        return math.log(pa / p0) / k
    kp = k / (1 - phi)
    x = brentq(lambda x: p0 * math.exp(-kp * x) - x / cd - pa, -3000.0, 5000.0)
    return (phi / k) * math.log(pa / p0) - x


def make_figure(res, obs, schemes, mans, eta, ba, hz, d, h03):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    col = {"S1": "C0", "S2": "C1", "S3": "C2", "S4": "C4", "S5": "C5"}
    byid = {o["id"]: o for o in obs}

    # A：Holmén 2001
    a = ax[0, 0]
    h = [byid[f"H01_{p}"] for p in [0, 10, 20, 30, 40]]
    pis = [o["p_i"] for o in h]
    a.errorbar(pis, [o["dacd"] for o in h], yerr=[1.96 * o["se"] for o in h], fmt="ks", ms=7, capsize=3,
               label="observed (mean, 95% CI)", zorder=5)
    for s in schemes:
        if s["scheme"] not in ("S1", "S3", "S4"):
            continue
        pts = [p for p in s["points"] if p["id"].startswith("H01")]
        a.plot(pis, [p["pred"] for p in pts], "-", color=col[s["scheme"]], lw=1, alpha=0.7)
        for pi_, p in zip(pis, pts):
            a.plot(pi_, p["pred"], "o", color=col[s["scheme"]], mfc=col[s["scheme"]] if p["role"] == "calibration" else "white",
                   ms=7, mew=1.5)
        a.plot([], [], "o-", color=col[s["scheme"]], mfc="white", label=f"{s['scheme']}: fit to {s['calibrated_on']}")
    a.axhline(0, color="gray", lw=0.6)
    a.set(xlabel="initial IOP set by fixation ring (mmHg)", ylabel="ACD change after Healon overfill (mm)",
          title="A  Holmen 2001 (porcine): ACD vs initial IOP\n(filled = calibration point, open = prediction)")
    a.legend(fontsize=7)

    # B：Suzuki 2026
    a = ax[0, 1]
    su = [byid["SU_UVCS"], byid["SU_CAS"]]
    xx = np.arange(2)
    a.errorbar(xx, [o["dacd"] for o in su], yerr=[1.96 * o["se"] for o in su], fmt="ks", ms=7, capsize=3,
               label="observed (mean, 95% CI)", zorder=5)
    for j, s in enumerate(schemes):
        pts = [p for p in s["points"] if p["id"].startswith("SU")]
        for i, p in enumerate(pts):
            a.plot(i + 0.08 * (j - 2), p["pred"], "o", color=col[s["scheme"]],
                   mfc=col[s["scheme"]] if p["role"] == "calibration" else "white", ms=7, mew=1.5)
        a.plot([], [], "o", color=col[s["scheme"]], mfc="white", label=f"{s['scheme']}")
    a.set_xticks(xx, [f"UVCS\nIOP {o['p_i']:.0f}->{o['p_a']:.0f}" for o in su[:1]] +
                 [f"CAS\nIOP {o['p_i']:.0f}->{o['p_a']:.0f}" for o in su[1:]])
    a.axhline(0, color="gray", lw=0.6)
    a.set(ylabel="ACD change during surge (mm)", title="B  Suzuki 2026 (porcine, BSS, 0.2-0.4 s surge)\nstatic model prediction")
    a.legend(fontsize=7, ncol=2)

    # C：予測 vs 実測
    a = ax[0, 2]
    lim = [-0.7, 1.3]
    a.plot(lim, lim, "k:", lw=0.8)
    for s in schemes:
        for p in s["points"]:
            a.errorbar(p["obs"], p["pred"], xerr=1.96 * p["se"], fmt="o" if p["id"].startswith("H01") else "D",
                       color=col[s["scheme"]], mfc=col[s["scheme"]] if p["role"] == "calibration" else "white",
                       ms=6, mew=1.2, elinewidth=0.6, capsize=0)
        a.plot([], [], "o", color=col[s["scheme"]], mfc="white", label=f"{s['scheme']}: {s['calibrated_on']}")
    a.plot([], [], "ko", mfc="white", label="circle = Holmen 2001")
    a.plot([], [], "kD", mfc="white", label="diamond = Suzuki 2026")
    a.set(xlim=lim, ylim=lim, xlabel="observed ACD change (mm)", ylabel="model ACD change (mm)",
          title="C  Predicted vs observed (open = prediction)")
    a.legend(fontsize=6.5, loc="upper left")

    # D：Mansoor
    a = ax[1, 0]
    ovds = list(mans.keys())
    for o in ovds:
        m, s, n = mans[o]
        a.errorbar(math.log10(eta[o]), m, yerr=stats.t.ppf(0.975, n - 1) * s / math.sqrt(n), fmt="ks", capsize=3)
        a.annotate(o, (math.log10(eta[o]), m), textcoords="offset points", xytext=(6, 4), fontsize=8)
    mall = res["mansoor"]["all"]["mean"]
    a.axhline(mall, color="C1", ls="--", lw=1, label="model: same for all OVDs (level not predicted)")
    ub = res["mansoor"]["model_S2"][1]["dACD_if_300uL_retained"]
    a.axhline(ub, color="C1", ls=":", lw=1.2, label=f"model upper bound if all 300 uL retained (S2): {ub:.2f} mm")
    sl = res["b"]["mansoor_slope_per_decade_viscosity"]
    a.set(xlabel="log10 zero-shear viscosity (Pa s)", ylabel="ACD increase after 0.30 mL OVD (mm)",
          title=f"D  Mansoor 2020 (porcine, n=16/OVD, 95% CI)\nslope {sl['slope']:+.2f} mm/decade (95% CI {sl['lo95']:+.2f} to {sl['hi95']:+.2f})")
    a.legend(fontsize=7, loc="lower left")

    # E：眼圧の群間差
    a = ax[1, 1]
    items = [("porcine Utrata: drop", ba["IOP_drop_CCC Utrata HA-HPMC"]), ("porcine 23G: drop", ba["IOP_drop_CCC 23G HA-HPMC"]),
             ("porcine Utrata: IOP after CCC", ba["IOP_after_CCC Utrata HA-HPMC"]), ("porcine 23G: IOP after CCC", ba["IOP_after_CCC 23G HA-HPMC"]),
             ("human RN: drop HA-HPMC", hz["drop RN HA-HPMC"]), ("human UF: drop HA-HPMC", hz["drop UF HA-HPMC"]),
             ("human RN: drop HA-SST", hz["drop RN HA-SST"]), ("human UF: drop HA-SST", hz["drop UF HA-SST"]),
             ("human: IOP after CCC HA-HPMC", hz["T3 HA-HPMC (BMJ Open)"]),
             ("human shallow AC: drop HA-HPMC", hz["drop HA-HPMC (Graefes 2026 shallow AC)"])]
    for i, (lab, w) in enumerate(items):
        c_ = "C3" if "drop" in lab else "C0"
        a.errorbar(w["diff"], -i, xerr=[[w["diff"] - w["lo"]], [w["hi"] - w["diff"]]], fmt="o", color=c_, capsize=3)
    a.set_yticks([-i for i in range(len(items))], [l for l, _ in items], fontsize=7.5)
    a.axvline(0, color="k", lw=0.8)
    a.set(xlabel="difference between OVDs, HA minus other (mmHg, 95% CI)",
          title="E  IOP during CCC: OVD differences\n(red: drop uses pre-CCC IOP outside iCare range 7-50)")

    # F：Holmén 2003
    a = ax[1, 2]
    xx = np.arange(len(h03))
    inj = [d[("Holmen2003", o, "ACD_change_after_injection")] for o in h03]
    ccc = [d[("Holmen2003", o, "ACD_change_after_CCC")] for o in h03]
    a.bar(xx - 0.2, [m for m, _, _ in inj], 0.4, yerr=[s for _, s, _ in inj], color="0.4", capsize=2, label="after OVD injection (overfill)")
    a.bar(xx + 0.2, [m for m, _, _ in ccc], 0.4, yerr=[s for _, s, _ in ccc], color="0.75", capsize=2, label="after CCC")
    hp = res["holmen2003"]["healon_pred_from_H01_pct"]
    a.plot(-0.2, hp, "o", color="C1", mfc="white", ms=8, mew=1.5, label="prediction for Healon from Holmen 2001 (S2)")
    a.set_xticks(xx, h03, rotation=40, ha="right", fontsize=8)
    a.set(ylabel="ACD change from baseline (%, mean +/- SD)",
          title="F  Holmen 2003 (porcine, digitized)\nIOP after injection not measured")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_validation.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
