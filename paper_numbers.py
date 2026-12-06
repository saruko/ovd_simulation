"""原著論文（docs\\ovd_simulation\\paper）の本文・表・図に使う数値を出す。

既存のモデル（lumped_model.py）と検証（validate_lumped.py）の関数をそのまま呼ぶ。
パラメータは validate_lumped.py の値のままで、結果に合わせて動かさない。
validate_lumped.main() は既存の出力を上書きするので呼ばない。

新しく計算するもの：
  - 本文 Results の 1 段落目（図はなし。2026-11-29 に旧 Fig. 2 を削除）：過充填量と前房深度の変化を、
    充填率 50・75・100% と OVD 2 種類で（豚眼、S2 のパラメータ）。キーは overfill_sweep
  - Fig. 2b：Mansoor 2020 の重み付き回帰の 95% 信頼帯。粘度は Yildirim 2019 の値（以前の組の傾きは validation.json と一致を確かめる）。
    Online Resource 2：粘度の出典を変えた傾き
  - Fig. 3：ヒトの過充填量と眼圧（眼球硬性 3 通り、C_d = ∞）。77.6 mmHg と 50 mmHg に要る過充填量
  - Online Resource 3：感度分析（C_d、角膜の分担 φ、後方圧の下限、ドームの形と半径、術前眼圧）
  - Discussion：OVD の零ずり粘度と房水の粘度の比（lumped_model の値。キーは viscosity_ratio）

実行（リポジトリ直下で）:
    $env:PYTHONIOENCODING='utf-8'
    python paper_numbers.py
出力：data/paper_numbers.json・paper_numbers.md
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lumped_model as lm  # noqa: E402
import validate_lumped as vl  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PAPER_DATA = os.path.join(HERE, "data")
VALIDATION_JSON = os.path.join(HERE, "output", "validation.json")

P0_HUMAN = 24.4                      # 術前眼圧（Handzel 2026 Int Ophthalmol Table 2 の全体 T1、n = 261）
P_TARGETS = [77.6, 50.0]             # CCC 直前の眼圧（Handzel Table 2 の全体 T2、n = 261）、iCare IC200 の測定範囲の上限
P0_PIG = 10.0                        # 豚眼の初期眼圧（Klados 2024 の起点）。C_d が大きいと前房深度の変化は P0 によらない
FILL_FRACTIONS = [0.50, 0.75, 1.00]  # 充填率
OVD_TYPES = {"cohesive": lm.CROSS["凝集型"], "dispersive": lm.CROSS["分散型"]}  # Watanabe 2025 の Cross の係数
W_GRID_PIG = np.linspace(0.0, 300.0, 61)   # 豚眼の過充填量 µL（Mansoor の 0.30 mL まで）
DOMES = {"paraboloid R 4.5 mm (base)": 2.0 / (math.pi * 4.5 ** 2),
         "paraboloid R 6.0 mm": 2.0 / (math.pi * 6.0 ** 2),
         "flat piston R 6.0 mm": 1.0 / (math.pi * 6.0 ** 2)}


def base_fit():
    """validate_lumped と同じ観測と較正（S1–S5）。S2 が以後の予測に使うパラメータ"""
    d = vl.load_data()
    obs = vl.porcine_obs(d)
    schemes = {s["scheme"]: s for s in vl.run_schemes(obs)}
    return d, obs, schemes


def ac_content_model(fill, ovd, w, v_ac, p0, cd, k):
    """前房の中身を OVD と房水に分けて与え、静的な釣り合いを解く。

    中身の内訳（充填率 fill、OVD の種類 ovd）はモデルの入力に入らない。入るのは内容量の増分だけ。
    これはモデルの前提（静止した流体の圧は中身によらない）から来る。ここではそれを明示するために内訳を作ってから捨てる。
    """
    v_ovd = fill * v_ac + w          # 過充填分は OVD として加える
    v_aq = (1.0 - fill) * v_ac
    _ = ovd                          # 静的な釣り合いには物性が入らない
    w_total = (v_ovd + v_aq) - v_ac
    return vl.closed_static(w_total, p0, cd, k)


def overfill_sweep_data(s2):
    cd, g = s2["C_d"], s2["g_mm_per_uL"]
    series = {}
    for f in FILL_FRACTIONS:
        for name, ovd in OVD_TYPES.items():
            dacd = [-g * ac_content_model(f, ovd, w, lm.V_AC, P0_PIG, cd, vl.K_PIG)[2] for w in W_GRID_PIG]
            series[f"{int(round(f * 100))}% {name}"] = dacd
    arr = np.array(list(series.values()))
    max_diff = float(np.max(arr.max(axis=0) - arr.min(axis=0)))
    slope100 = float(np.polyfit(W_GRID_PIG, arr[0], 1)[0] * 100)
    # 開いた前房の式と同じ係数：C_d → ∞ で ΔACD = g(1−φ)W
    return dict(W_uL=W_GRID_PIG.tolist(), series=series, max_abs_difference_between_conditions_mm=max_diff,
                dACD_per_100uL_mm=slope100, dACD_at_300uL_mm=float(arr[0][-1]),
                g_times_1_minus_phi_x100=g * (1 - vl.PHI) * 100, P0_mmHg=P0_PIG, C_d=cd, g=g)


# OVD の粘度（Pa·s）。2026-11-29 の原文照合 2（source_check2.md 1.2 節）による決定：
#   主の解析は、Mansoor 2020 が粘度の出典とした Yildirim 2019 Table 1 の値に 5 種類ともそろえる。
#   原文は「Viscosity」と単位「mPa」だけで、測定条件の記載がない（mPa を mPa·s と読む）。HPMC は 2600–7000 の幾何平均。
#   感度分析：Arshinoff 1999 Table 1 の零ずり粘度（HPMC は 2% HPMC の 4K）、Dick 1999 の零ずり粘度（HPMC は Ocucoat 5.9）、
#   以前の下書きの組（Yildirim の 4 値 + Arshinoff 1999 の Viscoat 41。validate_lumped.py と validation.json の値）。
ETA_SETS = {
    "Yildirim 2019 (main)": {"Viscoat": 60.0, "Provisc": 100.0, "Healon": 300.0, "Healon GV": 2500.0, "HPMC": math.sqrt(2.6 * 7.0)},
    "Arshinoff 1999 zero-shear": {"Viscoat": 41.0, "Provisc": 280.0, "Healon": 230.0, "Healon GV": 2000.0, "HPMC": 4.0},
    "Dick 1999 zero-shear": {"Viscoat": 58.3, "Provisc": 207.3, "Healon": 243.3, "Healon GV": 2451.0, "HPMC": 5.9},
    "previous draft (Yildirim 4 + Arshinoff Viscoat 41)": {"Viscoat": 41.0, "Provisc": 100.0, "Healon": 300.0, "Healon GV": 2500.0,
                                                           "HPMC": math.sqrt(2.6 * 7.0)},
}


def weighted_slope(ovds, mans, eta):
    """粘度の常用対数に対する前房深度の増加の傾き（逆分散の重み）。validate_lumped と同じ式"""
    xs = np.array([math.log10(eta[o]) for o in ovds])
    ys = np.array([mans[o][0] for o in ovds])
    ws = np.array([mans[o][2] / mans[o][1] ** 2 for o in ovds])
    xw, yw = (ws * xs).sum() / ws.sum(), (ws * ys).sum() / ws.sum()
    sxx = (ws * (xs - xw) ** 2).sum()
    slope = (ws * (xs - xw) * (ys - yw)).sum() / sxx
    se = math.sqrt(1.0 / sxx)
    return dict(xs=xs, ws=ws, xw=xw, yw=yw, sxx=sxx, slope=slope, se=se, lo95=slope - 1.96 * se, hi95=slope + 1.96 * se)


def mansoor(d, s2):
    ovds = ["Viscoat", "Provisc", "Healon", "Healon GV", "HPMC"]
    mans = {o: vl.pool([d[("Mansoor2020", f"{e} {o}", "ACD_increase_after_OVD")] for e in ["90%", "150%"]]) for o in ovds}
    m_all = vl.pool(list(mans.values()))
    eta = ETA_SETS["Yildirim 2019 (main)"]
    r = weighted_slope(ovds, mans, eta)
    xs, ws, xw, yw, sxx, slope, se = r["xs"], r["ws"], r["xw"], r["yw"], r["sxx"], r["slope"], r["se"]
    xg = np.linspace(xs.min() - 0.15, xs.max() + 0.15, 101)
    band = 1.96 * np.sqrt(1.0 / ws.sum() + (xg - xw) ** 2 / sxx)
    sens = {name: dict(eta_Pa_s=e, **{k: v for k, v in weighted_slope(ovds, mans, e).items() if k in ("slope", "lo95", "hi95")})
            for name, e in ETA_SETS.items()}
    pairs = []
    for i in range(len(ovds)):
        for j in range(i + 1, len(ovds)):
            w = vl.welch(mans[ovds[i]], mans[ovds[j]], 0.90)
            pairs.append(dict(a=ovds[i], b=ovds[j], **w))
    max_bound = max(max(abs(p["lo"]), abs(p["hi"])) for p in pairs)
    excl0 = [p for p in pairs if p["lo"] > 0 or p["hi"] < 0]
    # モデルの水準：閉じた眼に 300 µL がすべて残ったとき（S2）
    level = {p0: -s2["g_mm_per_uL"] * vl.closed_static(300.0, p0, s2["C_d"], vl.K_PIG)[2] for p0 in [5.0, 10.0, 15.0]}
    se_all = m_all[1] / math.sqrt(m_all[2])
    z_level = (level[10.0] - m_all[0]) / se_all
    an = vl.anova(list(mans.values()))
    # validation.json（validate_lumped.py、以前の粘度の組）との一致：計算の式が同じであることの確認
    ref = json.load(open(VALIDATION_JSON, encoding="utf-8"))["b"]["mansoor_slope_per_decade_viscosity"]
    prev = sens["previous draft (Yildirim 4 + Arshinoff Viscoat 41)"]
    assert abs(ref["slope"] - prev["slope"]) < 1e-9 and abs(ref["lo95"] - prev["lo95"]) < 1e-9
    return dict(ovds=ovds, eta_Pa_s=eta, eta_source="Yildirim 2019 Table 1 (cited by Mansoor 2020); HPMC geometric mean of 2.6-7",
                log10_eta=xs.tolist(),
                pooled={o: dict(mean=m, sd=s, n=n, ci95_half=float(vl.stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)))
                        for o, (m, s, n) in mans.items()},
                all=dict(mean=m_all[0], sd=m_all[1], n=m_all[2], se=se_all),
                slope_per_decade=slope, slope_lo95=r["lo95"], slope_hi95=r["hi95"],
                slope_sensitivity_eta_source=sens,
                band_x=xg.tolist(), band_fit=(yw + slope * (xg - xw)).tolist(), band_half=band.tolist(),
                anova=an, pairs_90ci=pairs, max_abs_90ci_bound=max_bound,
                pairs_90ci_excluding_0=[(p["a"], p["b"], p["diff"], p["lo"], p["hi"]) for p in excl0],
                model_level_300uL_retained=level, z_model_level_vs_pooled=z_level)


def holmen2001_summary(obs, schemes):
    byid = {o["id"]: o for o in obs}
    out = {}
    for sid in ["S1", "S4", "S2"]:
        s = schemes[sid]
        pts = [p for p in s["points"] if p["id"].startswith("H01")]
        pred = [p for p in pts if p["role"] == "prediction"]
        out[sid] = dict(C_d=s["C_d"], g=s["g_mm_per_uL"], chi2_cal=s["chi2_cal"],
                        beta_mm=s["g_mm_per_uL"] * (1 - vl.PHI) / vl.K_PIG,
                        points=[dict(id=p["id"], p_i=byid[p["id"]]["p_i"], role=p["role"], obs=p["obs"], se=p["se"],
                                     pred=p["pred"], z=p["z"], pred_minus_obs=p["pred"] - p["obs"]) for p in pts],
                        max_abs_z_prediction=max(abs(p["z"]) for p in pred) if pred else None,
                        pred_minus_obs_range=[min(p["pred"] - p["obs"] for p in pred),
                                              max(p["pred"] - p["obs"] for p in pred)] if pred else None)
    ref = json.load(open(VALIDATION_JSON, encoding="utf-8"))
    out["S2"]["C_d_lower_bound_dchi2_4"] = ref["cd_profile_S2"]["cd_lower_bound_dchi2_4"]
    # 隔膜をはさむ圧差（S2、Holmén の 5 点）：x = C_d (P_p − P_a) → P_p − P_a = x / C_d
    s2 = schemes["S2"]
    dp = [vl.x_open(byid[f"H01_{p}"]["p_i"], byid[f"H01_{p}"]["p_a"], s2["C_d"], vl.K_PIG) / s2["C_d"] for p in [0, 10, 20, 30, 40]]
    out["S2"]["Pp_minus_Pa_mmHg_range"] = [min(dp), max(dp)]
    return out


def nonmatching(d, obs, schemes):
    s2 = schemes["S2"]
    su = {p["id"]: dict(obs=p["obs"], pred=p["pred"], ratio=p["obs"] / p["pred"], z=p["z"])
          for p in s2["points"] if p["id"].startswith("SU")}
    acd0 = d[("Holmen2001", "all", "ACD_baseline")][0]
    p_i03 = 12.5
    pa_h01 = float(np.interp(p_i03, [10, 20], [d[("Holmen2001", "initIOP10", "IOP_after_overfill")][0],
                                               d[("Holmen2001", "initIOP20", "IOP_after_overfill")][0]]))
    pred = vl.predict(dict(p_i=p_i03, p_a=pa_h01), s2["C_d"], s2["g_mm_per_uL"]) / acd0 * 100
    hm, hs, hn = d[("Holmen2003", "Healon", "ACD_change_after_injection")]
    ref = json.load(open(VALIDATION_JSON, encoding="utf-8"))
    assert abs(ref["holmen2003"]["healon_pred_from_H01_pct"] - pred) < 1e-9
    s3 = schemes["S3"]
    return dict(suzuki_S2=su,
                suzuki_duration_s={"SU_UVCS": d[("Suzuki2026", "UVCS", "surge_duration")][0],
                                   "SU_CAS": d[("Suzuki2026", "CAS", "surge_duration")][0]},
                suzuki_S3_reverse_z_H01={p["id"]: p["z"] for p in s3["points"] if p["id"].startswith("H01")},
                holmen2003=dict(P_i=p_i03, Pa_from_H01=pa_h01, pred_pct=pred, obs_pct=hm, obs_sd=hs, n=hn,
                                z=(pred - hm) / (hs / math.sqrt(hn)),
                                implied_Pa_injection={o: v["ACD_change_after_injection"] for o, v in ref["holmen2003"]["implied_Pa_S2"].items()}))


def human(s2):
    t1 = [vl.load_data()[("Handzel2026IntOphthalmol", g, "IOP_T1")] for g in ["RN", "UF"]]
    p0_weighted = sum(m * n for m, _, n in t1) / sum(n for _, _, n in t1)
    pgrid = np.linspace(P0_HUMAN, 90.0, 300)
    curves = {name: dict(P=pgrid.tolist(), W=[vl.closed_w(p, P0_HUMAN, math.inf, k) for p in pgrid], K=k)
              for name, k in vl.K_HUMAN.items()}
    targets = {name: {f"{p:g}": vl.closed_w(p, P0_HUMAN, math.inf, k) for p in P_TARGETS} for name, k in vl.K_HUMAN.items()}
    # 豚眼：Ben Abdallah 2024（S2 のパラメータ）。2026-11-29 の原文照合 2（source_check2.md 1.1 節）による決定：
    #   CCC の直前までは 4 群とも同じ手順なので、器具で分けた 2 群（以前の 250–280 µL）ではなく 40 眼の平均を主の値にする。
    #   Table 2 の群ごとの値（最初の切開の前 → CCC 直前、mmHg、各 10 眼）。
    ba_groups = {"HA/Utrata": (11.0, 65.5), "HPMC/Utrata": (11.9, 61.8), "HA/23G": (14.8, 64.3), "HPMC/23G": (13.6, 66.4)}
    t1m = sum(v[0] for v in ba_groups.values()) / 4      # 12.825
    t2m = sum(v[1] for v in ba_groups.values()) / 4      # 64.5
    pig_groups = {g: vl.closed_w(t2, t1_, s2["C_d"], vl.K_PIG) for g, (t1_, t2) in ba_groups.items()}
    pig = dict(T1_mean40=t1m, T2_mean40=t2m, overfill_mean40_uL=vl.closed_w(t2m, t1m, s2["C_d"], vl.K_PIG),
               overfill_to_50mmHg_mean40_uL=vl.closed_w(50.0, t1m, s2["C_d"], vl.K_PIG),
               groups_uL=pig_groups, groups_range_uL=[min(pig_groups.values()), max(pig_groups.values())],
               klados_range_mmHg=[10.0, 33.83], klados_max_volume_uL=200.0,
               previous_instrument_groups_uL={grp: vl.closed_w(t2, t1_, s2["C_d"], vl.K_PIG)
                                              for grp, (t1_, t2) in {"Utrata": (11.45, 63.65), "23G": (14.2, 65.35)}.items()})
    # Friedenwald の係数の値（Online Resource 3）：0.021（常用対数）。底は原著 p.1006–1007 の図の傾きで 10 と確認（2026-12-05）
    fv = {"0.0215 log10 (main)": 0.0215 * math.log(10), "0.021 log10": 0.021 * math.log(10)}
    friedenwald_variants = {name: dict(K=k, **{f"W_{p:g}": vl.closed_w(p, P0_HUMAN, math.inf, k) for p in P_TARGETS})
                            for name, k in fv.items()}
    v_ac = {v: {name: {p: 100 * w / v for p, w in t.items()} for name, t in targets.items()} for v in [110, 157, 196]}
    # 眼球硬性の出典による幅（Discussion・Conclusion の「2 倍以上」）：Pallikaris の解釈を除く 2 値の比
    main2 = ["Friedenwald 1937 (Schiotz)", "Dastiridou 2013 (manometry)"]
    ratio = {f"{p:g}": targets[main2[1]][f"{p:g}"] / targets[main2[0]][f"{p:g}"] for p in P_TARGETS}
    return dict(P0=P0_HUMAN, P0_weighted_T1_Handzel=p0_weighted, curves=curves, targets=targets,
                ratio_Dastiridou_over_Friedenwald=ratio,
                pig_benabdallah=pig, friedenwald_variants=friedenwald_variants, pct_of_AC_volume=v_ac)


def sensitivity(d, obs):
    out = {"porcine_phi_floor": [], "porcine_fixed_cd": [], "human": []}
    byid = {o["id"]: o for o in obs}
    # A. 豚眼の照合：φ と後方圧の下限
    for phi in [0.02, 0.05, 0.10, 0.20]:
        for pf in [0.5, 1.0, 3.0]:
            vl.P_FLOOR = pf
            sch = {s["scheme"]: s for s in vl.run_schemes(obs, phi=phi)}
            rec = dict(phi=phi, P_FLOOR=pf)
            for sid in ["S1", "S4"]:
                pr = [p for p in sch[sid]["points"] if p["id"].startswith("H01") and p["role"] == "prediction"]
                rec[f"{sid}_max_abs_z"] = max(abs(p["z"]) for p in pr)
                rec[f"{sid}_C_d"] = sch[sid]["C_d"]
            rec["S2_C_d"] = sch["S2"]["C_d"]
            rec["S2_beta_mm"] = sch["S2"]["g_mm_per_uL"] * (1 - phi) / vl.K_PIG
            rec["S2_suzuki_ratio"] = {p["id"]: p["obs"] / p["pred"] for p in sch["S2"]["points"] if p["id"].startswith("SU")}
            out["porcine_phi_floor"].append(rec)
    vl.P_FLOOR = 1.0
    # B. 豚眼の照合：C_d を固定し g だけを 2 点（S1）で決める
    cal = [byid["H01_0"], byid["H01_40"]]
    five = [byid[f"H01_{p}"] for p in [0, 10, 20, 30, 40]]
    for cd in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, math.inf]:
        r = least_squares(lambda th: [(vl.predict(o, cd, math.exp(th[0])) - o["dacd"]) / o["se"] for o in cal], [math.log(0.003)])
        g = math.exp(r.x[0])
        zs = {o["id"]: (vl.predict(o, cd, g) - o["dacd"]) / o["se"] for o in five if o not in cal}
        r5 = least_squares(lambda th: [(vl.predict(o, cd, math.exp(th[0])) - o["dacd"]) / o["se"] for o in five], [math.log(0.003)])
        out["porcine_fixed_cd"].append(dict(C_d=cd, S1_g=g, S1_chi2_cal=float(2 * r.cost), S1_z_pred=zs,
                                            S1_max_abs_z=max(abs(z) for z in zs.values()), S2_chi2_5pts=float(2 * r5.cost)))
    # C. ヒト：K × C_d × φ × 術前眼圧。前囊中央の後退はドームの形で換算
    for kname, k in vl.K_HUMAN.items():
        for cd in [0.2, 0.5, 1.0, 2.0, math.inf]:
            for phi in [0.05, 0.10, 0.20]:
                for p0 in [P0_HUMAN, 15.0]:
                    rec = dict(K=kname, C_d=cd, phi=phi, P0=p0)
                    for pt in P_TARGETS:
                        w = vl.closed_w(pt, p0, cd, k, phi)
                        _, pp, x = vl.closed_static(w, p0, cd, k, phi)
                        rec[f"W_{pt:g}"] = w
                        rec[f"Pp_minus_Pa_{pt:g}"] = pp - pt
                        rec[f"disp_{pt:g}"] = {dn: -g * x for dn, g in DOMES.items()}
                    out["human"].append(rec)
    return out


def summarize(h):
    """感度分析の幅（本文と Online Resource 3 用）"""
    rows = h["human"]
    def rng(sel, key, sub=None):
        v = [(r[key][sub] if sub else r[key]) for r in rows if sel(r)]
        return [min(v), max(v)]
    s = {}
    base = lambda r: r["P0"] == P0_HUMAN and r["phi"] == 0.10
    s["W77.6_Cd_inf_phi_any_P0base"] = rng(lambda r: math.isinf(r["C_d"]) and r["P0"] == P0_HUMAN, "W_77.6")
    s["W77.6_all_Cd_phi_P0base"] = rng(lambda r: r["P0"] == P0_HUMAN, "W_77.6")
    s["W50_all_Cd_phi_P0base"] = rng(lambda r: r["P0"] == P0_HUMAN, "W_50")
    s["W77.6_Cd_inf_P0_15"] = rng(lambda r: math.isinf(r["C_d"]) and r["P0"] == 15.0 and r["phi"] == 0.10, "W_77.6")
    s["W50_Cd_inf_P0_15"] = rng(lambda r: math.isinf(r["C_d"]) and r["P0"] == 15.0 and r["phi"] == 0.10, "W_50")
    for dn in DOMES:
        s[f"disp77.6_base_Cd_inf_{dn}"] = rng(lambda r: base(r) and math.isinf(r["C_d"]), "disp_77.6", dn)
    s["disp77.6_all_Cd_phi_P0base_all_domes"] = [
        min(min(r["disp_77.6"].values()) for r in rows if r["P0"] == P0_HUMAN),
        max(max(r["disp_77.6"].values()) for r in rows if r["P0"] == P0_HUMAN)]
    s["Pp_minus_Pa_77.6_Cd_finite_range"] = rng(lambda r: r["P0"] == P0_HUMAN and not math.isinf(r["C_d"]), "Pp_minus_Pa_77.6")
    pf = h["porcine_phi_floor"]
    s["porcine_S1_max_abs_z_range"] = [min(r["S1_max_abs_z"] for r in pf), max(r["S1_max_abs_z"] for r in pf)]
    s["porcine_S4_max_abs_z_range"] = [min(r["S4_max_abs_z"] for r in pf), max(r["S4_max_abs_z"] for r in pf)]
    s["porcine_S2_beta_range"] = [min(r["S2_beta_mm"] for r in pf), max(r["S2_beta_mm"] for r in pf)]
    s["porcine_S2_Cd_min"] = min(r["S2_C_d"] for r in pf)
    s["porcine_suzuki_ratio_range"] = [min(min(r["S2_suzuki_ratio"].values()) for r in pf),
                                       max(max(r["S2_suzuki_ratio"].values()) for r in pf)]
    fc = h["porcine_fixed_cd"]
    s["porcine_fixed_cd_S1_pass"] = {("inf" if math.isinf(r["C_d"]) else f"{r['C_d']:g}"): r["S1_max_abs_z"] <= 2 for r in fc}
    return s


def fmt(v, nd=3):
    return "inf" if isinstance(v, float) and math.isinf(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_md(res, path):
    L = ["# 論文用の数値（paper_numbers.py の出力）", "",
         "既存の `validate_lumped.py` の関数とパラメータをそのまま使った。数値の全体は `paper_numbers.json`。", ""]
    f2 = res["overfill_sweep"]
    L += ["## 過充填量と前房深度（本文 Results 1 段落目。図なし。豚眼、S2：C_d = %s µL/mmHg、g = %.5f mm/µL、P0 = %g mmHg）" % (fmt(f2["C_d"], 0), f2["g"], f2["P0_mmHg"]), "",
          f"- 前房深度の変化：100 µL あたり {f2['dACD_per_100uL_mm']:.3f} mm、300 µL で {f2['dACD_at_300uL_mm']:.3f} mm",
          f"- 充填率 3 通り × OVD 2 種類の間の差の最大：{f2['max_abs_difference_between_conditions_mm']:.1e} mm", ""]
    vr = res["viscosity_ratio"]
    L += ["## OVD と房水の粘度の比（Discussion）", "",
          f"- 房水 {vr['mu_aqueous_Pa_s'] * 1e3:g} mPa·s。" + "、".join(
              f"{k} η₀ {v['eta0_Pa_s']:g} Pa·s → {v['ratio']:.3g} 倍（log10 {v['log10_ratio']:.2f}）" for k, v in vr["ovd"].items()), ""]
    h = res["holmen2001"]
    L += ["## Holmén 2001（Fig. 2a）", ""]
    for sid in ["S1", "S4", "S2"]:
        s = h[sid]
        L.append(f"- {sid}: C_d {fmt(s['C_d'], 0)}, g {s['g']:.5f}, β {s['beta_mm']:.3f} mm, 較正の χ² {s['chi2_cal']:.2f}, "
                 f"予測の |z| の最大 {fmt(s['max_abs_z_prediction'], 2) if s['max_abs_z_prediction'] is not None else '—'}")
        for p in s["points"]:
            L.append(f"  - {p['id']} ({p['role']}): 実測 {p['obs']:+.3f} ± {p['se']:.3f} (SE)、予測 {p['pred']:+.3f}、z {p['z']:+.2f}")
    L.append(f"- S2 の C_d の下限（Δχ² ≤ 4）：{h['S2']['C_d_lower_bound_dchi2_4']} µL/mmHg。"
             f"前後の圧差 P_p − P_a：{h['S2']['Pp_minus_Pa_mmHg_range'][0]:.3f}〜{h['S2']['Pp_minus_Pa_mmHg_range'][1]:.3f} mmHg")
    L.append("")
    m = res["mansoor"]
    L += ["## Mansoor 2020（Fig. 2b）", "",
          f"- 傾き（粘度 10 倍あたり、Yildirim 2019 の粘度）{m['slope_per_decade']:+.4f} mm（95%CI {m['slope_lo95']:+.4f}〜{m['slope_hi95']:+.4f}）",
          "- 粘度の出典を変えた傾き：" + "；".join(f"{k} {v['slope']:+.4f}（{v['lo95']:+.4f}〜{v['hi95']:+.4f}）"
                                          for k, v in m["slope_sensitivity_eta_source"].items()),
          f"- ANOVA F {m['anova']['F']:.2f}、p {m['anova']['p']:.3f}",
          f"- 2 種類の差の 90%CI の端の最大 {m['max_abs_90ci_bound']:.3f} mm",
          f"- 90%CI が 0 を含まない対：" + "；".join(f"{a}−{b} {dd:+.3f}（{lo:+.3f}〜{hi:+.3f}）" for a, b, dd, lo, hi in m["pairs_90ci_excluding_0"]),
          f"- 全体 {m['all']['mean']:.3f} ± {m['all']['sd']:.3f} mm（n {m['all']['n']}、SE {m['all']['se']:.4f}）",
          f"- モデルの水準（300 µL がすべて残った場合）：" + "、".join(f"P0 {k:g}: {v:.3f}" for k, v in m["model_level_300uL_retained"].items())
          + f" mm。実測との z {m['z_model_level_vs_pooled']:+.2f}", ""]
    for o in m["ovds"]:
        q = m["pooled"][o]
        L.append(f"  - {o}: η {m['eta_Pa_s'][o]:.3g} Pa·s、{q['mean']:.3f} ± {q['sd']:.3f}（n {q['n']}、95%CI 半幅 {q['ci95_half']:.3f}）")
    L.append("")
    nm = res["nonmatching"]
    L += ["## 合わなかったデータ（Online Resource 2）", ""]
    for k, v in nm["suzuki_S2"].items():
        L.append(f"- {k}: 実測 {v['obs']:+.3f}、静的予測 {v['pred']:+.3f}、比 {v['ratio']:.3f}、z {v['z']:+.1f}（持続 {nm['suzuki_duration_s'][k]} s）")
    L.append("- S3（Suzuki で較正）→ Holmén の z：" + "、".join(f"{k} {v:+.2f}" for k, v in nm["suzuki_S3_reverse_z_H01"].items()))
    h3 = nm["holmen2003"]
    L.append(f"- Holmén 2003 Healon：前房圧 {h3['Pa_from_H01']:.2f} mmHg から予測 {h3['pred_pct']:+.2f}%、実測 {h3['obs_pct']} ± {h3['obs_sd']}%、z {h3['z']:+.1f}")
    L.append("- 逆算した前房圧（注入後）：" + "、".join(f"{k} {v:.0f}" for k, v in h3["implied_Pa_injection"].items()) + " mmHg")
    L.append("")
    hu = res["human"]
    L += [f"## ヒト（Fig. 3、C_d = ∞、P0 = {hu['P0']} mmHg。Handzel の T1 の n 重み付き平均 {hu['P0_weighted_T1_Handzel']:.2f}）", ""]
    for name, t in hu["targets"].items():
        L.append(f"- {name}（K {hu['curves'][name]['K']:.4f} /µL）：77.6 mmHg に {t['77.6']:.1f} µL、50 mmHg に {t['50']:.1f} µL")
    L.append("- 直接の測定（Dastiridou）と眼圧計による推定（Friedenwald）の過充填量の比：" + "、".join(
        f"{p} mmHg で {v:.2f} 倍" for p, v in hu["ratio_Dastiridou_over_Friedenwald"].items()))
    L.append(f"- 前房容積に対する割合（77.6 mmHg）：" + "；".join(
        f"{v} µL で " + "、".join(f"{p['77.6']:.0f}%" for p in hu["pct_of_AC_volume"][v].values()) for v in hu["pct_of_AC_volume"]))
    pg = hu["pig_benabdallah"]
    L.append(f"- 豚眼（Ben Abdallah 2024 の 40 眼の平均 {pg['T1_mean40']:.3f} → {pg['T2_mean40']:.1f} mmHg、S2）：{pg['overfill_mean40_uL']:.1f} µL。"
             f"50 mmHg まで {pg['overfill_to_50mmHg_mean40_uL']:.1f} µL。4 群：" + "、".join(f"{k} {v:.1f}" for k, v in pg["groups_uL"].items())
             + f" µL（範囲 {pg['groups_range_uL'][0]:.1f}–{pg['groups_range_uL'][1]:.1f}）。以前の器具 2 群：" +
             "、".join(f"{k} {v:.1f}" for k, v in pg["previous_instrument_groups_uL"].items()) + " µL")
    L.append("- Friedenwald の係数の読み方：" + "；".join(
        f"{k}（K {v['K']:.4f} /µL）77.6 mmHg に {v['W_77.6']:.1f} µL、50 mmHg に {v['W_50']:.1f} µL" for k, v in hu["friedenwald_variants"].items()))
    L.append("")
    s = res["sensitivity_summary"]
    L += ["## 感度分析の幅（Online Resource 3）", ""]
    for k, v in s.items():
        L.append(f"- {k}: {v if isinstance(v, dict) else [round(x, 3) for x in v] if isinstance(v, list) else round(v, 3)}")
    L += ["", "### 豚眼：φ と後方圧の下限", "", "| φ | 下限 (mmHg) | S1 予測の |z| 最大 | S4 予測の |z| 最大 | S2 の C_d | S2 の β (mm) | Suzuki の比 UVCS / CAS |", "|---|---|---|---|---|---|---|"]
    for r in res["sensitivity"]["porcine_phi_floor"]:
        L.append(f"| {r['phi']} | {r['P_FLOOR']} | {r['S1_max_abs_z']:.2f} | {r['S4_max_abs_z']:.2f} | {r['S2_C_d']:.0f} | {r['S2_beta_mm']:.3f} | "
                 f"{r['S2_suzuki_ratio']['SU_UVCS']:.2f} / {r['S2_suzuki_ratio']['SU_CAS']:.2f} |")
    L += ["", "### 豚眼：C_d を固定（g だけを初期眼圧 0・40 mmHg の 2 点で決める）", "", "| C_d (µL/mmHg) | g (mm/µL) | 予測 3 点の z（10・20・30） | |z| 最大 | 5 点の χ²（g だけ合わせる） |", "|---|---|---|---|---|"]
    for r in res["sensitivity"]["porcine_fixed_cd"]:
        L.append(f"| {fmt(r['C_d'], 1)} | {r['S1_g']:.5f} | " + " / ".join(f"{z:+.2f}" for z in r["S1_z_pred"].values())
                 + f" | {r['S1_max_abs_z']:.2f} | {r['S2_chi2_5pts']:.1f} |")
    L += ["", "### ヒト：過充填量と前囊中央の後退（P0 24.4 mmHg）", "",
          "| K | C_d | φ | 77.6 mmHg の過充填 (µL) | 50 mmHg の過充填 (µL) | 77.6 mmHg での P_p − P_a (mmHg) | 後退 R 4.5 放物面 / R 6.0 放物面 / R 6.0 平板 (mm) |",
          "|---|---|---|---|---|---|---|"]
    for r in res["sensitivity"]["human"]:
        if r["P0"] != P0_HUMAN:
            continue
        dd = " / ".join(f"{v:.2f}" for v in r["disp_77.6"].values())
        L.append(f"| {r['K'].split(' (')[0]} | {fmt(r['C_d'], 1)} | {r['phi']} | {r['W_77.6']:.1f} | {r['W_50']:.1f} | {r['Pp_minus_Pa_77.6']:+.1f} | {dd} |")
    L += ["", "### ヒト：術前眼圧 15 mmHg（C_d = ∞、φ 0.10）", ""]
    for r in res["sensitivity"]["human"]:
        if r["P0"] == 15.0 and math.isinf(r["C_d"]) and r["phi"] == 0.10:
            L.append(f"- {r['K']}: 77.6 mmHg に {r['W_77.6']:.1f} µL、50 mmHg に {r['W_50']:.1f} µL")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def compute():
    d, obs, schemes = base_fit()
    s2 = schemes["S2"]
    res = dict(fixed=dict(K_PIG=vl.K_PIG, PHI=vl.PHI, P_FLOOR=vl.P_FLOOR, K_HUMAN=vl.K_HUMAN, G_README=vl.G_README,
                          R_DOME=lm.R_DOME, V_AC_model=lm.V_AC, OVD_cross=OVD_TYPES, P0_HUMAN=P0_HUMAN, P0_PIG=P0_PIG))
    res["overfill_sweep"] = overfill_sweep_data(s2)
    res["viscosity_ratio"] = dict(
        mu_aqueous_Pa_s=lm.MU_WATER,
        ovd={name: dict(eta0_Pa_s=c[0], ratio=c[0] / lm.MU_WATER, log10_ratio=math.log10(c[0] / lm.MU_WATER))
             for name, c in OVD_TYPES.items()})
    res["holmen2001"] = holmen2001_summary(obs, schemes)
    res["mansoor"] = mansoor(d, s2)
    res["nonmatching"] = nonmatching(d, obs, schemes)
    res["human"] = human(s2)
    res["sensitivity"] = sensitivity(d, obs)
    res["sensitivity_summary"] = summarize(res["sensitivity"])
    return res, obs, schemes


def main():
    os.makedirs(PAPER_DATA, exist_ok=True)
    res, _, _ = compute()
    with open(os.path.join(PAPER_DATA, "paper_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1,
                  default=lambda o: None if o is None else (str(o) if isinstance(o, tuple) else float(o)))
    write_md(res, os.path.join(PAPER_DATA, "paper_numbers.md"))
    print(open(os.path.join(PAPER_DATA, "paper_numbers.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
