#!/usr/bin/env python3
"""OVD の広がりを上下限で挟む（2026-11-28）。

  下限＝栓モデル：run_axi.py の計算そのまま（重力なし、注入中の各時刻）。OVD は深さいっぱいの栓になる。
  上限＝緩い山モデル：OVD が房水を抱き込んだ緩い山になると仮定し、見かけの体積を V/φ とする（φ = 充填率）。
        area_upper(V) = area_plug(min(V/φ, V_full))。V_full は出口から OVD が出始めた注入量（そこから先は満杯）。
  φ は豚眼（シェルガン）の栓の曲線と Watanabe 2026 の実測 3 点から決める。φ 以外は合わせ込まない。

    python3 bounds.py <出力フォルダ> --p33 <豚眼 H3.3> --p23 <H2.3> --p35 <H3.5> --human <ヒト＋ディスコビスコ>
                      [--p33_hg005 <H3.3、背景格子 0.05 mm>] [--p33_ref <既存 H3.3>] [--human_ref <既存ヒト>]
                      [--p33_rep <種違い...>] [--human_rep <種違い...>]
  栓の曲線を作る計算は batch_bounds.sh（満杯まで）、種違いの繰り返しは batch_bounds_seed.sh。
出力：bounds_porcine.png、bounds_human.png、bounds.md、bounds.json

面積の補間：proj_area_mm2 は背景格子の輪の単位の階段（1 段 2–3 mm²）。輪 k（外縁 r_k）は前縁がその輪の中ほどに
達したとき（分率 ≥ 0.5）に数えられるので、段が上がった注入量での本当の面積は一つ下の段と新しい段のほぼ中間。
そこで「段が上がった最初の注入量」と「前後の段の平均」の点を結んだ折れ線を栓の曲線とする（centered）。
誤差の目安として、同じ注入量に新しい段（upper）または前の段（lower）を置いた曲線でも φ を出す。
被覆率と層の厚さは注入量に対して線形補間する（compare_w26.py と同じ）。
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OBS = {50: (31.5, 5.8), 100: (74.7, 12.1), 150: (91.2, 8.8)}  # Watanabe 2026、正面の面積 mm²（平均、SD、n = 5）
EXIT_TOL = 0.01      # exited_uL がこれを超えたら「満杯」（µL）
PHI_GRID = np.round(np.arange(0.20, 1.5000001, 0.0005), 4)
VOLS = (50, 75, 100, 125, 150)
COVERS = (0.5, 0.9, 1.0)


def load(case):
    rows = list(csv.DictReader(open(os.path.join(case, "metrics.csv"))))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    s = json.load(open(os.path.join(case, "summary.json"), encoding="utf-8"))
    if "t_after_s" in d:  # 注入中だけ使う
        keep = d["t_after_s"] <= 0
        d = {k: v[keep] for k, v in d.items()}
    d["Vac"] = s["chamber_volume_uL"]
    d["args"] = s["args"]
    ex = np.nonzero(d["exited_uL"] > EXIT_TOL)[0]
    d["V_full"] = float(d["injected_uL"][ex[0]]) if len(ex) else float("nan")  # 計算した範囲で出ていなければ nan
    d["V_max"] = float(d["injected_uL"][-1])
    return d


class Plug:
    """栓の曲線（体積 → 面積・被覆率・層の厚さ）。V_full より先は V_full の値で頭打ち。"""

    def __init__(self, d, mode="centered"):
        self.d = d
        V, A = d["injected_uL"], d["proj_area_mm2"]
        self.Vcap = d["V_full"] if d["V_full"] == d["V_full"] else d["V_max"]
        self.full = d["V_full"] == d["V_full"]
        use = V <= self.Vcap + 1e-9
        V, A = V[use], np.maximum.accumulate(A[use])
        jump = np.nonzero(np.diff(A) > 1e-9)[0] + 1
        pv, pa = [0.0], [0.0]
        prev = A[0]
        for i in jump:
            new = A[i]
            pv.append(V[i])
            pa.append({"centered": 0.5 * (prev + new), "upper": new, "lower": prev}[mode])
            prev = new
        pv.append(V[-1]); pa.append(pa[-1])  # 最後の段から満杯（または計算の終わり）までは平らにする
        self.pv, self.pa = np.array(pv), np.array(pa)
        self.A_max = float(self.pa[-1])

    def _beyond(self, v, y):
        # 満杯まで計算していない曲線は、計算した範囲の外を「未計算」（nan）にする。外挿しない
        return y if self.full else np.where(np.asarray(v) > self.Vcap + 1e-9, np.nan, y)

    def area(self, v):
        return self._beyond(v, np.interp(np.minimum(v, self.Vcap), self.pv, self.pa))

    def raw(self, key, v):
        d = self.d
        return self._beyond(v, np.interp(np.minimum(v, self.Vcap), d["injected_uL"], d[key]))

    def inv_area(self, a):
        """面積 a になる見かけの体積（届かなければ nan）"""
        if a > self.A_max:
            return float("nan")
        # pa は単調非減少。最初に a に達する体積
        i = int(np.searchsorted(self.pa, a, side="left"))
        if i == 0:
            return 0.0
        a0, a1, v0, v1 = self.pa[i - 1], self.pa[i], self.pv[i - 1], self.pv[i]
        return float(v0 + (a - a0) / (a1 - a0) * (v1 - v0)) if a1 > a0 else float(v1)


def phi_point(p, v, m):
    vs = p.inv_area(m)
    return v / vs if vs == vs and vs > 0 else float("nan")


def phi_set(p, v, lo, hi):
    """|area(v/φ) − m| ≤ s を満たす φ の範囲（グリッド上）。連続でなければ区間のリスト"""
    a = p.area(v / PHI_GRID)
    ok = (a >= lo - 1e-9) & (a <= hi + 1e-9)
    if not ok.any():
        return []
    idx = np.nonzero(ok)[0]
    br = np.nonzero(np.diff(idx) > 1)[0]
    segs, s0 = [], 0
    for b in list(br) + [len(idx) - 1]:
        segs.append([float(PHI_GRID[idx[s0]]), float(PHI_GRID[idx[b]])]); s0 = b + 1
    return segs


def porcine(p):
    """φ_i、±SD の φ の範囲、共通部分、最小値、SD 重み付き最小二乗"""
    r = dict(points={})
    for v, (m, s) in OBS.items():
        r["points"][v] = dict(obs=m, sd=s, plug_area=float(p.area(v)), phi=phi_point(p, v, m),
                              phi_at_plus_sd=phi_point(p, v, m + s), phi_at_minus_sd=phi_point(p, v, m - s),
                              phi_sets=phi_set(p, v, m - s, m + s), V_app_uL=p.inv_area(m),
                              status="ok" if m <= p.A_max else ("exceeds_full_plug" if p.full else "not_computed"))
    # 共通部分（グリッドで）
    ok = np.ones_like(PHI_GRID, bool)
    for v, (m, s) in OBS.items():
        a = p.area(v / PHI_GRID)
        ok &= (a >= m - s - 1e-9) & (a <= m + s + 1e-9)
    ok_phys = ok & (PHI_GRID <= 1.0)
    r["common"] = [float(PHI_GRID[ok_phys].min()), float(PHI_GRID[ok_phys].max())] if ok_phys.any() else None
    phis = [r["points"][v]["phi"] for v in OBS]
    r["phi_min"] = float(np.nanmin(phis)) if np.isfinite(phis).any() else float("nan")
    chi = np.zeros_like(PHI_GRID)
    for v, (m, s) in OBS.items():
        chi += ((p.area(v / PHI_GRID) - m) / s) ** 2
    phys = PHI_GRID <= 1.0
    chi = np.where(np.isfinite(chi), chi, np.inf)  # 未計算の範囲にかかる φ は使わない
    i = int(np.argmin(np.where(phys, chi, np.inf)))
    if not np.isfinite(chi[i]):  # 3 点そろって計算できる φ がない
        r.update(phi_wls=float("nan"), chi2_min=float("nan"), phi_wls_1sigma=[float("nan")] * 2,
                 wls_resid_sd={v: float("nan") for v in OBS}, phi_wls_at_bound=False)
        return r
    within = phys & (chi <= chi[i] + 1.0)
    r["phi_wls"] = float(PHI_GRID[i])
    r["chi2_min"] = float(chi[i])
    r["phi_wls_1sigma"] = [float(PHI_GRID[within].min()), float(PHI_GRID[within].max())]
    r["wls_resid_sd"] = {v: float((p.area(v / PHI_GRID[i]) - m) / s) for v, (m, s) in OBS.items()}
    r["phi_wls_at_bound"] = bool(i == int(np.nonzero(phys)[0].max()))
    return r


def first_reach(vgrid, y, c):
    k = np.nonzero(y >= c - 1e-9)[0]
    return float(vgrid[k[0]]) if len(k) else float("nan")


def human(h, phis):
    vg = np.round(np.arange(0.0, 220.0001, 0.05), 3)
    Vac = h.d["Vac"]
    lower = dict(cover=h.raw("capsule_cover", vg), layer=h.raw("capsule_layer_mm", vg))
    res = dict(Vac=Vac, V_full=h.d["V_full"], thresholds={}, at_volumes={})
    ups = {}
    for name, phi in phis.items():
        ups[name] = dict(phi=phi, cover=h.raw("capsule_cover", vg / phi), layer_app=h.raw("capsule_layer_mm", vg / phi))
        ups[name]["layer_sub"] = phi * ups[name]["layer_app"]
        # 見かけの体積が満杯を超えた後は、さらに入れた OVD が山の中の房水を押し出すはずなので、φ 倍は下限にすぎない
        ups[name]["sat"] = vg / phi > h.Vcap + 1e-9
        ups[name]["V_sat_uL"] = phi * h.Vcap
    for c in COVERS:
        e = dict(lower_uL=first_reach(vg, lower["cover"], c))
        for name, u in ups.items():
            e[f"upper_{name}_uL"] = first_reach(vg, u["cover"], c)
        res["thresholds"][c] = {k: dict(uL=v, pct_Vac=100 * v / Vac) for k, v in e.items()}
    for v in VOLS:
        j = int(round(v / 0.05))
        e = dict(plug=dict(cover=float(lower["cover"][j]), layer_mm=float(lower["layer"][j])))
        for name, u in ups.items():
            e[name] = dict(cover=float(u["cover"][j]), layer_app_mm=float(u["layer_app"][j]),
                           layer_sub_mm=float(u["layer_sub"][j]), layer_sub_is_lower_limit=bool(u["sat"][j]),
                           V_app_uL=min(v / u["phi"], h.Vcap))
        res.setdefault("V_mound_fills_uL", {k: u["V_sat_uL"] for k, u in ups.items()})
        res["at_volumes"][v] = e
    return res, vg, lower, ups


def fmt(x, nd=2):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--p33", required=True)
    ap.add_argument("--p23")
    ap.add_argument("--p35")
    ap.add_argument("--human", required=True)
    ap.add_argument("--p33_hg005")
    ap.add_argument("--p33_ref")
    ap.add_argument("--human_ref")
    ap.add_argument("--p33_rep", nargs="*", default=[], help="H 3.3 の繰り返し（マーカーの種だけ違う）")
    ap.add_argument("--human_rep", nargs="*", default=[], help="ヒトの繰り返し（マーカーの種・マーカー体積のわずかな違い）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    J = dict(obs=OBS, exit_tol_uL=EXIT_TOL, phi_grid=[float(PHI_GRID[0]), float(PHI_GRID[-1]), 0.0005], porcine={})

    cases = {"H3.3": a.p33, "H2.3": a.p23, "H3.5": a.p35}
    P = {}
    for k, c in cases.items():
        if not c:
            continue
        d = load(c)
        P[k] = {m: Plug(d, m) for m in ("centered", "upper", "lower")}
        r = porcine(P[k]["centered"])
        r["interp_check"] = {m: {v: phi_point(P[k][m], v, OBS[v][0]) for v in OBS} for m in ("upper", "lower")}
        r.update(case=c, Vac=d["Vac"], V_full=d["V_full"], V_max=d["V_max"], A_max=P[k]["centered"].A_max,
                 pi_A2=math.pi * d["args"]["A"] ** 2, H=d["args"]["H"])
        J["porcine"][k] = r
    base = J["porcine"]["H3.3"]
    pc = P["H3.3"]["centered"]
    if a.p33_hg005:  # 背景格子 0.05 mm（150 µL まで）：届く点だけ
        ph = Plug(load(a.p33_hg005), "centered")
        J["hg005_check"] = {v: (phi_point(ph, v, OBS[v][0]) if (ph.inv_area(OBS[v][0]) == ph.inv_area(OBS[v][0])) else None)
                            for v in OBS}
        J["hg005_check"]["V_max"] = ph.d["V_max"]
    if a.p33_ref:  # 既存の 150 µL の計算との一致（同じ設定、マーカー数だけ違う）
        ref = load(a.p33_ref)
        J["ref_check_porcine"] = {v: [float(np.interp(v, ref["injected_uL"], ref["proj_area_mm2"])),
                                      float(np.interp(v, pc.d["injected_uL"], pc.d["proj_area_mm2"]))] for v in OBS}

    # 繰り返し（種違い）での φ
    prep = {}
    for c in a.p33_rep:
        q = Plug(load(c), "centered")
        prep[c] = q
        r = porcine(q)
        J.setdefault("porcine_rep", {})[c] = dict(phi={v: r["points"][v]["phi"] for v in OBS}, phi_min=r["phi_min"],
                                                 phi_wls=r["phi_wls"], phi_wls_1sigma=r["phi_wls_1sigma"], common=r["common"],
                                                 V_full=q.d["V_full"], seed=q.d["args"].get("seed"))
    if a.p33_rep:
        allr = [base] + [J["porcine_rep"][c] for c in a.p33_rep]
        J["porcine_rep_range"] = dict(
            phi={v: [min(x["points"][v]["phi"] if "points" in x else x["phi"][v] for x in allr),
                     max(x["points"][v]["phi"] if "points" in x else x["phi"][v] for x in allr)] for v in OBS},
            phi_min=[min(x["phi_min"] for x in allr), max(x["phi_min"] for x in allr)],
            phi_wls=[min(x["phi_wls"] for x in allr), max(x["phi_wls"] for x in allr)])

    phis = {"phi_min": base["phi_min"], "phi_wls": base["phi_wls"]}
    hd = load(a.human)
    hp = Plug(hd, "centered")
    hres, vg, lower, ups = human(hp, phis)
    J["human"] = hres
    J["human"]["case"] = a.human
    J["human"]["phis"] = phis
    hrep = {}
    for c in a.human_rep:
        q = Plug(load(c), "centered")
        hrep[c] = human(q, phis)
        J.setdefault("human_rep", {})[c] = dict(res=hrep[c][0], seed=q.d["args"].get("seed"), nmark=q.d["args"].get("nmark"))
    if a.human_rep:
        allh = [hres] + [hrep[c][0] for c in a.human_rep]
        rng_ = dict(thresholds={}, at_volumes={}, V_full=[min(x["V_full"] for x in allh), max(x["V_full"] for x in allh)])
        for cv in COVERS:
            rng_["thresholds"][cv] = {k: [min(x["thresholds"][cv][k]["uL"] for x in allh), max(x["thresholds"][cv][k]["uL"] for x in allh)]
                                      for k in hres["thresholds"][cv]}
        for v in VOLS:
            rng_["at_volumes"][v] = {k: {kk: [min(x["at_volumes"][v][k][kk] for x in allh), max(x["at_volumes"][v][k][kk] for x in allh)]
                                         for kk in hres["at_volumes"][v][k] if isinstance(hres["at_volumes"][v][k][kk], float)}
                                     for k in hres["at_volumes"][v]}
        J["human_rep_range"] = rng_
    if a.human_ref:
        ref = load(a.human_ref)
        J["ref_check_human"] = {v: [float(np.interp(v, ref["injected_uL"], ref["capsule_cover"])),
                                    float(np.interp(v, hd["injected_uL"], hd["capsule_cover"]))] for v in (50, 75, 100, 125)}

    # ---- 図：豚眼 ----
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    vv = np.linspace(0, 300, 1201)
    d = pc.d
    ax.step(d["injected_uL"][d["injected_uL"] <= pc.Vcap], np.maximum.accumulate(d["proj_area_mm2"][d["injected_uL"] <= pc.Vcap]),
            where="post", color="0.7", lw=0.8, label="plug, raw (ring steps)")
    ax.plot(vv, pc.area(vv), color="k", lw=2, label="lower bound: plug (no gravity)")
    for i, q in enumerate(prep.values()):
        ax.plot(vv, q.area(vv), color="0.45", lw=0.8, label="plug, other marker seeds" if i == 0 else None)
    for name, ls, col in (("phi_min", "--", "C3"), ("phi_wls", "-.", "C0")):
        ax.plot(vv, pc.area(vv / phis[name]), ls=ls, color=col, lw=2,
                label=f"upper bound: area_plug(V/phi), phi = {phis[name]:.3f} ({'min of phi_i' if name == 'phi_min' else 'SD-weighted LSQ'})")
    for v, (m, s) in OBS.items():
        ax.errorbar(v, m, yerr=s, fmt="o", color="C1", ms=7, capsize=4, zorder=5,
                    label="Watanabe 2026 (mean +/- SD, n = 5)" if v == 50 else None)
        q = base["points"][v]
        ax.annotate(f"phi_i = {q['phi']:.3f}" if q["status"] == "ok" else f"phi_i: {q['status']}",(v, m), xytext=(6, -16), textcoords="offset points", fontsize=8, color="C1")
    ax.axvline(base["V_full"], color="0.5", ls=":", lw=1)
    ax.text(base["V_full"], 4, f" OVD exits\n {base['V_full']:.0f} uL", fontsize=8, color="0.4")
    ax.axhline(base["pi_A2"], color="0.5", ls=":", lw=1)
    ax.text(215, base["pi_A2"] + 1.5,f"pi A^2 = {base['pi_A2']:.0f} mm2", fontsize=8, color="0.4")
    ax.set_xlim(0, 300); ax.set_ylim(0, 150)
    ax.set_xlabel("injected volume (uL)"); ax.set_ylabel("frontal OVD area (mm2)")
    ax.set_title(f"Porcine eye + Shellgan: A 6.6 mm, H 3.3 mm (chamber {base['Vac']:.0f} uL)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axs[1]
    for k, col in (("H2.3", "C2"), ("H3.3", "k"), ("H3.5", "C4")):
        if k not in P:
            continue
        r = J["porcine"][k]
        ax.plot(vv, P[k]["centered"].area(vv), color=col, lw=1.8, label=f"plug {k} mm (chamber {r['Vac']:.0f} uL)")
        ax.plot(vv, P[k]["centered"].area(vv / r["phi_wls"]), color=col, lw=1.2, ls="-.",
                label=f"  V/phi, phi_LSQ = {r['phi_wls']:.3f}")
    for v, (m, s) in OBS.items():
        ax.errorbar(v, m, yerr=s, fmt="o", color="C1", ms=7, capsize=4, zorder=5)
    ax.set_xlim(0, 300); ax.set_ylim(0, 150)
    ax.set_xlabel("injected volume (uL)"); ax.set_ylabel("frontal OVD area (mm2)")
    ax.set_title("Sensitivity to anterior chamber depth H", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bounds_porcine.png"), dpi=150); plt.close(fig)

    # ---- 図：ヒト ----
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    u0 = ups["phi_min"]
    ax.fill_between(vg, lower["cover"], u0["cover"], color="C0", alpha=0.15, label="range between bounds (phi_min)")
    ax.plot(vg, lower["cover"], color="k", lw=2, label="lower bound: plug")
    ax.plot(vg, ups["phi_min"]["cover"], color="C3", ls="--", lw=2, label=f"upper bound, phi = {phis['phi_min']:.3f} (min)")
    ax.plot(vg, ups["phi_wls"]["cover"], color="C0", ls="-.", lw=2, label=f"upper bound, phi = {phis['phi_wls']:.3f} (LSQ)")
    for i, (_, _vg, lo_, up_) in enumerate(hrep.values()):
        ax.plot(_vg, lo_["cover"], color="0.45", lw=0.7, label="other marker seeds (plug / phi_min)" if i == 0 else None)
        ax.plot(_vg, up_["phi_min"]["cover"], color="C3", lw=0.7, alpha=0.6)
    ax.axvline(hres["Vac"], color="0.5", ls=":", lw=1)
    ax.text(hres["Vac"], 0.45,f" chamber\n {hres['Vac']:.0f} uL", fontsize=8, color="0.4")
    ax.set_xlim(0, 200); ax.set_ylim(0, 1.05)
    ax.set_xlabel("injected volume (uL)"); ax.set_ylabel("central capsule covered (r <= 3.5 mm), fraction")
    ax.set_title("Human eye (A 5.5, H 3.0 mm) + DisCoVisc: capsule coverage", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax = axs[1]
    ax.plot(vg, lower["layer"], color="k", lw=2, label="plug (dense OVD)")
    for name, col, ls in (("phi_min", "C3", "--"), ("phi_wls", "C0", "-.")):
        u = ups[name]
        ax.plot(vg, u["layer_app"], color=col, ls=ls, lw=1.2, label=f"upper phi = {u['phi']:.3f}: apparent mound height")
        ax.plot(vg, np.where(u["sat"], np.nan, u["layer_sub"]), color=col, ls=ls, lw=2.2,
                label=f"upper phi = {u['phi']:.3f}: OVD content (phi x height), until mound fills chamber")
    ax.set_xlim(0, 200); ax.set_ylim(0, 3.2)
    ax.set_xlabel("injected volume (uL)"); ax.set_ylabel("mean layer on central capsule (mm)")
    ax.set_title("Layer thickness over central capsule", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "bounds_human.png"), dpi=150); plt.close(fig)

    # ---- 表 ----
    L = ["# 上下限（栓＝下限、緩い山＝上限）", "",
         f"出口から OVD が出始めた量（exited_uL > {EXIT_TOL} µL）を満杯とし、そこから先は頭打ち。φ のグリッドは 0.0005 刻み。", "",
         "## 1. 豚眼（シェルガン）で決めた φ", "",
         "| 前房深度 H | 容積 µL | 満杯 µL | 面積の上限 mm² | 注入量 µL | 実測 mm² | 栓の面積 mm² | φ_i | φ（実測＋SD）〜φ（実測−SD） | ±SD に入る φ の区間 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in J["porcine"].items():
        for v in OBS:
            q = r["points"][v]
            sets = "; ".join(f"{s[0]:.3f}–{s[1]:.3f}" for s in q["phi_sets"]) or "なし"
            L.append(f"| {r['H']} | {r['Vac']:.1f} | {fmt(r['V_full'], 1)} | {r['A_max']:.1f} | {v} | {q['obs']} ± {q['sd']} | {q['plug_area']:.1f} | "
                     f"{fmt(q['phi'], 3) if q['status'] == 'ok' else ('満杯でも届かない' if q['status'] == 'exceeds_full_plug' else '未計算')} | {fmt(q['phi_at_plus_sd'], 3)}〜{fmt(q['phi_at_minus_sd'], 3)} | {sets} |")
    L += ["", "| H | 3 点の ±SD 区間の共通部分（φ ≤ 1） | φ_i の最小 | 最小二乗の φ（SD 重み） | 最小二乗の φ の幅（Δχ² ≤ 1） | χ² | 残差（SD 単位、50/100/150） |",
          "|---|---|---|---|---|---|---|"]
    for k, r in J["porcine"].items():
        com = f"{r['common'][0]:.3f}–{r['common'][1]:.3f}" if r["common"] else "**なし**"
        res = " / ".join(f"{r['wls_resid_sd'][v]:+.2f}" for v in OBS)
        L.append(f"| {r['H']} | {com} | {fmt(r['phi_min'], 3)} | {r['phi_wls']:.3f}{'（φ = 1 の端）' if r['phi_wls_at_bound'] else ''} | "
                 f"{r['phi_wls_1sigma'][0]:.3f}–{r['phi_wls_1sigma'][1]:.3f} | {r['chi2_min']:.2f} | {res} |")
    L += ["", "補間による φ の誤差の目安（H 3.3）：段の中間を結ぶ曲線（本文の値）のほか、段が上がった注入量に新しい段・前の段を置いた曲線で φ_i を出した。", "",
          "| 注入量 µL | 中間（採用） | 新しい段 | 前の段 | 背景格子 0.05 mm |", "|---|---|---|---|---|"]
    for v in OBS:
        hgv = J.get("hg005_check", {}).get(v) if "hg005_check" in J else None
        L.append(f"| {v} | {fmt(base['points'][v]['phi'], 3)} | {fmt(base['interp_check']['upper'][v], 3)} | {fmt(base['interp_check']['lower'][v], 3)} | "
                 f"{fmt(hgv, 3) if 'hg005_check' in J else '未計算'} |")
    if "hg005_check" in J:
        L.append(f"\n背景格子 0.05 mm の計算は {J['hg005_check']['V_max']:.0f} µL までなので、見かけの体積がそれを超える点は「—」。")
    if "porcine_rep" in J:
        L += ["", "マーカーを置く列の種（seed）だけ変えた繰り返し（H 3.3）：", "",
              "| 計算 | seed | 満杯 µL | φ_i 50 / 100 / 150 | φ_i の最小 | 最小二乗の φ | 共通部分 |", "|---|---|---|---|---|---|---|"]
        rows_ = [("採用（" + os.path.basename(base["case"].rstrip("/")) + "）", pc.d["args"].get("seed"), base["V_full"], {v: base["points"][v]["phi"] for v in OBS},
                  base["phi_min"], base["phi_wls"], base["common"])]
        rows_ += [(os.path.basename(c.rstrip("/")), x["seed"], x["V_full"], x["phi"], x["phi_min"], x["phi_wls"], x["common"])
                  for c, x in J["porcine_rep"].items()]
        for nm, sd, vf, ph, pm, pw, cm in rows_:
            L.append(f"| {nm} | {sd} | {fmt(vf, 1)} | {' / '.join(fmt(ph[v], 3) for v in OBS)} | {fmt(pm, 3)} | {fmt(pw, 3)} | "
                     f"{f'{cm[0]:.3f}–{cm[1]:.3f}' if cm else 'なし'} |")
    H = J["human"]
    HR = J.get("human_rep_range")

    def rg(x, nd=1):
        return f"［{x[0]:.{nd}f}–{x[1]:.{nd}f}］" if HR else ""
    L += ["", f"## 2. ヒト（A 5.5、H 3.0 mm、容積 {H['Vac']:.1f} µL）＋ディスコビスコ：前嚢中央（r ≤ 3.5 mm）", "",
          f"満杯（OVD が出口から出始める）{fmt(H['V_full'], 1)} µL。上限は φ_min = {phis['phi_min']:.3f}、φ_LSQ = {phis['phi_wls']:.3f}。", "",
          "### 被覆率がその値に達する注入量", "",
          "| 被覆率 | 下限側の注入量（栓） | 上限側（φ_min） | 上限側（φ_LSQ） |", "|---|---|---|---|"]
    for c in COVERS:
        t = H["thresholds"][c]
        tr = HR["thresholds"][c] if HR else {}
        L.append(f"| {int(c * 100)}% | {fmt(t['lower_uL']['uL'], 1)} µL（{fmt(t['lower_uL']['pct_Vac'], 0)}%）{rg(tr.get('lower_uL'))} | "
                 f"{fmt(t['upper_phi_min_uL']['uL'], 1)} µL（{fmt(t['upper_phi_min_uL']['pct_Vac'], 0)}%）{rg(tr.get('upper_phi_min_uL'))} | "
                 f"{fmt(t['upper_phi_wls_uL']['uL'], 1)} µL（{fmt(t['upper_phi_wls_uL']['pct_Vac'], 0)}%）{rg(tr.get('upper_phi_wls_uL'))} |")
    L += ["", "注入量が少なくて済むのは上限側（緩い山）。% は前房容積に対する割合。"
          + (f"［ ］はマーカーの種などだけ違う {1 + len(J['human_rep'])} 本の計算の最小–最大（数値の揺らぎ）。"
             f"満杯の注入量は {HR['V_full'][0]:.1f}–{HR['V_full'][1]:.1f} µL。" if HR else ""), "",
          "### 注入量ごとの被覆率と層の厚さ", "",
          "| 注入量 µL（容積比） | 被覆率 栓 | 被覆率 φ_min | 被覆率 φ_LSQ | 層 栓 mm | 層 φ_min 見かけ / OVD 分 mm | 層 φ_LSQ 見かけ / OVD 分 mm |",
          "|---|---|---|---|---|---|---|"]
    def sub(e):
        return ("≥" if e["layer_sub_is_lower_limit"] else "") + f"{e['layer_sub_mm']:.2f}"
    for v in VOLS:
        e = H["at_volumes"][v]
        er = HR["at_volumes"][v] if HR else None
        L.append(f"| {v}（{100 * v / H['Vac']:.0f}%） | {e['plug']['cover']:.2f}{rg(er['plug']['cover'], 2) if er else ''} | "
                 f"{e['phi_min']['cover']:.2f}{rg(er['phi_min']['cover'], 2) if er else ''} | "
                 f"{e['phi_wls']['cover']:.2f}{rg(er['phi_wls']['cover'], 2) if er else ''} | "
                 f"{e['plug']['layer_mm']:.2f} | {e['phi_min']['layer_app_mm']:.2f} / {sub(e['phi_min'])} | "
                 f"{e['phi_wls']['layer_app_mm']:.2f} / {sub(e['phi_wls'])} |")
    vs = H["V_mound_fills_uL"]
    L += ["", "- 上限で「正面から見て覆われた」ことは、OVD が前嚢に密に接していることを意味しない。緩い山には房水が混じり、層の OVD 分は見かけの厚さの φ 倍。",
          f"- 緩い山が満杯になる注入量（φ × 満杯）は φ_min で {vs['phi_min']:.1f} µL、φ_LSQ で {vs['phi_wls']:.1f} µL。"
          "それより多く入れると山の中の房水が押し出されるはずなので、OVD 分の厚さ φ × 見かけは下限（表の「≥」）。",
          "- φ は豚眼＋シェルガン（Watanabe 2026）から決めた値で、ヒト＋ディスコビスコにそのまま移せる根拠はない。",
          "- 被覆率は背景格子の輪の単位で階段状（前嚢中央の縁の輪 1 つで約 5.6%）。注入量の刻みは 1.1 µL。"]
    open(os.path.join(a.out, "bounds.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(a.out, "bounds.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
