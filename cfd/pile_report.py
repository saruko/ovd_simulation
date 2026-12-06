#!/usr/bin/env python3
"""pile_cell.py の一括計算（batch_pile.sh）から図と表を作る（2026-11-29）。

    python3 pile_report.py <計算のフォルダ> <出力フォルダ>
出力：pile_sections.png、pile_contact_time.png、pile_contact_phi.png、pile.md、pile.json
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def load(name):
    d = os.path.join(SRC, name)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    s = json.load(open(os.path.join(d, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    m = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    # 山全体の充填率：OVD の体積 /（箱の底面積 × 山の高さ）。山の高さはマーカーの平均の高さの 2 倍とする
    # （一様な層なら厚さと一致する。初めの円の積み重ねでも φ0 に一致する）。pile_cell.py の phi_mean は
    # 頂の高さをマーカーの高さの 99.9 パーセンタイルにしており、山から離れて上の房水に運ばれた少数の
    # マーカー（0.1% 程度）で頂が 1.0 → 1.4 mm に跳ねたため使わない（2026-11-29）。
    m["phi_pile"] = m["phi_mean"] * m["z_top_mm"] / (2 * m["z_mean_mm"])
    return dict(name=name, s=s, m=m, dir=d)


def first_cross(t, y, level):
    """y が初めて level 以上になる t（直前の点と線形補間）。届かなければ None"""
    idx = np.nonzero(y >= level)[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))


def at_t(t, y, t0):
    return None if t0 is None else float(np.interp(t0, t, y))


cases = {}
for p in sorted(glob.glob(os.path.join(SRC, "*", "summary.json"))):
    nm = os.path.basename(os.path.dirname(p))
    c = load(nm)
    if c:
        cases[nm] = c

table = []
for nm, c in cases.items():
    s, m = c["s"], c["m"]
    a = s["args"]
    t = m["tstar"]
    r = dict(case=nm, ovd=a["ovd"], d_mm=a["d"], h0_mm=round(s["h0_mm"], 3), phi0=a["phi0"] if not a["single"] else None,
             k=a["k"], hfrac=a["hfrac"], T0_s=s["T0_s"], tstar_end=float(t[-1]), steps=int(m["step"][-1]))
    for key, lab in (("f_wall05", "f05"), ("f_wall09", "f09")):
        for lev in (0.5, 0.9):
            ts = first_cross(t, m[key], lev)
            r[f"tstar_{lab}_{int(lev * 10)}"] = ts
            r[f"phiwall_at_{lab}_{int(lev * 10)}"] = at_t(t, m["phi_wall"], ts)
            r[f"phipile_at_{lab}_{int(lev * 10)}"] = at_t(t, m["phi_pile"], ts)
    for key in ("f_wall05", "f_wall09", "phi_wall", "phi_pile", "c_row1", "z_top_mm"):
        r[f"{key}_0"] = float(m[key][0]); r[f"{key}_end"] = float(m[key][-1])
    r["overpack_0"] = float(m["overpack_frac"][0]); r["overpack_end"] = float(m["overpack_frac"][-1])
    r["overpack_max"] = float(m["overpack_frac"].max())
    r["vol_err_max"] = float(np.max(np.abs(m["vol_err_frac"])))
    r["u_top0_over_scale"] = (s["u_top0_mm_s"] / s["u_scale_mm_s"]) if s.get("u_scale_mm_s") else None
    r["max_disp_mm"] = s.get("max_disp_mm")
    r["elapsed_min"] = s["elapsed_s"] / 60
    table.append(r)
T = {r["case"]: r for r in table}


def g(nm, key):
    return T[nm][key] if nm in T else None


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if abs(x) >= 100:
            return f"{x:.0f}"
        return f"{x:.{nd}g}"
    return str(x)


# ---------- 図 1：断面の時間変化 ----------
def sections():
    reps = [n for n in ("S_d20_h1_p56_k1", "D_d20_h1_p71_k1", "D_d20_h1_p785_k1") if n in cases]
    if not reps:
        return
    keys_want = ["0", "1", "3", "10", "30", "end"]
    fig, axes = plt.subplots(len(reps), len(keys_want), figsize=(2.3 * len(keys_want), 2.4 * len(reps) + 0.4), squeeze=False)
    for ii, nm in enumerate(reps):
        z = np.load(os.path.join(cases[nm]["dir"], "snaps.npz"))
        re, ze = z["redges"], z["zedges"]
        h0 = cases[nm]["s"]["h0_mm"]
        for jj, kk in enumerate(keys_want):
            ax = axes[ii, jj]
            key = f"c_{kk}"
            if key not in z.files:
                ax.axis("off"); continue
            c = z[key]
            ts = float(z["tstar_end"]) if kk == "end" else float(kk)
            ax.pcolormesh(re - re[0], ze, c.T, cmap="viridis", vmin=0, vmax=1, shading="flat")
            ax.set_xlim(0, re[-1] - re[0]); ax.set_ylim(0, h0 + 0.1); ax.set_aspect("equal")
            m = cases[nm]["m"]
            i = int(np.argmin(np.abs(m["tstar"] - ts)))
            ax.set_title(f"t* = {ts:.3g}\nf05 {m['f_wall05'][i]:.2f}, phi_w {m['phi_wall'][i]:.2f}", fontsize=8)
            ax.tick_params(labelsize=7)
            if jj == 0:
                a = cases[nm]["s"]["args"]
                ax.set_ylabel(f"{a['ovd']} phi0 {a['phi0']}\nz (mm)", fontsize=8)
            if ii == len(reps) - 1:
                ax.set_xlabel("x (mm)", fontsize=8)
    fig.suptitle("d 0.2 mm, h 1 mm, gravity only: OVD fraction in the unit cell (bottom = anterior capsule). Rows: ShellGAN phi0 0.56, DisCoVisc phi0 0.71, DisCoVisc phi0 0.785", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pile_sections.png"), dpi=140); plt.close(fig)


# ---------- 図 2：f_wall と t* ----------
COL = {0.56: "#0072B2", 0.71: "#E69F00", 0.785: "#009E73"}
LS = {1.0: "-", 100.0: "--", 1000.0: ":"}


def contact_time():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    for p in (0.56, 0.71, 0.785):
        for k in (1, 100, 1000):
            nm = f"D_d20_h1_p{str(p)[2:]}_k{k}"
            if nm in cases:
                m = cases[nm]["m"]
                ax.plot(m["tstar"][1:], m["f_wall05"][1:], color=COL[p], ls=LS[float(k)], label=f"phi0 {p}, k {k}")
    ax.set_title("(a) DisCoVisc d 0.2, h 1: contact f_wall (c >= 0.5)", fontsize=9)
    ax = axes[0, 1]
    for p in (0.56, 0.71, 0.785):
        for k in (1, 100, 1000):
            nm = f"D_d20_h1_p{str(p)[2:]}_k{k}"
            if nm in cases:
                m = cases[nm]["m"]
                ax.plot(m["tstar"][1:], m["f_wall09"][1:], color=COL[p], ls=LS[float(k)], label=f"phi0 {p}, k {k}")
    ax.set_title("(b) same, threshold c >= 0.9", fontsize=9)
    ax = axes[1, 0]
    for p in (0.56, 0.71, 0.785):
        for suf, ls, lab in (("_k1", "-", "grid d/20"), ("_k1_hg10", "--", "grid d/10")):
            nm = f"D_d20_h1_p{str(p)[2:]}{suf}"
            if nm in cases:
                m = cases[nm]["m"]
                ax.plot(m["tstar"][1:], m["f_wall05"][1:], color=COL[p], ls=ls, label=f"phi0 {p}, {lab}")
    for nm, col, lab in (("D_d20_h1_p71_k1_fineFE", "k", "phi0 0.71, finer FE"),
                         ("D_d20_h1_p71_k1_ncol1", "0.5", "phi0 0.71, 1 column"),
                         ("D_d20_h1_p71_k1_ncol8", "#CC79A7", "phi0 0.71, 8 columns"),
                         ("D_d20_h1_p71_k1_gap1", "#D55E00", "phi0 0.71, initial gap 1 cell"),
                         ("D_d20_h1_p71_k1_psiadv", "#56B4E9", "phi0 0.71, stream-function advection")):
        if nm in cases:
            m = cases[nm]["m"]
            ax.plot(m["tstar"][1:], m["f_wall05"][1:], color=col, lw=0.9, label=lab)
    ax.set_title("(c) numerical sensitivity (f_wall, c >= 0.5; k 1)", fontsize=9)
    ax = axes[1, 1]
    for nm, col, ls, lab in (("D_d20_h1_p71_k1", COL[0.71], "-", "DisCoVisc d0.2 h1"),
                             ("D_d20_h2_p71_k1", COL[0.71], "--", "DisCoVisc d0.2 h2"),
                             ("D_d30_h1_p71_k1", "#D55E00", "-", "DisCoVisc d0.3 h0.9"),
                             ("D_d30_h2_p71_k1", "#D55E00", "--", "DisCoVisc d0.3 h2.1"),
                             ("S_d20_h1_p71_k1", "#CC79A7", "-", "Healon/ShellGAN d0.2 h1 k1"),
                             ("S_d20_h1_p71_k1000", "#CC79A7", ":", "ShellGAN d0.2 h1 k1000"),
                             ("D_d20_h2_p56_k1", COL[0.56], "--", "DisCoVisc d0.2 h2 phi0 0.56"),
                             ("D_d20_h1_p56_k1", COL[0.56], "-", "DisCoVisc d0.2 h1 phi0 0.56"),
                             ("S_d20_h1_p56_k1", "#CC79A7", "-.", "ShellGAN d0.2 h1 phi0 0.56")):
        if nm in cases:
            m = cases[nm]["m"]
            ax.plot(m["tstar"][1:], m["f_wall05"][1:], color=col, ls=ls, label=lab.replace("Healon/", ""))
    ax.set_title("(d) pile height, thread diameter, OVD (phi0 0.71 unless noted)", fontsize=9)
    for ax in axes.ravel():
        ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
        ax.set_xlabel("t* = t * drho * g * k * h / eta0"); ax.set_ylabel("f_wall")
        ax.axhline(0.5, color="0.6", lw=0.6); ax.axhline(0.9, color="0.6", lw=0.6)
        ax.legend(fontsize=6.5, ncol=2, loc="upper left")
    # 上の軸：ディスコビスコ、自重、h 1 mm の実時間（分）
    if "D_d20_h1_p71_k1" in cases:
        T0 = cases["D_d20_h1_p71_k1"]["s"]["T0_s"]
        sec = axes[0, 0].secondary_xaxis("top", functions=(lambda x: x * T0 / 60, lambda y: y * 60 / T0))
        sec.set_xlabel(f"real time for DisCoVisc, gravity only, h 1 mm (min; T0 = {T0:.0f} s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pile_contact_time.png"), dpi=140); plt.close(fig)


# ---------- 図 3：f_wall と φ_wall ----------
def contact_phi():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    main = [n for n in cases if not n.startswith("CHK")]
    for nm in sorted(main):
        a = cases[nm]["s"]["args"]; m = cases[nm]["m"]
        p = a["phi0"]
        col = COL.get(p, "0.4")
        ls = LS.get(float(a["k"]), "-")
        lw = 1.4 if nm.startswith("D_d20_h1") and nm.count("_") == 4 else 0.7
        lab = nm if lw > 1 else None
        axes[0].plot(m["phi_wall"], m["f_wall05"], color=col, ls=ls, lw=lw, label=lab)
        axes[1].plot(m["phi_wall"], m["f_wall09"], color=col, ls=ls, lw=lw, label=lab)
        axes[2].plot(m["phi_pile"], m["f_wall05"], color=col, ls=ls, lw=lw, label=lab)
    axes[0].set_xlabel("phi_wall (OVD fraction within height d of the wall)"); axes[0].set_ylabel("f_wall (c >= 0.5)")
    axes[1].set_xlabel("phi_wall"); axes[1].set_ylabel("f_wall (c >= 0.9)")
    axes[2].set_xlabel("phi_pile (whole pile; height = 2 x mean height of OVD)"); axes[2].set_ylabel("f_wall (c >= 0.5)")
    for ax in axes:
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="upper left")
    axes[0].set_title("thick: DisCoVisc d0.2 h1 (color phi0, style k); thin: all other cases", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pile_contact_phi.png"), dpi=140); plt.close(fig)


sections(); contact_time(); contact_phi()

# ---------- 表 ----------
L = ["# 緩い山の OVD と前嚢の接触（pile_cell.py、2026-11-29）", "",
     "f05・f09：底のすぐ上の背景格子 1 行で OVD 分率が 0.5・0.9 以上の幅の割合。φ_wall：高さ d までの OVD 分率。"
     "φ_pile：山全体の充填率（山の高さ＝OVD の平均の高さの 2 倍）。t* = t·Δρ g k h0 / η0。"
     "「—」は計算の終わり（t*_end）までに届かなかったもの。", "",
     "## 1. 接触に届く無次元時間", "",
     "| ケース | OVD | d | h0 | φ0 | k | 格子 | t*(f05≥0.5) | t*(f05≥0.9) | t*(f09≥0.5) | t*(f09≥0.9) | φ_wall・φ_pile（f05 = 0.9 のとき） | 終わりの t* | 終わりの f05 / f09 / φ_wall / φ_pile |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(table, key=lambda r: r["case"]):
    if r["case"].startswith("CHK"):
        continue
    L.append(f"| {r['case']} | {r['ovd']} | {r['d_mm']} | {r['h0_mm']} | {r['phi0']} | {r['k']:g} | d/{r['hfrac']:g} | "
             f"{fmt(r['tstar_f05_5'])} | {fmt(r['tstar_f05_9'])} | {fmt(r['tstar_f09_5'])} | {fmt(r['tstar_f09_9'])} | "
             f"{fmt(r['phiwall_at_f05_9'])}・{fmt(r['phipile_at_f05_9'])} | {fmt(r['tstar_end'])} | "
             f"{r['f_wall05_end']:.2f} / {r['f_wall09_end']:.2f} / {r['phi_wall_end']:.2f} / {r['phi_pile_end']:.2f} |")
L += ["", "## 2. ヒトの条件での実時間（ディスコビスコ、自重 k = 1、Δρ 40 kg/m³、η0 282.6 Pa·s）", "",
      "| ケース | h0 (mm) | T0 = η0/(Δρ g h0) | f05 ≥ 0.5 | f05 ≥ 0.9 | f09 ≥ 0.5 | f09 ≥ 0.9 |", "|---|---|---|---|---|---|---|"]


def tm(r, key):
    x = r[key]
    if x is None:
        return "—（計算の終わり t* {}＝{:.2g} 時間までに届かず）".format(fmt(r["tstar_end"], 2), r["tstar_end"] * r["T0_s"] / 3600)
    sec = x * r["T0_s"]
    return f"{sec / 60:.0f} 分" if sec >= 120 else f"{sec:.2g} 秒"


for nm in ("D_d20_h1_p56_k1", "D_d20_h1_p71_k1", "D_d20_h1_p785_k1", "D_d20_h2_p56_k1", "D_d20_h2_p71_k1",
           "D_d30_h1_p71_k1", "D_d30_h2_p71_k1"):
    if nm in T:
        r = T[nm]
        L.append(f"| {nm} | {r['h0_mm']} | {r['T0_s']:.0f} s | {tm(r, 'tstar_f05_5')} | {tm(r, 'tstar_f05_9')} | "
                 f"{tm(r, 'tstar_f09_5')} | {tm(r, 'tstar_f09_9')} |")
L += ["", "締め付け（k 倍の体積力）の場合。山の骨格にかかる応力 σ = Δρ g k h0（h0 1 mm で k 100 が 39 Pa、k 1000 が 392 Pa）。", "",
      "| ケース | σ (Pa) | T0 | f05 ≥ 0.5 | f05 ≥ 0.9 |", "|---|---|---|---|---|"]
for nm in ("D_d20_h1_p56_k100", "D_d20_h1_p71_k100", "D_d20_h1_p785_k100",
           "D_d20_h1_p56_k1000", "D_d20_h1_p71_k1000", "D_d20_h1_p785_k1000"):
    if nm in T:
        r = T[nm]
        sig = r["k"] * 9.81 * 40 * r["h0_mm"] * 1e-3
        L.append(f"| {nm} | {sig:.0f} | {r['T0_s']:.3g} s | {tm(r, 'tstar_f05_5')} | {tm(r, 'tstar_f05_9')} |")
L += ["", "## 3. 締め付け（k）で t* が重なるか", "",
      "| φ0 | t*(f05≥0.5)：k 1 / 100 / 1000 | t*(f05≥0.9)：k 1 / 100 / 1000 | t*(f09≥0.5)：k 1 / 100 / 1000 |", "|---|---|---|---|"]
for p in ("56", "71", "785"):
    cs_ = [f"D_d20_h1_p{p}_k{k}" for k in (1, 100, 1000)]
    L.append(f"| 0.{p} | " + " | ".join(" / ".join(fmt(g(n, key)) for n in cs_)
                                        for key in ("tstar_f05_5", "tstar_f05_9", "tstar_f09_5")) + " |")
L += ["", "## 4. 検算", "",
      "| ケース | 内容 | 値 |", "|---|---|---|"]
if "CHK_k0" in T:
    L.append(f"| CHK_k0 | 重力 0 で 3 歩：マーカーの最大移動 | {T['CHK_k0']['max_disp_mm']:.3g} mm |")
for nm in ("CHK_single_W6", "CHK_single_W12", "CHK_single_W6_newton"):
    if nm in T:
        r = T[nm]
        L.append(f"| {nm} | 単独の円柱（d 0.2）：頂の初めの沈む速さ / (Δρ g d²/η0)、t*(f05≥0.5)、t*(f05≥0.9)（t* = t Δρ g d/η0） | "
                 f"{fmt(r['u_top0_over_scale'])}、{fmt(r['tstar_f05_5'])}、{fmt(r['tstar_f05_9'])} |")
L += ["", "## 5. 体積とマーカーの偏り", "",
      "| ケース | 体積の誤差の最大 | overpack（初め → 最大 → 終わり、OVD の体積に対する割合） | 歩数 | 計算時間 |", "|---|---|---|---|---|"]
for r in sorted(table, key=lambda r: r["case"]):
    L.append(f"| {r['case']} | {r['vol_err_max']:.1e} | {r['overpack_0']:.3f} → {r['overpack_max']:.3f} → {r['overpack_end']:.3f} | "
             f"{r['steps']} | {r['elapsed_min']:.0f} 分 |")
open(os.path.join(OUT, "pile.md"), "w").write("\n".join(L) + "\n")
json.dump(dict(cases=table), open(os.path.join(OUT, "pile.json"), "w"), ensure_ascii=False, indent=1)
print("\n".join(L))
