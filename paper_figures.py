"""原著論文の図 1–3 を作る（figures/）。

数値は paper_numbers.compute()（既存の validate_lumped.py・lumped_model.py の関数）から取る。
作図のための計算はここではしない。

実行（リポジトリ直下で）:
    $env:PYTHONIOENCODING='utf-8'
    python paper_figures.py
出力：Fig1–Fig3 の .png（600 dpi）と .pdf（ベクター）
2026-11-29：旧 Fig. 2（過充填量と前房深度。6 条件の線が重なる図）を削除し、旧 Fig. 3 → Fig. 2、旧 Fig. 4 → Fig. 3 とした。
旧 Fig. 2 の内容は本文 Results の 1 文（paper_numbers の overfill_sweep）に残した。
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_numbers as pn  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG_DIR = os.path.join(HERE, "figures")
MM = 1 / 25.4
OI = dict(blue="#0072B2", vermillion="#D55E00", green="#009E73", orange="#E69F00",
          sky="#56B4E9", purple="#CC79A7", black="#000000")
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    "axes.spines.top": False, "axes.spines.right": False,
})


def panel_label(ax, s, x=-0.16, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=600)
    plt.close(fig)


# ---------------- Fig. 1：模式図 ----------------
def arc_pts(cx, cy, r, a0, a1, n=200):
    t = np.radians(np.linspace(a0, a1, n))
    return cx + r * np.cos(t), cy + r * np.sin(t)


def fig1():
    fig = plt.figure(figsize=(174 * MM, 66 * MM))
    # a：眼の断面（前方が上。仰臥位で術者から見た向き）
    ax = fig.add_axes([0.0, 0.0, 0.62, 0.97])
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-34, 28); ax.set_ylim(-13.0, 19.5)
    R = 12.0
    ccy, rc = 5.92, 8.38                                   # 角膜（端は強膜の 50°・130° の点）
    y_ir = 8.6                                              # 虹彩の面
    x_ir = math.sqrt(R ** 2 - y_ir ** 2)
    lc, la, lb = 6.4, 4.4, 2.7                              # 水晶体：中心の y、横の半径、縦の半径
    th = math.degrees(math.asin((y_ir - lc) / lb))          # 水晶体前面が虹彩の面と交わる角度
    x_pu = la * math.cos(math.radians(th))                  # 瞳孔縁
    cx_, cy_ = arc_pts(0, ccy, rc, 23.0, 157.0)             # 右 → 左
    lx, ly = arc_pts(0, 0, 1, 180 - th, th)                 # 水晶体前面（左 → 右）
    lx, ly = la * lx, lc + lb * ly
    # 前房
    ax.fill(np.concatenate([cx_, [-x_ir, -x_pu], lx, [x_pu, x_ir]]),
            np.concatenate([cy_, [y_ir, y_ir], ly, [y_ir, y_ir]]), color=OI["orange"], alpha=0.25, lw=0)
    # 後方区画（虹彩の面より後ろ＋水晶体の前面まで）
    a0 = math.degrees(math.asin(y_ir / R))
    px, py = arc_pts(0, 0, R, a0, -180 - a0, 300)
    ax.fill(np.concatenate([px, [-x_ir, -x_pu], lx, [x_pu, x_ir]]),
            np.concatenate([py, [y_ir, y_ir], ly, [y_ir, y_ir]]), color=OI["sky"], alpha=0.18, lw=0)
    sx, sy = arc_pts(0, 0, R, 130, 410)
    ax.plot(sx, sy, color="k", lw=1.6)
    ax.plot(cx_, cy_, color=OI["blue"], lw=1.6)
    # 実線＝過充填前、破線＝過充填後（隔膜が後方へ移る。移動量は誇張）
    ax.plot([-x_ir, -x_pu], [y_ir, y_ir], color="k", lw=2.2, solid_capstyle="butt")
    ax.plot([x_pu, x_ir], [y_ir, y_ir], color="k", lw=2.2, solid_capstyle="butt")
    ax.add_patch(patches.Ellipse((0, lc), 2 * la, 2 * lb, fill=False, ec="k", lw=1.2))
    dz = 1.3
    ax.add_patch(patches.Arc((0, lc - dz), 2 * la, 2 * lb, theta1=th, theta2=180 - th, ec=OI["vermillion"], lw=1.2, ls="--"))
    xr2 = math.sqrt(R ** 2 - (y_ir - dz) ** 2)
    for s_ in [-1, 1]:
        ax.plot([s_ * (xr2 - 0.2), s_ * x_pu], [y_ir - dz] * 2, color=OI["vermillion"], lw=1.2, ls="--")
    ax.annotate("", xy=(0, lc + lb - dz), xytext=(0, lc + lb),
                arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
    # カニューレ
    ax.plot([16.0, 6.0], [15.2, 10.6], color="k", lw=2.0, solid_capstyle="round")
    ax.annotate("", xy=(4.0, 9.9), xytext=(6.0, 10.6),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0, mutation_scale=7))
    kw = dict(fontsize=8, va="center")
    lk = dict(arrowstyle="-", lw=0.5, color="k", shrinkA=1, shrinkB=1)
    L = -33.5
    ax.annotate("Cornea: share $\\varphi$\nof ocular compliance", xy=(-4.19, 13.18), xytext=(L, 15.2), arrowprops=lk, **kw)
    ax.annotate("Anterior chamber, $P_\\mathrm{a}$\nOVD (fill fraction $f$)\n+ aqueous (1 − $f$)",
                xy=(-3.5, 10.4), xytext=(L, 9.0), arrowprops=lk, **kw)
    ax.annotate("Lens–iris diaphragm\n$x = C_\\mathrm{d}\\,(P_\\mathrm{p} - P_\\mathrm{a})$", xy=(-6.2, y_ir),
                xytext=(L, 2.6), arrowprops=lk, **kw)
    ax.annotate("Posterior compartment\n(lens + vitreous), $P_\\mathrm{p}$", xy=(-4.0, -3.5), xytext=(L, -4.0), arrowprops=lk, **kw)
    ax.annotate("Sclera: share 1 − $\\varphi$", xy=(-9.19, -7.71), xytext=(L, -10.2), arrowprops=lk, **kw)
    ax.annotate("Overfill volume $W$", xy=(16.0, 15.2), xytext=(13.2, 16.9), arrowprops=lk, **kw)
    ax.annotate("Backward shift of\nthe anterior capsule\n(change in ACD)", xy=(0.3, lc + lb - dz / 2),
                xytext=(13.2, 5.0), arrowprops=lk, **kw)
    ax.add_line(Line2D([13.2, 15.4], [-8.6, -8.6], color="k", lw=1.2))
    ax.text(15.9, -8.6, "Before overfill", **kw)
    ax.add_line(Line2D([13.2, 15.4], [-11.0, -11.0], color=OI["vermillion"], lw=1.2, ls="--"))
    ax.text(15.9, -11.0, "After overfill", **kw)
    ax.text(-34, 19.5, "a", fontsize=10, fontweight="bold", va="top")

    # b：集中定数モデル（2 区画）
    bx = fig.add_axes([0.63, 0.0, 0.37, 0.97])
    bx.set_aspect("equal"); bx.axis("off")
    bx.set_xlim(-1.2, 15.6); bx.set_ylim(-3.6, 9.0)
    y0, y1 = 0.0, 4.4
    xa0, xd, xp1 = 1.0, 5.6, 13.6
    bx.add_patch(patches.Rectangle((xa0, y0), xd - xa0, y1 - y0, fc=OI["orange"], alpha=0.25, lw=0))
    bx.add_patch(patches.Rectangle((xd, y0), xp1 - xd, y1 - y0, fc=OI["sky"], alpha=0.18, lw=0))
    for yy in [y0, y1]:
        bx.plot([xa0, xp1], [yy, yy], color="k", lw=1.2)
    zz = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]) * 0.4
    zy = np.linspace(y0, y1, len(zz))
    bx.plot(xa0 - zz, zy, color=OI["blue"], lw=1.4)          # 角膜のコンプライアンス
    bx.plot(xp1 + zz, zy, color="k", lw=1.4)                 # 強膜のコンプライアンス
    bx.add_patch(patches.Rectangle((xd - 0.18, y0 + 0.05), 0.36, y1 - y0 - 0.1, fc="k", ec="k"))
    bx.annotate("", xy=(xd + 1.3, y1 + 0.8), xytext=(xd - 1.3, y1 + 0.8),
                arrowprops=dict(arrowstyle="<|-|>", lw=0.9, color=OI["vermillion"], mutation_scale=7))
    bx.text(xd, y1 + 1.15, "$x$", ha="center", va="bottom", color=OI["vermillion"])
    bx.text((xa0 + xd) / 2, 2.2, "Anterior\nchamber\n$P_\\mathrm{a}$", ha="center", va="center")
    bx.text((xd + xp1) / 2, 2.2, "Posterior\ncompartment\n$P_\\mathrm{p}$ (incompressible\ncontent)", ha="center", va="center")
    bx.annotate("", xy=(2.0, y1 - 0.1), xytext=(2.0, y1 + 2.6),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="k", mutation_scale=7))
    bx.text(2.0, y1 + 2.8, "$W$", ha="center", va="bottom")
    bx.text(xa0 - 0.2, -0.6, "Cornea\n$\\varphi/K$", ha="center", va="top", color=OI["blue"])
    bx.text(xd, -0.6, "Diaphragm\n$C_\\mathrm{d}$", ha="center", va="top")
    bx.text(xp1 + 0.2, -0.6, "Sclera\n$(1-\\varphi)/K$", ha="center", va="top")
    bx.text(-1.2, 9.0, "b", fontsize=10, fontweight="bold", va="top")
    save(fig, "Fig1")


# ---------------- Fig. 2：照合 ----------------
def fig2(res):
    fig, axs = plt.subplots(1, 2, figsize=(174 * MM, 72 * MM))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.93, wspace=0.30)
    # a：Holmén 2001
    a = axs[0]
    h = res["holmen2001"]
    pts = h["S1"]["points"]
    pis = np.array([p["p_i"] for p in pts])
    a.axhline(0, color="0.6", lw=0.5, zorder=0)
    a.errorbar(pis, [p["obs"] for p in pts], yerr=[2 * p["se"] for p in pts], fmt="s", color="k", ms=4.5,
               capsize=2.5, lw=0.8, zorder=4)
    for sid, col, mkr, dx in [("S1", OI["blue"], "o", -1.2), ("S4", OI["vermillion"], "^", 1.2)]:
        pp = h[sid]["points"]
        a.plot(pis + dx, [p["pred"] for p in pp], "-", color=col, lw=0.8, zorder=2)
        for x, p in zip(pis + dx, pp):
            a.plot(x, p["pred"], marker=mkr, ms=5, mew=1.0, mec=col, mfc=col if p["role"] == "calibration" else "white", zorder=3)
    a.set_xticks([0, 10, 20, 30, 40])
    a.set_xlabel("Initial IOP before overfill (mmHg)")
    a.set_ylabel("Change in ACD after overfill (mm)")
    hd = [Line2D([], [], marker="s", color="k", ls="none", ms=4.5, label="Observed, mean ± 2 SE"),
          Line2D([], [], marker="o", color=OI["blue"], mfc="white", lw=0.8, label="Model calibrated at 0 and 40 mmHg"),
          Line2D([], [], marker="^", color=OI["vermillion"], mfc="white", lw=0.8, label="Model calibrated at 10 and 30 mmHg"),
          Line2D([], [], marker="o", color="0.3", ls="none", ms=5, label="Filled: calibration point"),
          Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", ms=5, label="Open: prediction")]
    a.legend(handles=hd, loc="upper right", frameon=False, handletextpad=0.4, borderaxespad=0.1)
    a.set_ylim(-0.6, 1.6)
    panel_label(a, "a", x=-0.17)
    # b：Mansoor 2020
    b = axs[1]
    m = res["mansoor"]
    bxs = 10 ** np.array(m["band_x"])
    fit = np.array(m["band_fit"]); half = np.array(m["band_half"])
    b.fill_between(bxs, fit - half, fit + half, color=OI["sky"], alpha=0.35, lw=0, zorder=1)
    b.plot(bxs, fit, color=OI["blue"], lw=1.2, zorder=2)
    lev = m["model_level_300uL_retained"][10.0]
    b.axhline(lev, color=OI["vermillion"], ls="--", lw=1.0, zorder=2)
    above = {"HPMC", "Healon GV"}   # 名前は誤差の棒の端の外に置く（線と重ねない）
    for o, x in zip(m["ovds"], m["log10_eta"]):
        q = m["pooled"][o]
        b.errorbar(10 ** x, q["mean"], yerr=q["ci95_half"], fmt="s", color="k", ms=4.5, capsize=2.5, lw=0.8, zorder=4)
        up = o in above
        left = o == "Viscoat"   # Viscoat（60 Pa·s）は Provisc（100 Pa·s）に近いので、名前を誤差の棒の左下に置く
        b.annotate(o, (10 ** x, q["mean"] + (1 if up else -1) * q["ci95_half"]), textcoords="offset points",
                   xytext=(-2 if left else 0, 3 if up else -3), ha="right" if left else "center",
                   va="bottom" if up else "top", fontsize=8)
    b.set_xscale("log")
    b.set_xlim(2, 6000); b.set_ylim(0.4, 1.62)
    b.set_xlabel("Viscosity of OVD (Pa·s)")   # 測定条件の記載がない値なので「零ずり粘度」と書かない（source_check2 1.2 節）
    b.set_ylabel("Increase in ACD after 0.30 mL OVD (mm)")
    hd = [Line2D([], [], marker="s", color="k", ls="none", ms=4.5, label="Observed, mean ± 95% CI"),
          Line2D([], [], color=OI["blue"], lw=1.2, label="Weighted regression"),
          patches.Patch(color=OI["sky"], alpha=0.35, label="95% confidence band"),
          Line2D([], [], color=OI["vermillion"], ls="--", lw=1.0, label="Model, all 0.30 mL retained")]
    b.legend(handles=hd, loc="upper right", frameon=False, handletextpad=0.4, borderaxespad=0.1)
    panel_label(b, "b", x=-0.17)
    save(fig, "Fig2")


# ---------------- Fig. 3：ヒトの過充填量と眼圧 ----------------
def fig3(res):
    hu = res["human"]
    fig, ax = plt.subplots(figsize=(84 * MM, 72 * MM))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.15, top=0.97)
    style = {"Friedenwald 1937 (Schiotz)": (OI["blue"], "-", "Schiøtz tonometry (Friedenwald)"),
             "Dastiridou 2013 (manometry)": (OI["green"], "--", "Direct manometry (Dastiridou)"),
             "Pallikaris 2005 (manometry)": (OI["vermillion"], (0, (1, 1.3)), "Direct manometry (Pallikaris,\nread as log$_{10}$ coefficient)")}
    for pt, ls in [(77.6, (0, (4, 2))), (50.0, (0, (1, 1.5)))]:
        ax.axhline(pt, color="0.45", lw=0.7, ls=ls, zorder=0)
    ax.text(1.0, 77.6 - 1.2, "77.6 mmHg", va="top", fontsize=8)
    ax.text(1.0, 50.0 - 1.2, "50 mmHg", va="top", fontsize=8)
    for name in ["Friedenwald 1937 (Schiotz)", "Dastiridou 2013 (manometry)", "Pallikaris 2005 (manometry)"]:
        c, ls, lab = style[name]
        cv = hu["curves"][name]
        ax.plot(cv["W"], cv["P"], color=c, ls=ls, lw=1.3, label=lab)
        # 数字の位置：77.6 mmHg は点の右下、50 mmHg は点の左上（右下だと Pallikaris の「25」が Dastiridou の破線に重なる）
        for pt, mfc, xy, ha, va in [("77.6", c, (4, -9), "left", "baseline"), ("50", "white", (-4, 3), "right", "bottom")]:
            w = hu["targets"][name][pt]
            ax.plot(w, float(pt), "o", ms=4.5, mec=c, mfc=mfc, mew=1.0, zorder=4)
            ax.annotate(f"{w:.0f}", (w, float(pt)), textcoords="offset points", xytext=xy, ha=ha, va=va, fontsize=8, color=c)
    ax.set_xlim(0, 62); ax.set_ylim(0, 92)
    ax.set_xlabel("Overfill volume (µL)")
    ax.set_ylabel("IOP (mmHg)")
    ax.legend(loc="lower right", frameon=False, handlelength=2.6, borderaxespad=0.2)
    save(fig, "Fig3")


def main():
    res, _, _ = pn.compute()
    fig1()
    fig2(res)
    fig3(res)
    print("出力:", FIG_DIR)


if __name__ == "__main__":
    main()
