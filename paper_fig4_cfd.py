"""原著論文の図 4（流体の計算：豚眼での照合とヒトの前嚢中央の被覆）を作る（2026-12-05）。

数値は既存の計算をそのまま使う（新しい計算はしない）：
  栓の曲線   … WSL の ~/ovd_cfd/bnd/p_H33（豚眼＋シェルガン）、h_D（ヒト＋ディスコビスク）の metrics.csv
  φ          … output\\cfd\\bounds.json（cfd\\bounds.py が Watanabe 2026 の 3 点から決めた φ_min と φ_LSQ）
  接触の見積もり … 段階 5（output\\cfd\\pile.md）の「接触率 0.9 には山の充填率 0.81–0.90」を前房容積に掛けた値

実行（リポジトリ直下で。paper_numbers の計算は走らない）:
    $env:PYTHONIOENCODING='utf-8'
    python paper_fig4_cfd.py
出力：figures/Fig4.png（600 dpi）と .pdf
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "cfd"))
import bounds as bd  # noqa: E402
from paper_figures import MM, OI, panel_label, save, plt  # noqa: E402
from matplotlib import patches  # noqa: E402

WSL_BND = os.environ.get("OVD_CFD_BND_DIR", os.path.join(HERE, "output", "cfd", "bnd"))
PILE_FILL = (0.81, 0.90)  # 段階 5：接触率 0.9 に届くときの山の充填率（pile.md の φ_pile）


def main():
    J = json.load(open(os.path.join(HERE, "output", "cfd", "bounds.json"), encoding="utf-8"))
    phis = J["human"]["phis"]
    pig = bd.Plug(bd.load(os.path.join(WSL_BND, "p_H33")), "centered")
    hum = bd.Plug(bd.load(os.path.join(WSL_BND, "h_D")), "centered")
    _, vg, lower, ups = bd.human(hum, phis)
    vac = J["human"]["Vac"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.86, wspace=0.30)
    styles = [("plug", "k", "-", 1.4, "Lower bound: dense plug"),
              ("phi_wls", OI["blue"], "-.", 1.2, f"Upper bound: loose mound, ψ = {phis['phi_wls']:.2f}"),
              ("phi_min", OI["vermillion"], "--", 1.2, f"Upper bound: loose mound, ψ = {phis['phi_min']:.2f}")]

    # a：豚眼＋シェルガン。正面から見た OVD の面積と Watanabe 2026
    vv = np.linspace(0, 200, 801)
    for key, c, ls, lw, lab in styles:
        y = pig.area(vv) if key == "plug" else pig.area(vv / phis[key])
        a.plot(vv, y, color=c, ls=ls, lw=lw, label=lab)
    for i, (v, (m, s)) in enumerate(bd.OBS.items()):
        a.errorbar(v, m, yerr=s, fmt="s", color="k", mfc="white", ms=4.5, capsize=2.5, lw=0.8, zorder=5,
                   label="Observed (Watanabe 2026), mean ± SD" if i == 0 else None)
    a.set_xlim(0, 200); a.set_ylim(0, 190)
    a.set_xlabel("Injected volume (µL)")
    a.set_ylabel("Frontal area of OVD (mm²)")
    a.legend(loc="upper left", frameon=False, handlelength=2.4, borderaxespad=0.1, fontsize=6.5)
    panel_label(a, "a", x=-0.17, y=1.04)

    # b：ヒト＋ディスコビスク。前嚢中央（半径 3.5 mm）の被覆率
    lo, hi = (vac * f for f in PILE_FILL)
    b.add_patch(patches.Rectangle((lo, 0), hi - lo, 1.05, facecolor="0.88", edgecolor="0.55", hatch="////", lw=0.0, zorder=0))
    b.text(0.5 * (lo + hi), 0.30, "Contact\n(loose mound,\nestimate)", ha="center", va="center", fontsize=7, color="0.25",
           bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for key, c, ls, lw, lab in styles:
        y = lower["cover"] if key == "plug" else ups[key]["cover"]
        b.plot(vg, y, color=c, ls=ls, lw=lw, label=lab)
    b.axvline(vac, color="0.45", ls=":", lw=0.8)
    b.text(vac + 1.5, 0.55, f"Chamber volume {vac:.0f} µL", rotation=90, ha="left", va="center", fontsize=7, color="0.3")
    b.set_xlim(0, 170); b.set_ylim(0, 1.05)
    b.set_xlabel("Injected volume (µL)")
    b.set_ylabel("Central capsule covered (fraction)")
    top = b.secondary_xaxis("top", functions=(lambda v: 100 * v / vac, lambda p: p * vac / 100))
    top.set_xlabel("Percentage of anterior chamber volume (%)")
    top.set_xticks([0, 20, 40, 60, 80, 100])
    b.spines["top"].set_visible(False)
    panel_label(b, "b", x=-0.17, y=1.04)
    save(fig, "Fig4")
    print("Fig4: contact band", round(lo, 1), "–", round(hi, 1), "µL; chamber", round(vac, 1), "µL")


if __name__ == "__main__":
    main()
