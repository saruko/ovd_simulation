"""Watanabe 2019（Chem Pharm Bull 67:277）の Fig. 2 を数値化し、Cross モデルを当てはめる。

ディスコビスコは構成式の係数が公表されていないため、同じ論文・同じ測定のシェルガンで
手順を検証してから（Watanabe 2025 の公表係数を再現できるか）、ディスコビスコに当てはめる。

実行（cat\\tools\\ovd_simulation で）:
    python fit_rheology.py
出力：output\\rheology_digitized.csv、output\\rheology_fit.json、output\\fig4_rheology.png
"""
import csv
import json
import math
import os

import cv2
import numpy as np
import pypdfium2 as pdfium
from scipy.optimize import least_squares
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Meiryo"

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
PDF = os.path.join(HERE, "..", "..", "docs", "ovd_simulation", "先行研究", "Watanabe_Rheological and Adhesive Properties to Identify Cohesive and Dispersive Ophthalmic Viscosurgical Devices.pdf")
SCALE = 6  # 描画倍率（432 dpi）

# パネルの切り出し（ページに対する割合）と軸の範囲
PANELS = {
    "a": dict(box=(0.0, 0.07, 0.5, 0.30), ylog=True, ylim=(0.01, 1000)),
    "b": dict(box=(0.0, 0.30, 0.5, 0.53), ylog=True, ylim=(0.01, 1000)),
    "c": dict(box=(0.0, 0.53, 0.5, 0.78), ylog=False, ylim=(0.0, 100.0)),
}
# 印の色（RGB）。凡例と照合済み
SERIES = [
    ("b", "ディスコビスコ", (100, 75, 150)),
    ("b", "ビスコート", (125, 150, 200)),
    ("c", "シェルガン", (245, 125, 50)),
    ("c", "ビスコート(c)", (125, 150, 200)),
    ("a", "オペガンハイ", (100, 35, 150)),
]
PUBLISHED = {"シェルガン": (83.5, 0.14, 0.875)}  # Watanabe 2025 の Cross 係数
FIT_RANGE = (0.03, 100.0)  # 0.01–0.03 /s は測定の立ち上がりで下がる製品があるので除く
FIT_MIN = {"ディスコビスコ": 0.01}  # ディスコビスコは低ずり側で下がらず上がり続けるので全点を使う
# Watanabe 2021 Chem Pharm Bull 69:595 Table 1 の見かけ粘度（Pa·s、ずり速度 0.1・1・10・100 /s）。
# 同じ研究室の測定とみられ、独立した追試ではない。数値化と当てはめの検算に使う
TABLE_2021 = {
    "ディスコビスコ": (223.0, 117.0, 21.5, 2.7),
    "ビスコート": (67.9, 61.7, 31.9, 7.4),
    "シェルガン": (80.7, 73.0, 36.7, 7.9),
    "オペガンハイ": (131.0, 62.7, 9.9, 1.4),
}
COHESIVE_2025 = (200.0, 3.0, 0.883)  # Watanabe 2025 の凝集型（1% HA SEIKAGAKU）


def render():
    page = pdfium.PdfDocument(PDF)[2]
    img = np.asarray(page.render(scale=SCALE).to_pil().convert("RGB"))
    return img


def find_axes(rgb):
    """左の縦軸と下の横軸（濃い灰色の長い線）を探し、その端を軸の範囲とする"""
    sat = rgb.max(2).astype(int) - rgb.min(2).astype(int)
    gray = (sat < 15) & (rgb.mean(2) < 200)
    h, w = gray.shape

    def longest_run(v):
        best, cur, end = 0, 0, 0
        for i, b in enumerate(v):
            cur = cur + 1 if b else 0
            if cur > best:
                best, end = cur, i
        return best, end - best + 1, end

    # 軸は文字と違って「途切れない長い線」なので、最長の連続区間で選ぶ
    cols = [longest_run(gray[:, c]) for c in range(w // 2)]
    col = int(np.argmax([c[0] for c in cols]))
    rows = [longest_run(gray[r, :]) for r in range(h // 2, h)]
    ri = int(np.argmax([r[0] for r in rows]))
    row = ri + h // 2
    return col, rows[ri][2], row, cols[col][1]  # x0, x1, y0(下), y1(上)


def to_data(px, py, ax, ylog, ylim):
    x0, x1, y0, y1 = ax
    gx = 10 ** (math.log10(0.01) + (px - x0) / (x1 - x0) * (math.log10(100) - math.log10(0.01)))
    f = (y0 - py) / (y0 - y1)
    if ylog:
        gy = 10 ** (math.log10(ylim[0]) + f * (math.log10(ylim[1]) - math.log10(ylim[0])))
    else:
        gy = ylim[0] + f * (ylim[1] - ylim[0])
    return gx, gy


def extract(rgb, color, ax, ylog, ylim, tol=45):
    d = np.sqrt(((rgb.astype(int) - np.array(color)) ** 2).sum(2))
    mask = (d < tol).astype(np.uint8)
    x0, x1, y0, y1 = ax
    mask[:, : x0 + 3] = 0
    mask[y0 - 2 :, :] = 0
    mask[:, x1 + 15 :] = 0  # 右の凡例の文字を除く
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return []
    typ = np.median(areas[areas > 30])
    pts = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 0.3 * typ:
            continue
        pts.append(to_data(cent[i][0], cent[i][1], ax, ylog, ylim))
    return sorted(pts)


def cross(g, eta0, lam, n):
    return eta0 / (1.0 + (lam * g) ** n)


def fit_cross(pts, gmin=FIT_RANGE[0]):
    g = np.array([p[0] for p in pts]); eta = np.array([p[1] for p in pts])
    m = (g >= gmin) & (g <= FIT_RANGE[1])
    g, eta = g[m], eta[m]
    res = least_squares(lambda p: np.log(cross(g, *np.exp(p[:2]), p[2])) - np.log(eta),
                        x0=[math.log(eta.max()), 0.0, 0.8], bounds=([-5, -10, 0.2], [10, 10, 1.0]))
    eta0, lam, n = float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.x[2])
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    return eta0, lam, n, rms


def main():
    os.makedirs(OUT, exist_ok=True)
    page = render()
    H, W = page.shape[:2]
    panels = {}
    for k, p in PANELS.items():
        bx = p["box"]
        rgb = page[int(H * bx[1]) : int(H * bx[3]), int(W * bx[0]) : int(W * bx[2])]
        panels[k] = (rgb, find_axes(rgb))
        print(f"panel {k}: 軸（x0, x1, y0, y1）= {panels[k][1]}")

    data, fits = {}, {}
    for k, name, color in SERIES:
        rgb, ax = panels[k]
        pts = extract(rgb, color, ax, PANELS[k]["ylog"], PANELS[k]["ylim"])
        data[name] = pts
        eta0, lam, n, rms = fit_cross(pts, FIT_MIN.get(name, FIT_RANGE[0]))
        lg = [math.log10(q[0]) for q in pts]
        # 数値化できた範囲の外は端の値で埋めず、NaN にする
        eta_at = {str(g): (float(np.interp(math.log10(g), lg, [q[1] for q in pts]))
                           if lg[0] - 0.05 <= math.log10(g) <= lg[-1] + 0.05 else float("nan"))
                  for g in [0.01, 0.1, 1, 10, 100]}
        fits[name] = dict(panel=k, n_points=len(pts), shear_range=[pts[0][0], pts[-1][0]],
                          eta0=eta0, lam=lam, n=n, rms_log=rms, eta_at=eta_at)
        print(f"{name}（Fig. 2{k}）: {len(pts)} 点（{pts[0][0]:.3g}–{pts[-1][0]:.3g} /s）→ Cross η0 = {eta0:.1f} Pa·s、λ = {lam:.3g} s、n = {n:.3f}"
              f"（対数残差 RMS {rms:.3f}）")
        if name in PUBLISHED:
            e0, l0, n0 = PUBLISHED[name]
            print(f"    公表値（Watanabe 2025）η0 {e0}、λ {l0}、n {n0}")
            gg = np.array([q[0] for q in pts]); ee = np.array([q[1] for q in pts])
            m = (gg >= FIT_RANGE[0]) & (gg <= FIT_RANGE[1])
            err = np.abs(cross(gg[m], e0, l0, n0) / ee[m] - 1)
            print(f"    公表係数と数値化した点のずれ：中央値 {np.median(err) * 100:.1f}%、最大 {err.max() * 100:.1f}%")
            fits[name]["published_median_err"] = float(np.median(err))
            fits[name]["published_max_err"] = float(err.max())

    # Watanabe 2021 Table 1 との照合（数値化した点・当てはめた式・公表係数）
    print("\n== Watanabe 2021 Table 1 との照合（値は Pa·s、括弧は表に対する差） ==")
    gs = (0.1, 1.0, 10.0, 100.0)
    check = {}
    for name, tab in TABLE_2021.items():
        f_ = fits[name]
        models = {"数値化": [f_["eta_at"][str(g if g < 1 else int(g))] for g in gs],
                  "当てはめ": [cross(g, f_["eta0"], f_["lam"], f_["n"]) for g in gs]}
        if name in PUBLISHED:
            models["公表係数"] = [cross(g, *PUBLISHED[name]) for g in gs]
        if name == "オペガンハイ":
            models["2025 凝集型"] = [cross(g, *COHESIVE_2025) for g in gs]
        check[name] = {k: [float(v) for v in vals] for k, vals in models.items()}
        check[name]["table"] = list(tab)
        for k, vals in models.items():
            cells = "、".join(f"{g:g}/s {v:.1f}（{(v / t - 1) * 100:+.0f}%）" if not math.isnan(v) else f"{g:g}/s —"
                             for g, v, t in zip(gs, vals, tab))
            print(f"{name} {k}: {cells}")
    fits["_table2021_check"] = check

    with open(os.path.join(OUT, "rheology_digitized.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["series", "shear_rate_1_s", "viscosity_Pa_s"])
        for name, pts in data.items():
            for g, e in pts:
                wr.writerow([name, f"{g:.5g}", f"{e:.5g}"])
    with open(os.path.join(OUT, "rheology_fit.json"), "w", encoding="utf-8") as f:
        json.dump(dict(source="Watanabe 2019 Chem Pharm Bull 67:277 Fig. 2（25℃、平行平板）",
                       model="eta = eta0 / (1 + (lam*gamma)^n)", fit_range=FIT_RANGE, fits=fits),
                  f, ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    gg = np.logspace(-3, 4, 300)
    cols = {"ディスコビスコ": "C4", "ビスコート": "C0", "シェルガン": "C1", "オペガンハイ": "C3"}
    for name, c in cols.items():
        pts = data[name]; f_ = fits[name]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o", ms=3.5, color=c, label=f"{name}（数値化）")
        ax.loglog(gg, cross(gg, f_["eta0"], f_["lam"], f_["n"]), "-", lw=1, color=c,
                  label=f"Cross η0={f_['eta0']:.0f}, λ={f_['lam']:.2g}, n={f_['n']:.2f}")
    e0, l0, n0 = PUBLISHED["シェルガン"]
    ax.loglog(gg, cross(gg, e0, l0, n0), "--", lw=1, color="k", label="シェルガン 公表係数（Watanabe 2025）")
    ax.set(xlabel="ずり速度 (1/s)", ylabel="見かけ粘度 (Pa·s)", ylim=(0.05, 1000),
           title="Watanabe 2019 Fig. 2 の数値化と Cross モデル（25℃）")
    ax.axvspan(1e2, 1e4, color="gray", alpha=0.12)
    ax.text(150, 400, "測定範囲の外\n（外挿）", fontsize=8)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_rheology.png"), dpi=150); plt.close(fig)
    print("出力:", OUT)


if __name__ == "__main__":
    main()
