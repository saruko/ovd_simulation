#!/usr/bin/env python3
"""2 次元断面の計算結果を読む：体積の収支、前房圧、創口の OVD 分率、OVD の分布の図。

    python3 analyze2d.py <ケース> [--times 1 3 5 9]
出力はケースの analysis/（summary.json、volume_balance.png、alpha_*.png）。
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

MM = 1e3


def read_dat(case, func):
    """postProcessing/<func>/<開始時刻>/*.dat を読み、[時刻, 値...] を返す（再開で複数あれば連結）"""
    rows = []
    for f in sorted(glob.glob(os.path.join(case, "postProcessing", func, "*", "*.dat")),
                    key=lambda p: float(os.path.basename(os.path.dirname(p)))):
        for line in open(f):
            if line.startswith("#") or not line.strip():
                continue
            vals = re.split(r"\s+", line.strip().replace("(", "").replace(")", ""))
            rows.append([float(v) for v in vals])
    a = np.array(rows)
    if len(a):
        _, idx = np.unique(a[:, 0], return_index=True)
        a = a[idx]
    return a


def read_internal(path, vector=False):
    txt = open(path).read()
    m = re.search(r"internalField\s+nonuniform\s+List<(\w+)>\s*\n?(\d+)\s*\n?\(", txt)
    if not m:
        m2 = re.search(r"internalField\s+uniform\s+([^;]+);", txt)
        return None if not m2 else m2.group(1)
    n = int(m.group(2))
    body = txt[m.end():]
    if vector:
        nums = re.findall(r"\(([^()]+)\)", body[: body.find("\n)\n") + 1])[:n]
        return np.array([[float(x) for x in s.split()] for s in nums])
    vals = body[: body.find(")")].split()
    return np.array([float(v) for v in vals[:n]])


def times(case):
    out = []
    for d in os.listdir(case):
        try:
            t = float(d)
        except ValueError:
            continue
        if t > 0 and os.path.exists(os.path.join(case, d, "alpha.ovd")):
            out.append((t, d))
    return sorted(out)


def geometry_lines(case):
    pts = {}
    for line in open(os.path.join(case, "geom.geo")):
        m = re.match(r"Point\((\d+)\) = \{([-\d.]+), ([-\d.]+)", line)
        if m:
            pts[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--times", type=float, nargs="*", default=None)
    args = ap.parse_args()
    case = os.path.abspath(os.path.expanduser(args.case))
    out = os.path.join(case, "analysis")
    os.makedirs(out, exist_ok=True)
    params = open(os.path.join(case, "params.txt")).read()
    dz = float(re.search(r"dz_mm=([\d.]+)", params).group(1))
    summ = {"params": params.strip()}

    # --- 体積の収支（奥行き dz で割って 2 次元の面積 mm² にする） ---
    vin = read_dat(case, "inletFlux")       # phi の和（流入は負）
    vout = read_dat(case, "outletFlux")
    vovd_out = read_dat(case, "outletOvdFlux")
    vol = read_dat(case, "ovdVolume")
    pmean = read_dat(case, "meanPressure")
    frac = read_dat(case, "outletOvdFraction")
    to_area = 1e9 / dz  # m³ → mm²（奥行きで割る）

    def cum(a):
        t, q = a[:, 0], a[:, 1]
        c = np.concatenate([[0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(t))])
        return t, c

    t_in, c_in = cum(vin)
    t_o, c_o = cum(vovd_out)
    t_w, c_w = cum(vout)
    injected = -np.interp(vol[:, 0], t_in, c_in) * to_area
    ovd_out = np.interp(vol[:, 0], t_o, c_o) * to_area
    in_domain = vol[:, 1] * to_area
    err = in_domain - (injected - ovd_out)
    rel = np.abs(err[-1]) / max(injected[-1], 1e-12)
    total_out = np.interp(vol[:, 0], t_w, c_w) * to_area
    summ.update(dict(t_end=float(vol[-1, 0]), injected_mm2=float(injected[-1]), ovd_in_domain_mm2=float(in_domain[-1]),
                     ovd_out_mm2=float(ovd_out[-1]), total_out_mm2=float(total_out[-1]),
                     balance_error_mm2=float(err[-1]), balance_rel_error=float(rel),
                     mean_p_Pa_max=float(pmean[:, 1].max()) if len(pmean) else None,
                     outlet_ovd_fraction_end=float(frac[-1, 1]) if len(frac) else None))
    if len(frac):
        hit = frac[frac[:, 1] > 0.5]
        summ["t_ovd_reaches_outlet"] = float(hit[0, 0]) if len(hit) else None

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(vol[:, 0], injected, label="注入した OVD")
    ax[0].plot(vol[:, 0], in_domain, label="前房内の OVD")
    ax[0].plot(vol[:, 0], ovd_out, label="創口から出た OVD")
    ax[0].plot(vol[:, 0], total_out, "--", label="創口から出た全体（房水＋OVD）")
    ax[0].set(xlabel="時間 (s)", ylabel="面積 (mm²、2 次元)", title=f"体積の収支（誤差 {rel * 100:.2f}%）")
    ax[0].legend(fontsize=7)
    if len(pmean):
        ax[1].plot(pmean[:, 0], pmean[:, 1] / 133.322)
    ax[1].set(xlabel="時間 (s)", ylabel="平均前房圧 (mmHg)", title="前房の平均圧（ゲージ）")
    if len(frac):
        ax[2].plot(frac[:, 0], frac[:, 1])
    ax[2].set(xlabel="時間 (s)", ylabel="創口出口の OVD 分率", title="OVD が創口に達したか", ylim=(-0.02, 1.02))
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "volume_balance.png"), dpi=130); plt.close(fig)

    # --- OVD の分布 ---
    tl = times(case)
    cpath = None
    for t, d in reversed(tl):
        if os.path.exists(os.path.join(case, d, "C")):
            cpath = os.path.join(case, d, "C"); break
    if cpath is None:
        for t, d in tl:
            pass
    C = read_internal(cpath, vector=True) * MM if cpath else None
    sel = tl if args.times is None else [x for x in tl if any(abs(x[0] - s) < 1e-6 for s in args.times)]
    if C is not None and sel:
        front = C[:, 2] < C[:, 2].mean() + 1e-9  # 1 層なので全セル
        tri = mtri.Triangulation(C[:, 0], C[:, 1])
        # 境界の外にできる三角形を落とす（辺が長いもの）
        p = C[tri.triangles][:, :, :2]
        edge = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2), axis=1)
        tri.set_mask(edge > 0.25)
        cover = {}
        n = len(sel)
        fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 3.0), squeeze=False)
        for k, (t, d) in enumerate(sel):
            a = read_internal(os.path.join(case, d, "alpha.ovd"))
            if a is None or isinstance(a, str):
                continue
            ax_ = axs[0, k]
            cs = ax_.tricontourf(tri, a, levels=np.linspace(0, 1, 11), cmap="viridis")
            ax_.set_aspect("equal"); ax_.set_title(f"t = {t:g} s"); ax_.set_xlim(-7.5, 6); ax_.set_ylim(-0.2, 3.3)
            # 前嚢（|x| ≤ 3.5、y < 0.1 mm）の上のセルの OVD 分率
            m = (np.abs(C[:, 0]) <= 3.5) & (C[:, 1] < 0.1)
            cover[d] = float(np.mean(a[m] > 0.5)) if m.any() else None
        fig.colorbar(cs, ax=axs[0, :].tolist(), shrink=0.8, label="OVD の体積分率")
        fig.savefig(os.path.join(out, "alpha_snapshots.png"), dpi=130); plt.close(fig)
        summ["capsule_cover_fraction_by_time"] = cover
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "params"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
