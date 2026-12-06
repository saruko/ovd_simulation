#!/usr/bin/env python3
"""run_axi.py の結果を Watanabe 2026（豚眼、シェルガン、正面から見た OVD の面積）と比べる。

    python3 compare_w26.py <出力フォルダ> <ケースのフォルダ...>
各ケースの metrics.csv から、注入量 50・100・150 µL のときの次の量を注入量で線形補間して並べる：
  proj_area_mm2（正面から見た面積：どこかの深さで分率 ≥ 0.5 の r の帯の面積の和）、
  capsule_cover（前嚢中央 r ≤ rcap の被覆率）、capsule_layer_mm、exited_uL、overpack_uL（注入量に対する割合も）。
実測 31.5 ± 5.8、74.7 ± 12.1、91.2 ± 8.8 mm²（n = 5）の平均 ± SD に入るかを within_sd に書く。
出力：w26_compare.png、w26_compare.csv、w26_compare.md、w26_compare.json

重力ありの計算（注入して止め、その後も追う）を注入終了からの時間で比べるときは
    python3 compare_w26.py time <出力フォルダ> <計算のフォルダ> <組...>   （main_time を参照。2026-11-28 追加）
"""
import csv
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OBS = {50: (31.5, 5.8), 100: (74.7, 12.1), 150: (91.2, 8.8)}


def load(case):
    rows = list(csv.DictReader(open(os.path.join(case, "metrics.csv"))))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def at(d, v, key):
    inj = d["injected_uL"]
    if inj.max() < v - 1.0:  # その量まで注入していない
        return float("nan")
    return float(np.interp(v, inj, d[key]))


def main():
    out = sys.argv[1]
    cases = sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    res = {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for c in cases:
        d = load(c)
        name = os.path.basename(c.rstrip("/"))
        args = json.load(open(os.path.join(c, "summary.json")))["args"]
        r = dict(args={k: args[k] for k in ("ovd", "A", "H", "zs", "rs", "Q", "lc", "lc_src", "hgrid", "advect")})
        for v in OBS:
            a_ = at(d, v, "proj_area_mm2")
            r[v] = dict(area_mm2=a_, diam_mm=2 * math.sqrt(a_ / math.pi) if a_ == a_ else float("nan"),
                        capsule_cover=at(d, v, "capsule_cover"), capsule_layer_mm=at(d, v, "capsule_layer_mm"),
                        exited_uL=at(d, v, "exited_uL"), overpack_uL=at(d, v, "overpack_uL"),
                        overpack_frac=at(d, v, "overpack_uL") / v,
                        within_sd=bool(abs(a_ - OBS[v][0]) <= OBS[v][1]) if a_ == a_ else None)
        big = d["injected_uL"] >= 10.0  # 注入の始めはマーカーが少なく、数の揺らぎで割合が大きく出るので除く
        r["overpack_frac_max"] = float(np.max(d["overpack_uL"][big] / d["injected_uL"][big]))
        r["mass_err_uL_max"] = float(np.max(np.abs(d["mass_err_uL"]))) if "mass_err_uL" in d else float("nan")
        r["p_source_max_mmHg"] = float(d["p_source_mmHg"].max())
        res[name] = r
        ax[0].plot(d["injected_uL"], d["proj_area_mm2"], label=name)
        ax[1].plot(d["injected_uL"], d["capsule_cover"], label=name)
    for v, (m_, s_) in OBS.items():
        ax[0].errorbar(v, m_, yerr=s_, fmt="ko", capsize=4, zorder=5)
    ax[0].set(xlabel="injected volume (uL)", ylabel="frontal projected area (mm2)",
              title="OVD spread vs Watanabe 2026 (porcine, Shellgan)\nblack = measured mean +/- SD (n = 5)")
    ax[1].set(xlabel="injected volume (uL)", ylabel="fraction of central capsule covered",
              title="Central anterior capsule (r <= rcap) covered by OVD")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "w26_compare.png"), dpi=130); plt.close(fig)
    json.dump(res, open(os.path.join(out, "w26_compare.json"), "w"), indent=1, ensure_ascii=False)

    hdr = ["case", "H", "Q", "zs", "rs", "lc", "hgrid"]
    for v in OBS:
        hdr += [f"area{v}", f"in{v}"]
    hdr += ["cover150", "exited150", "overpack_max_%(>=10uL)", "p_src_max_mmHg"]
    lines = []
    for k, r in res.items():
        g = r["args"]
        row = [k, g["H"], g["Q"], round(g["zs"], 2), g["rs"], g["lc"], g["hgrid"]]
        for v in OBS:
            row += [f"{r[v]['area_mm2']:.1f}", {True: "yes", False: "no", None: "-"}[r[v]["within_sd"]]]
        row += [f"{r[150]['capsule_cover']:.2f}", f"{r[150]['exited_uL']:.1f}",
                f"{100 * r['overpack_frac_max']:.2f}", f"{r['p_source_max_mmHg']:.1f}"]
        lines.append(row)
    with open(os.path.join(out, "w26_compare.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(lines)
    obs_row = ["Watanabe 2026 (mean ± SD)", "", "", "", "", "", ""]
    for v, (m_, s_) in OBS.items():
        obs_row += [f"{m_} ± {s_}", ""]
    obs_row += ["", "", "", ""]
    with open(os.path.join(out, "w26_compare.md"), "w") as f:
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for row in [obs_row] + lines:
            f.write("| " + " | ".join(str(x) for x in row) + " |\n")
    print(open(os.path.join(out, "w26_compare.md")).read())
    snaps(out, cases)


def snaps(out, cases):
    """各ケースの断面（分率 c）を 50・100・150 µL に近いスナップショットで並べる"""
    import glob
    fig, axs = plt.subplots(len(cases), 3, figsize=(13, 2.0 * len(cases) + 0.5), squeeze=False)
    for i, c in enumerate(cases):
        name = os.path.basename(c.rstrip("/"))
        q = json.load(open(os.path.join(c, "summary.json")))["args"]["Q"]
        files = glob.glob(os.path.join(c, "snap_*.npz"))
        tv = {f: float(os.path.basename(f)[5:-4]) * q for f in files}
        for j, v in enumerate(OBS):
            ax = axs[i, j]
            if not tv:
                ax.axis("off"); continue
            f = min(tv, key=lambda k: abs(tv[k] - v))
            d = np.load(f)
            re, ze = d["redges"] * 1e3, d["zedges"] * 1e3
            ax.pcolormesh(re, ze, np.where(d["cellvol"] > 0, d["cs"], np.nan).T, cmap="viridis", vmin=0, vmax=1)
            ax.set_aspect("equal"); ax.set_xlim(0, re[-1]); ax.set_ylim(0, ze[-1])
            ax.set_title(f"{name}  {tv[f]:.0f} uL", fontsize=8); ax.tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "w26_sections.png"), dpi=110); plt.close(fig)


TS = (0, 30, 60, 120, 300, 600)  # 表に出す注入終了からの時間 s


def intervals(t, ok):
    """真偽の列 ok が真の区間 [(始め, 終わり), ...]"""
    out, start = [], None
    for ti, o in zip(t, ok):
        if o and start is None:
            start = ti
        if not o and start is not None:
            out.append((start, prev)); start = None
        prev = ti
    if start is not None:
        out.append((start, prev))
    return out


def main_time():
    """重力ありの計算（batch_w26_gravity.sh）を、注入終了からの時間の軸で実測と比べる。
        python3 compare_w26.py time <出力フォルダ> <計算のフォルダ> <組> [組 ...]
    組ごとに g_<組>_v50・v100・v150 の metrics.csv を読み、正面の面積を注入終了からの時間 t_after_s で並べる。
    3 点すべてが実測の平均 ± SD に入る時間（1 s 刻みで判定）の区間を書く。待ち時間だけは未知なので振る。
    出力：w26_time_<組>.png（組ごと）、w26_time_all.png、w26_time.csv、w26_time.md、w26_time.json"""
    out, root, sets = sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    res = {}
    tg = np.arange(0, 601, 1.0)
    cols = {50: "C0", 100: "C1", 150: "C2"}
    nc = min(4, len(sets)); nrw = int(math.ceil(len(sets) / nc))
    fa, axg = plt.subplots(nrw, nc, figsize=(3.6 * nc + 0.5, 3.0 * nrw + 0.5), squeeze=False, sharey=True)
    axa = axg.reshape(1, -1)
    for a_ in axa[0, len(sets):]:
        a_.axis("off")
    for i, s in enumerate(sets):
        r = dict(area={}, cover={}, layer={}, tmax=None, overpack_max_pct=None)
        ok_all = np.ones_like(tg, bool)
        zmax = np.zeros_like(tg)  # 3 点のずれ |計算 − 平均| / SD の最大（小さいほど 3 点が同時に合う）
        tmax = 1e9
        fig, ax = plt.subplots(figsize=(6, 4.2))
        opmax = 0.0
        for v, (m_, s_) in OBS.items():
            c = os.path.join(root, f"g_{s}_v{v}")
            if not os.path.exists(os.path.join(c, "metrics.csv")):
                ok_all[:] = False; continue
            d = load(c)
            ta = d["t_after_s"]; inj_end = d["injected_uL"] >= v - 1.0
            if not inj_end.any():  # まだ注入中（途中の metrics.csv）
                ok_all[:] = False; continue
            ta, A = ta[inj_end], d["proj_area_mm2"][inj_end]
            tmax = min(tmax, ta.max())
            Ag = np.interp(tg, ta, A, right=np.nan)
            ok_all &= np.abs(Ag - m_) <= s_
            zmax = np.maximum(zmax, np.abs(Ag - m_) / s_)
            r["area"][v] = {t: float(np.interp(t, ta, A)) if t <= ta.max() + 1e-6 else None for t in TS}
            r["cover"][v] = {t: float(np.interp(t, ta, d["capsule_cover"][inj_end])) if t <= ta.max() + 1e-6 else None for t in TS}
            r["layer"][v] = {t: float(np.interp(t, ta, d["capsule_layer_mm"][inj_end])) if t <= ta.max() + 1e-6 else None for t in TS}
            big = d["injected_uL"] >= 10.0
            opmax = max(opmax, float(np.max(d["overpack_uL"][big] / d["injected_uL"][big])) * 100)
            for a_ in (ax, axa[0, i]):
                a_.plot(ta, A, color=cols[v], label=f"{v} uL")
                a_.axhspan(m_ - s_, m_ + s_, color=cols[v], alpha=0.15)
                a_.axhline(m_, color=cols[v], lw=0.6, ls=":")
        r["tmax"] = float(tmax) if tmax < 1e9 else None
        r["overpack_max_pct"] = opmax
        r["all_within_sd_intervals_s"] = intervals(tg[tg <= tmax], ok_all[tg <= tmax]) if tmax < 1e9 else []
        zz = np.where(tg <= tmax, zmax, np.inf)
        r["best_t_s"], r["best_zmax"] = (float(tg[np.argmin(zz)]), float(zz.min())) if np.isfinite(zz).any() else (None, None)
        res[s] = r
        for a_ in (ax, axa[0, i]):
            for (t1, t2) in r["all_within_sd_intervals_s"]:
                a_.axvspan(t1, t2, color="k", alpha=0.08)
            a_.set_xlabel("time after end of injection (s)"); a_.grid(alpha=0.3)
            a_.set_title(s if a_ is axa[0, i] else
                         f"{s}: frontal OVD area vs time after injection\nbands = Watanabe 2026 mean +/- SD; grey = all 3 within SD",
                         fontsize=8 if a_ is ax else 9)
        ax.set_ylabel("frontal projected area (mm2)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"w26_time_{s}.png"), dpi=130); plt.close(fig)
    axa[0, 0].set_ylabel("frontal projected area (mm2)"); axa[0, 0].legend(fontsize=7)
    fa.tight_layout(); fa.savefig(os.path.join(out, "w26_time_all.png"), dpi=120); plt.close(fa)
    json.dump(res, open(os.path.join(out, "w26_time.json"), "w"), indent=1, ensure_ascii=False)
    hdr = ["set"] + [f"A{v}@{t}s" for v in OBS for t in TS] + ["all-3-within-SD (s)", "tmax", "overpack_max_%",
                                                              "best_t_s", "best_max_abs_z"]
    lines = []
    for s, r in res.items():
        row = [s]
        for v in OBS:
            for t in TS:
                x = r["area"].get(v, {}).get(t)
                row.append("-" if x is None else f"{x:.1f}")
        iv = r["all_within_sd_intervals_s"]
        row += [" ".join(f"{a:.0f}-{b:.0f}" for a, b in iv) if iv else "none",
                "-" if r["tmax"] is None else f"{r['tmax']:.0f}", f"{r['overpack_max_pct']:.2f}",
                r["best_t_s"], None if r["best_zmax"] is None else round(r["best_zmax"], 3)]
        lines.append(row)
    with open(os.path.join(out, "w26_time.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(lines)
    # md は見やすいように 組 × 体積 の行、時間の列にする
    with open(os.path.join(out, "w26_time.md"), "w") as f:
        f.write("| set | V (uL) | obs mean ± SD | " + " | ".join(f"{t} s" for t in TS)
                + " | all 3 within SD (s) | best t (s): max abs z |\n")
        f.write("|" + "---|" * (len(TS) + 5) + "\n")
        for s, r in res.items():
            iv = r["all_within_sd_intervals_s"]
            ivs = " ".join(f"{a:.0f}–{b:.0f}" for a, b in iv) if iv else "none"
            bz = "-" if r["best_t_s"] is None else f"{r['best_t_s']:.0f}: {r['best_zmax']:.2f}"
            for v, (m_, s_) in OBS.items():
                vals = [r["area"].get(v, {}).get(t) for t in TS]
                f.write(f"| {s} | {v} | {m_} ± {s_} | " + " | ".join("-" if x is None else f"{x:.1f}" for x in vals)
                        + f" | {ivs if v == 50 else ''} | {bz if v == 50 else ''} |\n")
    print(open(os.path.join(out, "w26_time.md")).read())


def main_human():
    """ヒトの前房（実測との比較ではない）：注入終了から 0・30・60・120 s の前嚢中央の被覆率・層の厚さ・正面の面積。
        python3 compare_w26.py human <出力フォルダ> <計算のフォルダ> <組...>   → human_capsule.md / .csv"""
    out, root, sets = sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    hdr = ["set", "V_uL", "t_after_s", "capsule_cover", "capsule_layer_mm", "frontal_area_mm2", "exited_uL"]
    lines = []
    for s in sets:
        for v in OBS:
            c = os.path.join(root, f"g_{s}_v{v}")
            if not os.path.exists(os.path.join(c, "metrics.csv")):
                continue
            d = load(c)
            sel = d["injected_uL"] >= v - 1.0
            if not sel.any():
                continue
            ta = d["t_after_s"][sel]
            for t in (0, 30, 60, 120):
                if t > ta.max() + 1e-6:
                    continue
                f = lambda k: float(np.interp(t, ta, d[k][sel]))
                lines.append([s, v, t, f"{f('capsule_cover'):.2f}", f"{f('capsule_layer_mm'):.2f}",
                              f"{f('proj_area_mm2'):.1f}", f"{f('exited_uL'):.1f}"])
    with open(os.path.join(out, "human_capsule.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(lines)
    with open(os.path.join(out, "human_capsule.md"), "w") as fh:
        fh.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for row in lines:
            fh.write("| " + " | ".join(str(x) for x in row) + " |\n")
    print(open(os.path.join(out, "human_capsule.md")).read())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        main_time()
    elif len(sys.argv) > 1 and sys.argv[1] == "human":
        main_human()
    else:
        main()
