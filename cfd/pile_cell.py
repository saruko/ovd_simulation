#!/usr/bin/env python3
"""緩い山の OVD が前嚢（下の壁）にどれだけ接するか。糸の山を「壁の上に積んだ OVD の円柱の列（断面）」で表す単位の箱。

段階 4 の上限（緩い山、φ0 = 0.56〜0.71）では前嚢が「正面から見て覆われる」だけで、OVD が前嚢に密に接するかは分からない。
ここでは、房水を抱き込んだ山が自重（または締め付け）で沈んで締まり、壁に接していく過程を追う。2026-11-28 追加。

形（mm。r, z の軸対称だが、軸から十分遠い r = R0 から幅 W の環なので、ほぼ平面 2 次元。糸は環になる）
- 底 z = 0：前嚢（滑りなし）。
- 左右 r = R0、R0 + W：対称（u_r = 0、接線方向は自然境界＝せん断応力 0）。円柱の列は左右に鏡像で無限に続く。
- 上 z = Ztop：開いた境界（応力 0）。山から押し出された房水は上へ自由に抜ける（眼内なら山の上の前房へ）。
- 初期：直径 d の OVD の円（糸の断面）を ncol 列 × nrow 段に並べる。各段は下の段に点で接して載る（縦は間隔 d）。
  横の間隔 sx = π d / (4 φ0)。φ0 = π/4 = 0.785 で正方配列で接する。円と壁も点で接する（--gap で隙間を足せる）。
物理：run_axi.py と同じ（慣性なしのストークス流、Cross 粘度、粘度は OVD の分率 c で対数に混ぜる、マーカーで OVD を追う）。
  体積力 f_z = −c (ρ_ovd − ρ_w) g k（房水の静水圧は圧力に入れて引く）。k = 1 が自重、k ≫ 1 は締め付けの代わり
  （一様な体積力は一様な圧勾配と同じなので、山の骨格に σ ≈ Δρ g k h の応力がかかる場合に当たる）。
無次元時間 t* = t · Δρ g k h / η0（h は山の初めの高さ）。

    python3 pile_cell.py <出力フォルダ> --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1
出力：metrics.csv（時刻ごとの指標）、snaps.npz（決めた t* での分率の場）、summary.json
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stokes_axi import Mesh, read_msh22

OVDS = {  # η0 Pa·s, λ s, n（run_axi.py と同じ）
    "shellgan": (83.5, 0.14, 0.875),
    "discovisc": (282.6, 1.56, 0.919),
    "newton": (282.6, 0.0, 1.0),  # 検算用：ディスコビスコの η0 のニュートン流体
}
G_ACC = 9.81
MM = 1e-3


def write_geo(path, R0, W, Zt, zpile, lc, lcw, lctop):
    L = [
        f"Point(1) = {{{R0}, 0, 0, {lcw}}};",
        f"Point(2) = {{{R0 + W}, 0, 0, {lcw}}};",
        f"Point(3) = {{{R0 + W}, {Zt}, 0, {lctop}}};",
        f"Point(4) = {{{R0}, {Zt}, 0, {lctop}}};",
        "Line(1) = {1, 2};", "Line(2) = {2, 3};", "Line(3) = {3, 4};", "Line(4) = {4, 1};",
        "Curve Loop(1) = {1, 2, 3, 4};", "Plane Surface(1) = {1};",
        "Field[1] = Distance;", "Field[1].CurvesList = {1};", "Field[1].Sampling = 2000;",
        "Field[2] = Threshold;", "Field[2].InField = 1;", f"Field[2].SizeMin = {lcw};",
        f"Field[2].SizeMax = {lctop};", f"Field[2].DistMin = {3 * lcw};", f"Field[2].DistMax = {3 * lcw + 1e-6};",
        "Field[3] = Box;", f"Field[3].VIn = {lc};", f"Field[3].VOut = {lctop};",
        f"Field[3].XMin = {R0 - 1}; Field[3].XMax = {R0 + W + 1};", f"Field[3].YMin = -1; Field[3].YMax = {zpile};",
        f"Field[3].Thickness = {0.3 * (Zt - zpile)};",
        "Field[4] = Min;", "Field[4].FieldsList = {2, 3};", "Background Field = 4;",
        "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.MeshSizeFromPoints = 0;", "Mesh.Algorithm = 6;",
        'Physical Curve("bottom") = {1};', 'Physical Curve("side") = {2, 4};', 'Physical Curve("top") = {3};',
        'Physical Surface("fluid") = {1};',
    ]
    open(path, "w").write("\n".join(L) + "\n")


def write_metrics(out, rows):
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ovd", default="discovisc", choices=list(OVDS))
    ap.add_argument("--d", type=float, default=0.2, help="糸（円）の直径 mm")
    ap.add_argument("--h", type=float, default=1.0, help="山の高さの目安 mm（段数 = round(h/d)）")
    ap.add_argument("--phi0", type=float, default=0.71, help="初めの充填率（≤ π/4）")
    ap.add_argument("--ncol", type=int, default=4, help="列の数（箱の幅 W = ncol·sx）")
    ap.add_argument("--single", action="store_true", help="検算：幅 --W_single の箱の中央に円を 1 つだけ置く")
    ap.add_argument("--W_single", type=float, default=6.0, help="単独の円の箱の幅（d の倍数）")
    ap.add_argument("--k", type=float, default=1.0, help="重力の倍率（0 で重力なし＝動かないことの検算）")
    ap.add_argument("--gap", type=float, default=0.0, help="円と壁、円どうしの縦の初めの隙間（背景格子の何個分）")
    ap.add_argument("--R0", type=float, default=50.0, help="箱の内側の半径 mm（軸から十分遠くして平面に近づける）")
    ap.add_argument("--margin", type=float, default=0.4, help="山の上の房水の高さ mm")
    ap.add_argument("--hfrac", type=float, default=20.0, help="背景格子の大きさ = d / hfrac")
    ap.add_argument("--lcfrac", type=float, default=10.0, help="山の中の要素の大きさ = d / lcfrac")
    ap.add_argument("--lcwfrac", type=float, default=20.0, help="底の近くの要素の大きさ = d / lcwfrac")
    ap.add_argument("--ppc", type=float, default=30.0, help="d/20 の背景格子 1 個あたりの初めのマーカー数（充填部）")
    ap.add_argument("--rho_ovd", type=float, default=1040.0)
    ap.add_argument("--rho_w", type=float, default=1000.0)
    ap.add_argument("--muw", type=float, default=0.75e-3, help="房水の粘度 Pa·s（run_axi.py の既定）")
    ap.add_argument("--tstar_end", type=float, default=60.0)
    ap.add_argument("--dtstar_max", type=float, default=1.0, help="解き直しの間隔の上限（t* の単位）")
    ap.add_argument("--dtstar_min", type=float, default=1e-4)
    ap.add_argument("--cfl_solve", type=float, default=0.5, help="u99 × 解き直しの間隔 ≤ cfl_solve × 背景格子")
    ap.add_argument("--cfl", type=float, default=0.25)
    ap.add_argument("--nsmooth", type=int, default=1)
    ap.add_argument("--advect", default="p2", choices=["psi", "p2"],
                    help="マーカーを動かす速度（run_axi.py と同じ 2 通り）。2026-11-29 の試運転：psi は列どうしのすき間への"
                         "マーカーの溜まりを抑える（c_max 1.4 対 2.5）が、速さの 99 パーセンタイルが時間とともに増え、"
                         "cfl_solve 1 以上でマーカーが山の上へ飛び出した（頂の高さ 1.0 → 1.4 mm）。既定は段階 2・3 と同じ p2")
    ap.add_argument("--maxsteps", type=int, default=3000)
    ap.add_argument("--u99_core", action="store_true", help="刻みを決める速さを OVD 分率 ≥ 0.5 のセルのマーカーだけで測る")
    ap.add_argument("--wall_max", type=float, default=1e9, help="計算時間の上限 s（超えたらその時点で結果を書いて終える）")
    ap.add_argument("--snap_tstar", type=float, nargs="*", default=[0, 0.3, 1, 3, 10, 30, 60])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_wall0 = time.time()

    d = a.d
    hg = d / a.hfrac
    gap = a.gap * hg
    if a.single:
        nrow, ncol = 1, 1
        sx = a.W_single * d
        phi_design = math.pi * d * d / 4 / (sx * d)
    else:
        nrow = max(1, int(round(a.h / d)))
        ncol = a.ncol
        sx = math.pi * d / (4 * a.phi0)
        if sx < d * (1 - 1e-9):
            raise SystemExit("phi0 > π/4 は縦に積んだ柱では作れない")
        phi_design = a.phi0
    sy = d + gap
    W = ncol * sx
    h0 = nrow * sy  # 山の初めの高さ（mm）。最上段の円の頂まで
    Zt = math.ceil((h0 + a.margin) / hg) * hg
    R0 = a.R0
    lc = d / a.lcfrac
    lcw = d / a.lcwfrac
    lctop = min(2.5 * lc, 0.1)

    # ---- メッシュ ----
    geo = os.path.join(a.out, "cell.geo"); msh = os.path.join(a.out, "cell.msh")
    write_geo(geo, R0, W, Zt, h0 + 0.5 * d, lc, lcw, lctop)
    subprocess.run(["gmsh", geo, "-2", "-format", "msh22", "-o", msh], check=True, capture_output=True)
    pts, tris, edges = read_msh22(msh)
    m = Mesh(pts * MM, tris, edges)
    print(f"メッシュ：三角形 {len(m.tri)}、P2 節点 {m.n2}。W {W:.4f} mm、段 {nrow}、列 {ncol}、h0 {h0:.3f} mm", flush=True)

    # ---- 境界条件 ----
    bc = {}
    for nd in m.boundary_nodes("bottom"):
        bc[int(nd)] = 0.0; bc[int(m.n2 + nd)] = 0.0
    for nd in m.boundary_nodes("side"):
        bc[int(nd)] = 0.0  # u_r = 0（対称）。u_z は与えない（せん断応力 0）

    eta0, lam, nn = OVDS[a.ovd]
    drho = a.rho_ovd - a.rho_w
    drho_g = a.k * G_ACC * drho  # N/m³
    T0 = eta0 / (drho_g * h0 * MM) if drho_g > 0 else 1.0  # t* = t / T0

    def mu_of(c_e, gam):
        mu_o = a.muw + (eta0 - a.muw) / (1 + (lam * gam) ** nn)
        cc = np.clip(c_e, 0, 1)
        return np.exp((1 - cc) * np.log(a.muw) + cc * np.log(mu_o))

    # ---- 背景格子（r は幅をちょうど割り切る大きさ、z は hg） ----
    nr = int(round(W / hg)); hr = W / nr * MM
    hz = hg * MM; nz = int(round(Zt / hg))
    redges = R0 * MM + np.arange(nr + 1) * hr
    zedges = np.arange(nz + 1) * hz
    rc = 0.5 * (redges[1:] + redges[:-1])
    zc_ = 0.5 * (zedges[1:] + zedges[:-1])
    cellvol = (math.pi * (redges[1:] ** 2 - redges[:-1] ** 2))[:, None] * hz * np.ones((1, nz))

    # ---- マーカー：円の中に体積で一様（密度 ∝ r）に Halton 列で置く ----
    zpile = nrow * sy
    vbox = math.pi * ((R0 + W) ** 2 - R0 ** 2) * zpile * MM ** 3
    frac_area = phi_design * d / sy
    n_target = a.ppc * (W * zpile * frac_area) / (d / 20) ** 2
    ncand = int(n_target / frac_area)
    u = qmc.Halton(d=2, scramble=True, seed=a.seed).random(ncand)
    rr = np.sqrt(R0 ** 2 + u[:, 0] * ((R0 + W) ** 2 - R0 ** 2))  # mm
    zz = u[:, 1] * zpile
    i = np.clip(np.floor((rr - R0) / sx).astype(int), 0, ncol - 1)
    j = np.clip(np.floor(zz / sy).astype(int), 0, nrow - 1)
    cr = R0 + (i + 0.5) * sx
    cz = j * sy + gap + 0.5 * d
    keep = (rr - cr) ** 2 + (zz - cz) ** 2 <= (0.5 * d) ** 2
    P = np.column_stack([rr[keep], zz[keep]]) * MM
    vm = vbox / ncand
    V0 = len(P) * vm
    P_init = P.copy()
    V_exact = ncol * nrow * math.pi * d * d / 4 * 2 * math.pi * (R0 + 0.5 * W) * MM ** 3  # パップスの定理（列の中心の平均 r）
    print(f"マーカー {len(P)}、体積 {V0 * 1e9:.5f} µL（円の厳密値との差 {100 * (V0 / V_exact - 1):+.2f}%）", flush=True)
    h_el = np.sqrt(2 * np.abs(m.area))

    def grid_c(X):
        H_, _, _ = np.histogram2d(X[:, 0], X[:, 1], bins=[redges, zedges])
        return H_ * vm / cellvol

    def smooth_grid(c):
        # 体積で重み付けした 3×3 の平均。左右は鏡像（対称境界）、上下は外を数えない
        w = cellvol
        num = np.pad(c * w, ((1, 1), (0, 0)), mode="symmetric"); den = np.pad(w, ((1, 1), (0, 0)), mode="symmetric")
        num = np.pad(num, ((0, 0), (1, 1))); den = np.pad(den, ((0, 0), (1, 1)))
        sn = sum(num[1 + p:nr + 1 + p, 1 + q:nz + 1 + q] for p in (-1, 0, 1) for q in (-1, 0, 1))
        sd = sum(den[1 + p:nr + 1 + p, 1 + q:nz + 1 + q] for p in (-1, 0, 1) for q in (-1, 0, 1))
        return np.clip(sn / sd, 0, 1)

    def c_at_quad(cs):
        fr = np.clip((m.rq - redges[0]) / hr - 0.5, 0, nr - 1.000001); fz = np.clip(m.zq / hz - 0.5, 0, nz - 1.000001)
        i0 = np.floor(fr).astype(int); j0 = np.floor(fz).astype(int)
        i1 = np.minimum(i0 + 1, nr - 1); j1 = np.minimum(j0 + 1, nz - 1)
        wr = fr - i0; wz = fz - j0
        return ((1 - wr) * (1 - wz) * cs[i0, j0] + wr * (1 - wz) * cs[i1, j0]
                + (1 - wr) * wz * cs[i0, j1] + wr * wz * cs[i1, j1])

    def rk2(X, hstep, vel, vX=None):
        if vX is None:
            vX, _ = vel(X)
        v2, _ = vel(X + 0.5 * hstep * vX)
        Xn = X + hstep * v2
        en, _ = m.locate(Xn)
        back = en < 0
        Xn[back] = X[back]
        return Xn

    # ---- 指標 ----
    nzw = max(1, int(round(d / hg)))  # 壁の近く（高さ d まで）の行数
    aw = rc  # 幅の重み（環の面積 ∝ r）

    def metrics(c_raw, cs, X):
        b = c_raw[:, 0]
        f05 = float(np.sum(aw * (b >= 0.5)) / np.sum(aw))
        f09 = float(np.sum(aw * (b >= 0.9)) / np.sum(aw))
        f05s = float(np.sum(aw * (cs[:, 0] >= 0.5)) / np.sum(aw))
        phi_w = float(np.sum(c_raw[:, :nzw] * cellvol[:, :nzw]) / np.sum(cellvol[:, :nzw]))
        b1 = float(np.sum(aw * b) / np.sum(aw))  # 一番下の行の平均分率
        ztop = float(np.percentile(X[:, 1], 99.9)) / MM
        zmean = float(np.mean(X[:, 1])) / MM
        vol = len(X) * vm
        phi_mean = vol / (math.pi * ((R0 + W) ** 2 - R0 ** 2) * MM ** 2 * ztop * MM)
        over = float(np.sum(np.maximum(c_raw - 1, 0) * cellvol))
        return dict(f_wall05=f05, f_wall09=f09, f_wall05_smooth=f05s, c_row1=b1, phi_wall=phi_w,
                    z_top_mm=ztop, z_mean_mm=zmean, phi_mean=phi_mean, overpack_frac=over / V0,
                    vol_err_frac=vol / V0 - 1, c_max=float(c_raw.max()))

    # ---- 時間進行 ----
    gam = np.zeros(m.rq.shape)
    t = 0.0
    rows = []
    snaps = {}
    snap_list = sorted(a.snap_tstar)
    c_raw = grid_c(P); cs = smooth_grid(c_raw)
    row0 = dict(step=0, t_s=0.0, tstar=0.0, dt_s=0.0, u99_mm_s=0.0, picard=0, **metrics(c_raw, cs, P),
                elapsed_s=round(time.time() - t_wall0, 1))
    rows.append(row0)
    snaps["0"] = c_raw.astype(np.float32)
    snap_list = [s for s in snap_list if s > 0]
    u_top0 = None
    step = 0
    while t / T0 < a.tstar_end - 1e-9 and step < a.maxsteps:
        step += 1
        cg = grid_c(P)
        c_prev = cg
        for _ in range(a.nsmooth):
            cg = smooth_grid(cg)
        cq = c_at_quad(cg)
        rhs = m.body_force_rhs(-drho_g * cq) if drho_g != 0 else None
        mu = mu_of(cq, gam)
        for it in range(15):
            ur, uz, p = m.solve(mu, bc, rhs)
            gam = m.strain_rate(ur, uz)
            mu_new = mu_of(cq, gam)
            change = np.max(np.abs(np.log(mu_new / mu)))
            mu = np.exp(0.5 * np.log(mu) + 0.5 * np.log(mu_new))
            if change < 0.03:
                break
        if a.advect == "psi":  # 流れ関数から作った発散のない速度（円どうしの狭いすき間にマーカーが溜まるのを抑える）
            psi = m.streamfunction(ur, uz)
            vel = lambda X: m.velocity_psi_at(X, psi)
        else:
            vel = lambda X: m.velocity_at(X, ur, uz)
        v, e = vel(P)
        sp_ = np.linalg.norm(v, axis=1)
        if a.u99_core:
            # 刻みを決める速さを、OVD 分率 ≥ 0.5 のセルにいるマーカーだけで測る。2026-11-29：φ0 0.56 のディスコビスコで、
            # 境界からはみ出した分率の低い薄い縁（粘度がほぼ房水）が体積力で速く沈み、その速さ（山の本体の約 50 倍）で
            # 刻みが決まって計算が進まなかった（t* 0.18 に 9 分）。縁のマーカーは下の細かい刻みで動かす
            ii = np.clip(np.searchsorted(redges, P[:, 0]) - 1, 0, nr - 1)
            jj = np.clip(np.searchsorted(zedges, P[:, 1]) - 1, 0, nz - 1)
            core = c_prev[ii, jj] >= 0.5
            u99 = float(np.percentile(sp_[core], 99)) if core.sum() > 100 else float(np.percentile(sp_, 99))
        else:
            u99 = float(np.percentile(sp_, 99))
        if u_top0 is None:
            top = P[:, 1] >= np.percentile(P[:, 1], 99)
            u_top0 = float(np.mean(v[top, 1]))  # 山の頂の初めの沈む速さ（負が下向き）
            gam_max0 = float(np.percentile(gam, 99))
        if drho_g == 0:
            dt_solve = 1.0
        else:
            dt_solve = a.cfl_solve * hz / max(u99, 1e-30)
            dt_solve = min(max(dt_solve, a.dtstar_min * T0), a.dtstar_max * T0, a.tstar_end * T0 - t)
        tt = 0.0
        while tt < dt_solve - 1e-12 * dt_solve:
            v, e = vel(P)
            ratio = np.linalg.norm(v, axis=1) / h_el[np.maximum(e, 0)]
            dts = min(dt_solve - tt, a.cfl / max(np.percentile(ratio, 95), 1e-30))
            lev = np.minimum(np.ceil(np.log2(np.maximum(ratio * dts / a.cfl, 1.0))).astype(int), 8)
            Pn = P.copy()
            for L in np.unique(lev):
                idx = np.nonzero(lev == L)[0]
                nsub = 2 ** int(L); hstep = dts / nsub
                X = P[idx]
                for s in range(nsub):
                    X = rk2(X, hstep, vel, v[idx] if s == 0 else None)
                Pn[idx] = X
            P = Pn
            tt += dts
        t += dt_solve
        c_raw = grid_c(P); cs = smooth_grid(c_raw)
        row = dict(step=step, t_s=t, tstar=t / T0, dt_s=dt_solve, u99_mm_s=u99 / MM, picard=it + 1,
                   **metrics(c_raw, cs, P), elapsed_s=round(time.time() - t_wall0, 1))
        rows.append(row)
        due = [s for s in snap_list if t / T0 >= s - 1e-9]
        for s in due:
            snaps[f"{s:g}"] = c_raw.astype(np.float32)
        snap_list = [s for s in snap_list if s not in due]
        if step % 20 == 0:
            print(f"step {step} t* {t / T0:.4g} f05 {row['f_wall05']:.3f} f09 {row['f_wall09']:.3f} "
                  f"phiw {row['phi_wall']:.3f} phim {row['phi_mean']:.3f} over {row['overpack_frac']:.4f} "
                  f"it {it + 1} el {time.time() - t_wall0:.0f}s", flush=True)
            write_metrics(a.out, rows)
        if drho_g == 0 and step >= 3:
            break
        if row["phi_wall"] >= 0.995 and row["f_wall09"] >= 0.999:
            break
        if time.time() - t_wall0 > a.wall_max:
            print(f"計算時間の上限 {a.wall_max:.0f} s で打ち切り（t* {t / T0:.4g}）", flush=True)
            break
    write_metrics(a.out, rows)
    snaps[f"end"] = c_raw.astype(np.float32)
    np.savez_compressed(os.path.join(a.out, "snaps.npz"), redges=redges / MM, zedges=zedges / MM,
                        keys=np.array(list(snaps.keys())), tstar_end=t / T0,
                        **{f"c_{k}": v for k, v in snaps.items()})
    summ = dict(max_disp_mm=float(np.max(np.linalg.norm(P - P_init, axis=1)) / MM),
                umax_last_mm_s=float(np.max(np.hypot(ur, uz)) / MM),args=vars(a), mesh_cells=len(m.tri), W_mm=W, sx_mm=sx, nrow=nrow, ncol=ncol, h0_mm=h0,
                Ztop_mm=Zt, n_markers=len(P), marker_vol_err_vs_circles=V0 / V_exact - 1,
                eta0=eta0, T0_s=T0, u_top0_mm_s=u_top0 / MM if u_top0 is not None else None,
                u_scale_mm_s=drho_g * (d * MM) ** 2 / eta0 / MM if drho_g else 0.0,
                gamma99_0=gam_max0 if u_top0 is not None else None,
                final=rows[-1], elapsed_s=round(time.time() - t_wall0, 1))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(f"完了 {time.time() - t_wall0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
