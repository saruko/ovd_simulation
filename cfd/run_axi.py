#!/usr/bin/env python3
"""前房への OVD 注入を、軸対称のストークス流＋マーカーで計算する。

形（mm、z が前方。r = 0 が光軸）:
- 底：虹彩・水晶体前面を平面 z = 0 とする（剛体の壁）。
- 角膜後面：(A, 0) と頂点 (0, H) を通る球面。
- 出口：隅角の高さ z_out までを輪状の出口（応力 0）とする。創口（サイドポート）の代わり。
- 注入：光軸上、深さ z_s の小球（半径 r_s）の表面から一様に流し出す。針の向きは表せない（等方的な湧き出し）。
物理：慣性なし（ストークス流）。OVD は Cross モデル、房水はニュートン流体。粘度は OVD の分率 c で対数に混ぜる。
OVD の位置は、注入した体積を運ぶマーカー（粒子）で追う。要素の c はマーカーの体積の和 / 要素の体積。
重力（--gravity、既定 0＝なし）：−z 向き（角膜を上にして置いた眼）。体積力 f_z = −c (ρ_ovd − ρ_w) g（房水の静水圧は
圧力に入れて引く）。--trest で注入を止めた後も計算を続ける（小球は速度 0 の障害物として残る）。2026-11-28 追加。

    python3 run_axi.py <出力フォルダ> --ovd shellgan --A 6.6 --H 3.3 --Q 11.1 --tend 13.5 --out 4.5 9 13.5
出力：metrics.csv（時刻ごとの指標）、snap_<t>.npz と snap_<t>.png、summary.json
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
import matplotlib
from scipy.stats import qmc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stokes_axi import Mesh, read_msh22

OVDS = {  # η0 Pa·s, λ s, n（Cross：η = η0 / (1 + (λγ̇)^n)、25℃）
    "shellgan": (83.5, 0.14, 0.875),      # Watanabe 2025 の公表係数（Watanabe 2021 の表と 4% 以内）
    "discovisc": (282.6, 1.56, 0.919),    # Watanabe 2019 Fig.2b の数値化（Watanabe 2021 の表と 1–100 /s で 4% 以内）
    "cohesive": (200.0, 3.0, 0.883),      # Watanabe 2025（1% HA SEIKAGAKU）
    "newton": (83.5, 0.0, 1.0),           # 検算用：シェルガンの η0 のニュートン流体（Huppert の粘性重力流と比べる）
}
G_ACC = 9.81  # 重力加速度 m/s²


def write_geo(path, a):
    A, H, zs, rs, zo = a.A, a.H, a.zs, a.rs, a.zout
    Rc = (A * A + H * H) / (2 * H)
    zc = H - Rc
    Ao = math.sqrt(Rc * Rc - (zo - zc) ** 2)
    L = [
        f"Point(1) = {{0, 0, 0, {a.lc_wall}}};",
        f"Point(2) = {{{Ao}, 0, 0, {a.lc_out}}};",
        f"Point(3) = {{{Ao}, {zo}, 0, {a.lc_out}}};",
        f"Point(4) = {{0, {H}, 0, {a.lc}}};",
        f"Point(5) = {{0, {zc}, 0, {a.lc}}};",
        f"Point(6) = {{0, {zs + rs}, 0, {a.lc_src}}};",
        f"Point(7) = {{{rs}, {zs}, 0, {a.lc_src}}};",
        f"Point(8) = {{0, {zs - rs}, 0, {a.lc_src}}};",
        f"Point(9) = {{0, {zs}, 0, {a.lc_src}}};",
        "Line(1) = {1, 2};",            # 底（虹彩・水晶体前面）
        "Line(2) = {2, 3};",            # 出口
        "Circle(3) = {3, 5, 4};",       # 角膜後面
        "Line(4) = {4, 6};",            # 軸（上）
        "Circle(5) = {6, 9, 7};",       # 注入の小球
        "Circle(6) = {7, 9, 8};",
        "Line(7) = {8, 1};",            # 軸（下）
        "Curve Loop(1) = {1, 2, 3, 4, 5, 6, 7};",
        "Plane Surface(1) = {1};",
        # 底の壁と小球の近くを細かく
        "Field[1] = Distance;", "Field[1].CurvesList = {5, 6};", "Field[1].Sampling = 200;",
        "Field[2] = Threshold;", "Field[2].InField = 1;", f"Field[2].SizeMin = {a.lc_src};",
        f"Field[2].SizeMax = {a.lc};", "Field[2].DistMin = 0.1;", "Field[2].DistMax = 1.5;",
        "Field[3] = Distance;", "Field[3].CurvesList = {1, 3};", "Field[3].Sampling = 400;",
        "Field[4] = Threshold;", "Field[4].InField = 3;", f"Field[4].SizeMin = {a.lc_wall};",
        f"Field[4].SizeMax = {a.lc};", "Field[4].DistMin = 0.05;", "Field[4].DistMax = 0.6;",
        "Field[5] = Min;", "Field[5].FieldsList = {2, 4};", "Background Field = 5;",
        "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.Algorithm = 6;",
        'Physical Curve("lens") = {1};', 'Physical Curve("outlet") = {2};', 'Physical Curve("cornea") = {3};',
        'Physical Curve("axis") = {4, 7};', 'Physical Curve("source") = {5, 6};', 'Physical Surface("fluid") = {1};',
    ]
    open(path, "w").write("\n".join(L) + "\n")
    return Ao, Rc, zc


def write_metrics(out, rows):
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def chamber_volume(A, H):
    """球冠の体積（mm³ = µL）"""
    return math.pi * H * (3 * A * A + H * H) / 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ovd", default="shellgan", choices=list(OVDS))
    ap.add_argument("--A", type=float, default=6.6, help="隅角の半径 mm（豚眼：角膜面積 136 mm² から約 6.6）")
    ap.add_argument("--H", type=float, default=3.3, help="前房深度 mm（豚眼は文献値なし。容積約 250 µL になる 3.3 を既定）")
    ap.add_argument("--zs", type=float, default=None, help="注入点の深さ mm（既定は H/2）")
    ap.add_argument("--rs", type=float, default=0.3, help="注入の小球の半径 mm")
    ap.add_argument("--zout", type=float, default=0.15, help="出口（隅角）の高さ mm")
    ap.add_argument("--Q", type=float, default=11.1, help="注入速度 µL/s（Watanabe 2025：0.1 mL を 9 秒）")
    ap.add_argument("--tend", type=float, default=13.5)
    ap.add_argument("--out_times", type=float, nargs="*", default=[4.5, 9.0, 13.5])
    ap.add_argument("--trest", type=float, default=0.0, help="注入を止めた後に計算を続ける時間 s（小球は速度 0 の障害物として残す）")
    ap.add_argument("--gravity", type=float, default=0.0,
                    help="重力の倍率（0 で従来どおり重力なし、1 で地上の重力）。向きは −z（水晶体の向き）：豚眼を角膜を上にして置いた場合")
    ap.add_argument("--rho_ovd", type=float, default=1040.0, help="OVD の密度 kg/m³（シェルガン、Watanabe 2025 の CFD の値）")
    ap.add_argument("--rho_w", type=float, default=1000.0, help="房水の密度 kg/m³")
    ap.add_argument("--eta0_scale", type=float, default=1.0, help="OVD の η0 に掛ける倍率（35℃ の近似に 0.5）")
    ap.add_argument("--cfl_solve", type=float, default=0.5,
                    help="重力で動く速さ（99 パーセンタイル）× 解き直しの間隔 ≤ cfl_solve × hgrid")
    ap.add_argument("--dt_min", type=float, default=2e-3, help="解き直しの間隔の下限 s")
    ap.add_argument("--dt_max", type=float, default=5.0, help="注入後の解き直しの間隔の上限 s")
    ap.add_argument("--slip", nargs="*", default=[], choices=["cornea", "lens"],
                    help="滑り壁にする壁（既定はどちらも滑りなし）。OVD が壁に付かない場合の感度")
    ap.add_argument("--muw", type=float, default=0.75e-3, help="房水の粘度 Pa·s")
    ap.add_argument("--lc", type=float, default=0.15)
    ap.add_argument("--lc_src", type=float, default=0.05)
    ap.add_argument("--lc_wall", type=float, default=0.06)
    ap.add_argument("--lc_out", type=float, default=0.03)
    ap.add_argument("--dt", type=float, default=0.1, help="ストークス方程式を解き直す間隔 s")
    ap.add_argument("--nmark", type=float, default=6e5, help="終了時のマーカーの数（目安）")
    ap.add_argument("--hgrid", type=float, default=0.1, help="OVD の分率を数える背景格子の大きさ mm")
    ap.add_argument("--nsmooth", type=int, default=1, help="粘度に使う分率をならす回数")
    ap.add_argument("--cfl", type=float, default=0.25, help="マーカーの 1 ステップで進む距離 / 要素の大きさ")
    ap.add_argument("--pct", type=float, default=95.0, help="全体の刻みを決める速度/要素寸法のパーセンタイル（速いマーカーは細かく刻む）")
    ap.add_argument("--maxlev", type=int, default=10, help="細かく刻む段の上限（2^maxlev 回）")
    ap.add_argument("--advect", default="p2", choices=["psi", "p2"],
                    help="マーカーを動かす速度（P2 の速度 / 流れ関数から作った発散のない速度。psi は 1.5–2 倍遅い）")
    ap.add_argument("--rcap", type=float, default=3.5, help="前嚢中央とみなす半径 mm")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.zs is None:
        a.zs = a.H / 2
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    # ---- メッシュ ----
    geo = os.path.join(a.out, "chamber.geo")
    msh = os.path.join(a.out, "chamber.msh")
    Ao, Rc, zc = write_geo(geo, a)
    subprocess.run(["gmsh", geo, "-2", "-format", "msh22", "-o", msh], check=True, capture_output=True)
    m = Mesh(*read_msh22(msh))
    print(f"メッシュ：三角形 {len(m.tri)}、P2 節点 {m.n2}。前房容積（球冠）{chamber_volume(a.A, a.H):.1f} µL", flush=True)
    MM = 1e-3  # 計算は SI（m）で行う
    m.p1 = m.p1 * MM
    m2 = Mesh(m.p1, m.tri, m.edges_named)  # m 単位で作り直す
    m = m2

    # ---- 境界条件 ----
    Q = a.Q * 1e-9  # m³/s
    rs = a.rs * MM
    zs = a.zs * MM
    Us = Q / (4 * math.pi * rs * rs)
    bc = {}
    for name in ("lens", "cornea"):
        for nd in m.boundary_nodes(name):
            bc[int(nd)] = 0.0
            bc[int(m.n2 + nd)] = 0.0
    for nd in m.boundary_nodes("axis"):
        bc[int(nd)] = 0.0
    for nd in m.boundary_nodes("source"):
        x = m.p2[nd] - np.array([0.0, zs])
        n = x / np.linalg.norm(x)
        bc[int(nd)] = Us * n[0]
        bc[int(m.n2 + nd)] = Us * n[1]
    src_nodes = m.boundary_nodes("source")
    bc_rest = dict(bc)  # 注入を止めた後：小球の表面も速度 0
    for nd in src_nodes:
        bc_rest[int(nd)] = 0.0
        bc_rest[int(m.n2 + nd)] = 0.0
    # 滑り壁（--slip）：OVD が角膜内皮（や水晶体・虹彩）に付かず滑る場合の感度。軸と出口の端の節点は滑りなしのまま
    slip = {}
    ends = set(m.boundary_nodes("axis").tolist()) | set(m.boundary_nodes("outlet").tolist())
    for name in a.slip:
        for nd in m.boundary_nodes(name):
            if int(nd) in ends:
                continue
            x = m.p2[nd]
            slip[int(nd)] = (x[0], x[1] - zc * MM) if name == "cornea" else (0.0, -1.0)
            for d_ in (bc, bc_rest):
                d_.pop(int(nd), None); d_.pop(int(m.n2 + nd), None)
    t_total = a.tend + a.trest
    drho_g = a.gravity * G_ACC * (a.rho_ovd - a.rho_w)  # N/m³。分率 c の所に −c·drho_g の体積力（房水の静水圧は引いてある）

    eta0, lam, nn = OVDS[a.ovd]
    eta0 = eta0 * a.eta0_scale

    def mu_of(c_e, gam):
        mu_o = a.muw + (eta0 - a.muw) / (1 + (lam * gam) ** nn)
        cc = np.clip(c_e, 0, 1)
        return np.exp((1 - cc) * np.log(a.muw) + cc * np.log(mu_o))

    # ---- OVD の分率は (r, z) の背景格子で数える ----
    # 要素ごとに数えると、軸の近くの小さな要素に入るマーカーが 1 個未満になり、分率が雑音になる
    # （2026-11-28 の最初の実行で確認）。格子の各セルの流体の体積を前もって測り、体積で重み付けする。
    hg = a.hgrid * MM
    nr = int(math.ceil((Ao + 0.05) * MM / hg)); nz = int(math.ceil((a.H + 0.05) * MM / hg))
    redges = np.arange(nr + 1) * hg; zedges = np.arange(nz + 1) * hg
    rc = 0.5 * (redges[1:] + redges[:-1])
    ns = 8  # セルあたり ns×ns 点で流体の体積を測る
    sub = (np.arange(ns) + 0.5) / ns * hg
    sr = (redges[:-1][:, None] + sub[None, :]).ravel()
    szz = (zedges[:-1][:, None] + sub[None, :]).ravel()
    SR, SZ = np.meshgrid(sr, szz, indexing="ij")
    es_, _ = m.locate(np.column_stack([SR.ravel(), SZ.ravel()]))
    inside = (es_ >= 0).reshape(nr * ns, nz * ns)
    dv = 2 * math.pi * SR * (hg / ns) ** 2 * inside               # 回転体の体積
    cellvol = dv.reshape(nr, ns, nz, ns).sum(axis=(1, 3))         # (nr, nz)
    full = 2 * math.pi * rc[:, None] * hg * hg * np.ones((1, nz))
    valid = cellvol > 0.25 * full                                 # 壁で大きく欠けたセルは隣で代用

    def grid_c():
        if len(P) == 0:
            return np.zeros((nr, nz))
        H_, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=[redges, zedges])
        return np.where(cellvol > 0, H_ * vm / np.maximum(cellvol, 1e-30), 0.0)

    def smooth_grid(c):
        # 体積で重み付けした 3×3 の平均（欠けたセルも隣の値で埋まる）
        w = cellvol * valid
        num = np.pad(c * w, 1); den = np.pad(w, 1)
        sn = sum(num[1 + i:nr + 1 + i, 1 + j:nz + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
        sd = sum(den[1 + i:nr + 1 + i, 1 + j:nz + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1))
        return np.clip(np.where(sd > 0, sn / np.maximum(sd, 1e-30), 0.0), 0, 1)

    def c_at_quad(cs):
        # 積分点の分率（セル中心の値の双線形補間）
        fr = np.clip(m.rq / hg - 0.5, 0, nr - 1.000001); fz = np.clip(m.zq / hg - 0.5, 0, nz - 1.000001)
        i0 = np.floor(fr).astype(int); j0 = np.floor(fz).astype(int)
        i1 = np.minimum(i0 + 1, nr - 1); j1 = np.minimum(j0 + 1, nz - 1)
        wr = fr - i0; wz = fz - j0
        return ((1 - wr) * (1 - wz) * cs[i0, j0] + wr * (1 - wz) * cs[i1, j0]
                + (1 - wr) * wz * cs[i0, j1] + wr * wz * cs[i1, j1])

    # ---- マーカー ----
    v_total = Q * a.tend
    vm = v_total / a.nmark       # マーカー 1 個の体積（m³）
    P = np.zeros((0, 2))         # 位置 (r, z)
    carry = 0.0
    injected = exited = 0.0
    h_el = np.sqrt(2 * np.abs(m.area))

    halton = qmc.Halton(d=2, scramble=True, seed=a.seed)

    def inject(dt):
        # dt の間に出た分 Q·dt を、小球の外の殻に体積で一様に（分率 1 で）置く。殻の外径は体積で決める：
        # (4π/3)(ρ_out³ − rs³) = Q·dt（湧き出しの流れで dt の間に小球の表面から進む距離と同じ）。
        # 2026-11-28 の不具合：以前は外径を rs + Us·dt（表面の速さ × dt）としていたため、dt が大きいと
        # 殻が厚すぎて置いた分率が 1 より小さく（Us·dt = rs で 0.43）、小球の周りに OVD の薄い「空洞」ができた。
        # 空洞は房水の粘度になり、その外の輪（ρ ≈ 0.6–1.2 mm）にマーカーが溜まって c が 4–5 になった
        # （溜まる仕組みの細部は未確認。要素ごとの正味の発散は小さかった）。体積で殻を決めると、
        # rs 0.3 では 150 µL まで overpack が注入量の 26.5 µL（18%）から 1.2 µL（0.8%）になった。
        # 乱数でなく Halton 列で置く（乱数だとセルごとの数がポアソンでばらつき、それだけで overpack が出る）
        # 殻は球対称に置くので、殻は薄くなければならない（呼ぶ側で dt を小球の表面の速さで刻む。下の emit）。
        nonlocal carry, injected
        vol = Q * dt + carry
        k = int(vol // vm)
        carry = vol - k * vm
        injected += k * vm
        if k == 0:
            return np.zeros((0, 2))
        uu = halton.random(k)
        rho = (rs ** 3 + uu[:, 0] * (3 * k * vm / (4 * math.pi))) ** (1 / 3)
        ct = 2 * uu[:, 1] - 1
        st = np.sqrt(1 - ct ** 2)
        return np.column_stack([rho * st, zs + rho * ct])

    def rk2(X, h, vel, vX=None):
        # 中点法で 1 歩。壁を越えたら戻す（出口の近くで外に出たものは流出扱い。外では速度 0 なので留まる）
        if vX is None:
            vX, _ = vel(X)
        v2, _ = vel(X + 0.5 * h * vX)
        Xn = X + h * v2
        en, _ = m.locate(Xn)
        back = (en < 0) & ~((Xn[:, 0] > (Ao - 0.3) * MM) & (Xn[:, 1] < (a.zout + 0.3) * MM))
        Xn[back] = X[back]
        return Xn

    def emit(dts, vel):
        # dts の間に出るマーカー。小球の表面の速さ Us で cfl を満たす細かい刻み hs ごとに薄い殻を置き、
        # 置いたものは残りの細かい刻みで動かす。2026-11-28：dts（95 パーセンタイルで決まる）のまま
        # 1 回で置くと、殻が厚く（rs 0.2 で外径 0.5 mm）なり、実際は赤道側に多く流れるのに球対称に置くため
        # 分率の抜けた筋（psi：赤道の外）や壁際の抜け（p2）ができて育った（rs 0.2、150 µL で overpack
        # 3.8%（psi）、5.6–5.8%（p2））。こう刻むと 0.8%（p2）。
        ns = 2 ** int(min(a.maxlev, max(0, math.ceil(math.log2(max(Us * dts / (a.cfl * a.lc_src * MM), 1.0))))))
        hs = dts / ns
        X = np.zeros((0, 2))
        for _ in range(ns):
            if len(X):
                X = rk2(X, hs, vel)
            X = np.vstack([X, inject(hs)])
        return X

    # ---- 時間進行 ----
    ur = np.zeros(m.n2); uz = np.zeros(m.n2); p = np.zeros(m.n1)
    t = 0.0
    out_times = sorted(a.out_times)
    rows = []
    gam = np.zeros(m.rq.shape)
    picard_log = []
    cap_cols = rc <= a.rcap * MM
    while t < t_total - 1e-9:
        injecting = t < a.tend - 1e-9
        bcn = bc if injecting else bc_rest
        cg = grid_c()
        for _ in range(a.nsmooth):  # 粘度の境界をなだらかにする（P2 の速度が境界で発散を持つのを抑える）
            cg = smooth_grid(cg)
        cq = c_at_quad(cg)
        rhs = m.body_force_rhs(-drho_g * cq) if drho_g != 0 else None
        # ストークス（粘度はずり速度に依存するのでピカール反復）
        mu = mu_of(cq, gam)
        for it in range(15):
            ur, uz, p = m.solve(mu, bcn, rhs, slip)
            gam = m.strain_rate(ur, uz)
            mu_new = mu_of(cq, gam)
            change = np.max(np.abs(np.log(mu_new / mu)))
            mu = np.exp(0.5 * np.log(mu) + 0.5 * np.log(mu_new))
            if change < 0.03:
                break
        picard_log.append((t, it + 1, float(change)))
        # マーカーを動かす速度：P2 の速度（既定）か、流れ関数から作った発散のない速度（--advect psi）。
        # マーカーの偏りの原因は注入の殻の置き方だった（inject と emit を参照）。それを直すと、どちらでも
        # 150 µL まで overpack は注入量の 1% 前後（2026-11-28）。
        psi = m.streamfunction(ur, uz) if a.advect == "psi" else None
        vel = (lambda X: m.velocity_psi_at(X, psi)) if a.advect == "psi" else (lambda X: m.velocity_at(X, ur, uz))
        # マーカーを動かす（この間は速度場を固定）
        # 刻み：全体の刻み dts は速度/要素寸法の a.pct パーセンタイルで決め、それより速いマーカーは
        # 2^L 回に刻んで進める（どのマーカーも 1 回に進む距離 ≤ cfl × 要素寸法）。
        # 2026-11-28：細かく刻まなくても（--maxlev 0）overpack はほぼ同じだった。偏りの主因は刻みでなく
        # 注入の殻（inject、emit）。安全のため残している（計算時間は 1 割ほど増える）。
        # 解き直しの間隔。重力なし・注入中は従来どおり a.dt（注入の流れは準定常で、マーカーは下で細かく刻む）。
        # 重力があると、初めに小さな OVD の塊が房水の中を速く沈む（ストークス流で数 cm/s）ので、
        # 重力で動く速さ u_g の 99 パーセンタイルで u_g·dt ≤ cfl_solve·hgrid に抑える。
        # 注入中の u_g は同じ粘度で重力だけ（小球の流出 0）を解いて求める（ストークスは右辺に線形）。
        if injecting:
            dt_solve = min(a.dt, a.tend - t)
        else:
            dt_solve = min(a.dt_max, t_total - t)
        if drho_g != 0 and len(P):
            if injecting:
                ugr, ugz, _ = m.solve(mu, bc_rest, rhs, slip)
                vg, _ = m.velocity_at(P, ugr, ugz)
            else:
                vg, _ = vel(P)
            u99 = float(np.percentile(np.linalg.norm(vg, axis=1), 99))
            dt_g = max(a.dt_min, a.cfl_solve * hg / max(u99, 1e-30))
            dt_solve = min(dt_solve, dt_g)
        elif not injecting and len(P):
            u99 = float(np.percentile(np.linalg.norm(vel(P)[0], axis=1), 99))
            dt_solve = min(dt_solve, max(a.dt_min, a.cfl_solve * hg / max(u99, 1e-30)))
        tt = 0.0
        while tt < dt_solve - 1e-12:
            if len(P):
                v, e = vel(P)
                ratio = np.linalg.norm(v, axis=1) / h_el[np.maximum(e, 0)]
                dts = min(dt_solve - tt, a.cfl / max(np.percentile(ratio, a.pct), 1e-9))
                lev = np.ceil(np.log2(np.maximum(ratio * dts / a.cfl, 1.0))).astype(int)
                lev = np.minimum(lev, a.maxlev)
                Pn = P.copy()
                for L in np.unique(lev):
                    idx = np.nonzero(lev == L)[0]
                    nsub = 2 ** int(L)
                    h = dts / nsub
                    X = P[idx]
                    for s in range(nsub):
                        X = rk2(X, h, vel, v[idx] if s == 0 else None)
                    Pn[idx] = X
            else:  # 最初の 1 歩：小球の表面の速さで刻む
                dts = min(dt_solve - tt, a.cfl * a.lc_src * MM / Us)
                Pn = P
            if injecting:
                Pn = np.vstack([Pn, emit(dts, vel)])
            en, _ = m.locate(Pn)
            gone = en < 0
            exited += gone.sum() * vm
            P = Pn[~gone]
            tt += dts
        t += dt_solve

        # ---- 指標 ----
        c_raw = grid_c()
        cs = smooth_grid(c_raw)
        ovd = cs >= 0.5
        vol_in = float(np.sum(c_raw * cellvol))
        over = float(np.sum(np.maximum(c_raw - 1, 0) * cellvol * valid))
        # 正面から見た面積：どこかの深さで OVD がある r の帯の面積の和
        col = ovd.any(axis=1)
        proj_area = float(np.sum(2 * math.pi * rc[col] * hg) / MM ** 2)
        r_proj = float(rc[col].max() / MM + 0.5 * a.hgrid) if col.any() else 0.0
        r_mark = float(np.percentile(P[:, 0], 99.5) / MM) if len(P) else 0.0
        # 前嚢中央（r ≤ rcap）：一番下の格子の行が OVD の割合（面積重み）と、底から続く OVD の層の厚さ
        aw = rc[cap_cols]
        cover = float(np.sum(aw * ovd[cap_cols, 0]) / np.sum(aw))
        ext = np.concatenate([ovd[cap_cols], np.zeros((int(cap_cols.sum()), 1), bool)], axis=1)
        thick = np.argmin(ext, axis=1) * a.hgrid
        thick_mean = float(np.sum(aw * thick) / np.sum(aw))
        p_src = float(np.mean(p[src_nodes[src_nodes < m.n1]]) / 133.322)
        row = dict(t=round(t, 4), t_after_s=round(max(0.0, t - a.tend), 4), dt_solve=dt_solve, injected_uL=injected * 1e9, in_domain_uL=vol_in * 1e9, exited_uL=exited * 1e9,
                   overpack_uL=over * 1e9, mass_err_uL=(vol_in - (injected - exited)) * 1e9,
                   c_max=float(c_raw[valid].max()), n_markers=len(P), r_proj_mm=r_proj, r_marker995_mm=r_mark,
                   proj_area_mm2=proj_area, capsule_cover=cover, capsule_layer_mm=thick_mean,
                   p_source_mmHg=p_src, picard_iters=picard_log[-1][1], elapsed_s=round(time.time() - t0, 1))
        rows.append(row)
        if len(rows) % 25 == 0:  # 途中経過（長い計算を途中で読めるように metrics.csv も書く）
            print(f"t {t:.3f} dt {dt_solve:.3g} area {proj_area:.1f} over {over * 1e9:.2f} it {it + 1} "
                  f"el {time.time() - t0:.0f}s", flush=True)
            write_metrics(a.out, rows)
        due =[ot for ot in out_times if t >= ot - 1e-6]  # 出力時刻を過ぎた最初の時刻で出す（dt の倍数でなくてよい）
        out_times = [ot for ot in out_times if ot not in due]
        if due or t >= t_total - 1e-9:
            print(json.dumps(row, ensure_ascii=False), flush=True)
            tag = f"{t:.2f}"
            np.savez_compressed(os.path.join(a.out, f"snap_{tag}.npz"), P=P, cs=cs, c_raw=c_raw, cellvol=cellvol,
                                redges=redges, zedges=zedges, ur=ur, uz=uz, p=p, p1=m.p1, tri=m.tri)
            fig, ax = plt.subplots(figsize=(8, 3.4))
            pcm = ax.pcolormesh(redges / MM, zedges / MM, np.where(cellvol > 0, cs, np.nan).T,
                                cmap="viridis", vmin=0, vmax=1, shading="flat")
            if len(P):
                s = rng.choice(len(P), min(len(P), 4000), replace=False)
                ax.plot(P[s, 0] / MM, P[s, 1] / MM, ",", color="w", alpha=0.3)
            ax.axvline(r_proj, color="r", lw=0.8, ls="--")
            ax.set_aspect("equal"); ax.set_xlim(0, a.A + 0.2); ax.set_ylim(0, a.H + 0.1)
            ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)")
            ax.set_title(f"{a.ovd}  t = {t:.1f} s (+{max(0.0, t - a.tend):.0f} s after)  injected {injected * 1e9:.0f} uL  frontal area {proj_area:.0f} mm2")
            fig.colorbar(pcm, ax=ax, shrink=0.8, label="OVD fraction")
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"snap_{tag}.png"), dpi=130); plt.close(fig)

    write_metrics(a.out, rows)
    json.dump(dict(args=vars(a), mesh_cells=len(m.tri), chamber_volume_uL=chamber_volume(a.A, a.H),
                   final=rows[-1], picard=picard_log[-5:]),
              open(os.path.join(a.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(f"完了 {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
