#!/usr/bin/env python3
"""stokes_axi.py の検算。厳密解のある 2 つの流れで、速度と圧力の誤差を見る。

1. 円管のポアズイユ流：入口に放物線の速度、出口は応力 0。圧力損失 = 8μLQ/(πR⁴)。
2. 球からの湧き出し：内球の表面から一様に流し出し、外球は応力 0。
   厳密解 u = Q/(4πρ²)（半径方向）、p = −μQ/(πR_o³)（一定）。u_r/r の項まで検算できる。
格子を 2 段階に細かくして、誤差が下がることも見る。
2026-11-28 追加（重力の検算）：
3. 静水圧：閉じた容器に一様な体積力・安定な 2 層 → 流れが起きない（hydrostatic）。
4. 粘性球の沈降（Hadamard–Rybczynski）：同心の球の容器 3 通りから容器の補正を外挿（hr_test、引数 hr）。
5. 平板上の粘性重力流（Huppert 1982）：run_axi.py を回す（huppert_test、引数 huppert <出力フォルダ>。約 50 分）。
6. 滑り壁：円錐の中の湧き出し（slip_cone）。
    python3 test_stokes_axi.py [hr] [huppert <出力フォルダ>]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stokes_axi import Mesh, read_msh22

MU = 2.0


def gmsh_mesh(geo):
    d = tempfile.mkdtemp()
    g = os.path.join(d, "m.geo")
    m = os.path.join(d, "m.msh")
    open(g, "w").write(geo)
    subprocess.run(["gmsh", g, "-2", "-format", "msh22", "-o", m], check=True, capture_output=True)
    return Mesh(*read_msh22(m))


def dir_bc(mesh, name, fr, fz):
    nodes = mesh.boundary_nodes(name)
    x = mesh.p2[nodes]
    d = {}
    for k, nd in enumerate(nodes):
        if fr is not None:
            d[int(nd)] = fr(x[k])
        if fz is not None:
            d[int(mesh.n2 + nd)] = fz(x[k])
    return d


def poiseuille(lc):
    R, L, U = 1.0, 4.0, 1.0
    geo = f"""
Point(1) = {{0,0,0,{lc}}}; Point(2) = {{{R},0,0,{lc}}}; Point(3) = {{{R},{L},0,{lc}}}; Point(4) = {{0,{L},0,{lc}}};
Line(1) = {{1,2}}; Line(2) = {{2,3}}; Line(3) = {{3,4}}; Line(4) = {{4,1}};
Curve Loop(1) = {{1,2,3,4}}; Plane Surface(1) = {{1}};
Physical Curve("inlet") = {{1}}; Physical Curve("wall") = {{2}}; Physical Curve("outlet") = {{3}};
Physical Curve("axis") = {{4}}; Physical Surface("fluid") = {{1}};
"""
    m = gmsh_mesh(geo)
    bc = {}
    bc.update(dir_bc(m, "axis", lambda x: 0.0, None))
    bc.update(dir_bc(m, "wall", lambda x: 0.0, lambda x: 0.0))
    bc.update(dir_bc(m, "inlet", lambda x: 0.0, lambda x: 2 * U * (1 - x[0] ** 2 / R ** 2)))
    ur, uz, p = m.solve(np.full(m.rq.shape, MU), bc)
    Q = np.pi * R ** 2 * U
    dp_exact = 8 * MU * L * Q / (np.pi * R ** 4)
    # 入口の圧力（頂点の平均）と出口の圧力
    inl = np.unique(m.edges_named["inlet"].ravel())
    out = np.unique(m.edges_named["outlet"].ravel())
    dp = p[inl].mean() - p[out].mean()
    # 中ほどの速度分布
    mid = np.abs(m.p2[:, 1] - L / 2) < 1e-9
    uz_ex = 2 * U * (1 - m.p2[mid, 0] ** 2 / R ** 2)
    err_u = np.max(np.abs(uz[mid] - uz_ex)) / (2 * U) if mid.any() else float("nan")
    return dict(cells=len(m.tri), dp=dp, dp_exact=dp_exact, dp_err=dp / dp_exact - 1, max_ur=np.abs(ur).max(),
                uz_mid_err=err_u)


def source(lc):
    rs, Ro, Q = 0.2, 2.0, 1.0
    Us = Q / (4 * np.pi * rs ** 2)
    geo = f"""
Point(1) = {{0,0,0,{lc}}};
Point(2) = {{0,{-rs},0,{lc / 4}}}; Point(3) = {{{rs},0,0,{lc / 4}}}; Point(4) = {{0,{rs},0,{lc / 4}}};
Point(5) = {{0,{Ro},0,{lc}}}; Point(6) = {{{Ro},0,0,{lc}}}; Point(7) = {{0,{-Ro},0,{lc}}};
Line(1) = {{7,2}}; Circle(2) = {{2,1,3}}; Circle(3) = {{3,1,4}}; Line(4) = {{4,5}};
Circle(5) = {{5,1,6}}; Circle(6) = {{6,1,7}};
Curve Loop(1) = {{1,2,3,4,5,6}};
Plane Surface(1) = {{1}};
Physical Curve("axis") = {{1,4}}; Physical Curve("inlet") = {{2,3}}; Physical Curve("outlet") = {{5,6}};
Physical Surface("fluid") = {{1}};
"""
    m = gmsh_mesh(geo)
    bc = {}
    bc.update(dir_bc(m, "axis", lambda x: 0.0, None))
    bc.update(dir_bc(m, "inlet", lambda x: Us * x[0] / np.hypot(*x), lambda x: Us * x[1] / np.hypot(*x)))
    ur, uz, p = m.solve(np.full(m.rq.shape, MU), bc)
    rho = np.hypot(m.p2[:, 0], m.p2[:, 1])
    ex = Q / (4 * np.pi * rho ** 2)
    ux_r = ex * m.p2[:, 0] / rho
    ux_z = ex * m.p2[:, 1] / rho
    sel = rho > 2 * rs
    err = np.sqrt(np.sum((ur[sel] - ux_r[sel]) ** 2 + (uz[sel] - ux_z[sel]) ** 2) / np.sum(ux_r[sel] ** 2 + ux_z[sel] ** 2))
    p_exact = -MU * Q / (np.pi * Ro ** 3)
    # 流れ関数から作り直した速度の誤差（積分点ではなく任意の点で）
    psi = m.psi_ = m.streamfunction(ur, uz)
    rng = np.random.default_rng(0)
    th = rng.uniform(0.05, np.pi - 0.05, 2000); rr_ = rng.uniform(2 * rs, 0.9 * Ro, 2000)
    pts = np.column_stack([rr_ * np.sin(th), rr_ * np.cos(th)])
    vpsi, _ = m.velocity_psi_at(pts, psi)
    ex_p = (Q / (4 * np.pi * rr_ ** 2))[:, None] * pts / rr_[:, None]
    psi_err = np.sqrt(np.sum((vpsi - ex_p) ** 2) / np.sum(ex_p ** 2))
    # 流量の保存：半径 1 の球を通る流量
    return dict(cells=len(m.tri), u_rel_L2=err, p_mean=float(np.mean(p)), p_exact=p_exact,
                p_spread=float(np.std(p) / abs(p_exact)), u_psi_rel_L2=float(psi_err))


def slip_cone(lc):
    """6. 滑り壁（solve の slip）の検算：円錐（半頂角 60°）の中の湧き出し。内球 ρ = 0.2 から一様に流し出し、
    円錐の壁は滑り壁、外球 ρ = 2 は応力 0。厳密解は半径方向の u = Us·rs²/ρ²（ずり応力 0 なので滑り壁を満たす）、
    p = −4μ Us rs²/Ro³（一定）。壁が (r, z) の軸に斜めなので、法線の扱いも確かめられる。"""
    rs, Ro, th = 0.2, 2.0, np.pi / 3
    Us = 1.0
    s, c = np.sin(th), np.cos(th)
    geo = f"""
Point(1) = {{0,0,0,{lc}}};
Point(2) = {{0,{rs},0,{lc / 4}}}; Point(3) = {{{rs * s},{rs * c},0,{lc / 4}}};
Point(4) = {{0,{Ro},0,{lc}}}; Point(5) = {{{Ro * s},{Ro * c},0,{lc}}};
Line(1) = {{2,4}}; Circle(2) = {{4,1,5}}; Line(3) = {{5,3}}; Circle(4) = {{3,1,2}};
Curve Loop(1) = {{1,2,3,4}}; Plane Surface(1) = {{1}};
Physical Curve("axis") = {{1}}; Physical Curve("outlet") = {{2}}; Physical Curve("wall") = {{3}};
Physical Curve("inlet") = {{4}}; Physical Surface("fluid") = {{1}};
"""
    m = gmsh_mesh(geo)
    bc = {}
    bc.update(dir_bc(m, "axis", lambda x: 0.0, None))
    bc.update(dir_bc(m, "inlet", lambda x: Us * x[0] / np.hypot(*x), lambda x: Us * x[1] / np.hypot(*x)))
    inl = set(m.boundary_nodes("inlet").tolist())
    slip = {int(nd): (c, -s) for nd in m.boundary_nodes("wall") if int(nd) not in inl}  # 外向きの法線
    ur, uz, p = m.solve(np.full(m.rq.shape, MU), bc, slip=slip)
    rho = np.hypot(m.p2[:, 0], m.p2[:, 1])
    ex = Us * rs ** 2 / rho ** 2
    sel = rho > 2 * rs
    err = np.sqrt(np.sum((ur[sel] - ex[sel] * m.p2[sel, 0] / rho[sel]) ** 2 + (uz[sel] - ex[sel] * m.p2[sel, 1] / rho[sel]) ** 2)
                  / np.sum(ex[sel] ** 2))
    wn = np.array(list(slip.keys()))
    un = np.abs(ur[wn] * c - uz[wn] * s).max() / Us
    p_ex = -4 * MU * Us * rs ** 2 / Ro ** 3
    return dict(cells=len(m.tri), u_rel_L2=float(err), wall_un_max=float(un), p_mean=float(np.mean(p)), p_exact=p_ex)


def _pin_pressure(m):
    """閉じた容器では圧力が定数だけ決まらないので、P1 の 1 節点で p = 0 に固定する"""
    k = int(np.argmin(np.hypot(m.p1[:, 0], m.p1[:, 1])))
    return {2 * m.n2 + k: 0.0}, k


def hydrostatic(lc):
    """3. 閉じた円筒（半径 1、高さ 2、壁はすべて滑りなし）に体積力。流れは起きないはず。
    (a) 一様な f_z = −1：p = −z + 定数。
    (b) 安定な 2 層（z < 1 だけ f_z = −1。層の境 z = 1 は格子の線）：p は z = 1 で折れる区分線形で P1 で表せる。
    どちらも離散解の速度は丸め誤差の大きさ（f L²/μ = 4/MU に対して 1e-10 以下）になるはず。"""
    geo = f"""
Point(1) = {{0,0,0,{lc}}}; Point(2) = {{1,0,0,{lc}}}; Point(3) = {{1,1,0,{lc}}}; Point(4) = {{1,2,0,{lc}}};
Point(5) = {{0,2,0,{lc}}}; Point(6) = {{0,1,0,{lc}}};
Line(1) = {{1,2}}; Line(2) = {{2,3}}; Line(3) = {{3,4}}; Line(4) = {{4,5}}; Line(5) = {{5,6}}; Line(6) = {{6,1}};
Line(7) = {{3,6}};
Curve Loop(1) = {{1,2,7,6}}; Plane Surface(1) = {{1}};
Curve Loop(2) = {{-7,3,4,5}}; Plane Surface(2) = {{2}};
Physical Curve("wall") = {{1,2,3,4}}; Physical Curve("axis") = {{5,6}}; Physical Surface("fluid") = {{1,2}};
"""
    m = gmsh_mesh(geo)
    bc = {}
    bc.update(dir_bc(m, "axis", lambda x: 0.0, None))
    bc.update(dir_bc(m, "wall", lambda x: 0.0, lambda x: 0.0))
    pin, k = _pin_pressure(m)
    bc.update(pin)
    out = {}
    zc = m.p1[m.tri].mean(axis=1)[:, 1]  # 要素の重心の z
    for name, fz in (("uniform", np.full(m.rq.shape, -1.0)),
                     ("two_layer", np.where(zc[:, None] < 1.0, -1.0, 0.0) * np.ones(m.rq.shape))):
        ur, uz, p = m.solve(np.full(m.rq.shape, MU), bc, m.body_force_rhs(fz))
        z = m.p1[:, 1]
        p_ex = -z if name == "uniform" else -np.minimum(z, 1.0)
        p_ex = p_ex - p_ex[k]
        out[name] = dict(u_max_rel=float(max(np.abs(ur).max(), np.abs(uz).max()) / (4 / MU)),
                         p_err_max=float(np.abs(p - p_ex).max()))
    return dict(cells=len(m.tri), **out)


def hr_sphere(lam, b, lc_in=0.06):
    """4. 粘性の球（半径 a = 1、粘度 λ·MU）が外の流体（粘度 MU）の中を沈む（Δρ g = 1）。
    外の容器は同心の球（半径 b、滑りなし）。球の中だけ f_z = −1。球の境は格子の線。
    沈む速さ U = 球の中の u_z の体積平均（滴の重心の速さ）。"""
    a = 1.0
    lc_far = b / 15
    geo = f"""
Point(1) = {{0,0,0,{lc_in}}};
Point(2) = {{0,{-a},0,{lc_in}}}; Point(3) = {{{a},0,0,{lc_in}}}; Point(4) = {{0,{a},0,{lc_in}}};
Point(5) = {{0,{-b},0,{lc_far}}}; Point(6) = {{{b},0,0,{lc_far}}}; Point(7) = {{0,{b},0,{lc_far}}};
Circle(1) = {{2,1,3}}; Circle(2) = {{3,1,4}}; Line(3) = {{4,2}};
Line(4) = {{5,2}}; Line(5) = {{4,7}}; Circle(6) = {{7,1,6}}; Circle(7) = {{6,1,5}};
Curve Loop(1) = {{1,2,3}}; Plane Surface(1) = {{1}};
Curve Loop(2) = {{4,1,2,5,6,7}}; Plane Surface(2) = {{2}};
Field[1] = Distance; Field[1].CurvesList = {{1,2}}; Field[1].Sampling = 300;
Field[2] = Threshold; Field[2].InField = 1; Field[2].SizeMin = {lc_in}; Field[2].SizeMax = {lc_far};
Field[2].DistMin = 0.3; Field[2].DistMax = {b / 2};
Background Field = 2; Mesh.MeshSizeExtendFromBoundary = 0;
Physical Curve("axis") = {{3,4,5}}; Physical Curve("wall") = {{6,7}}; Physical Surface("fluid") = {{1,2}};
"""
    m = gmsh_mesh(geo)
    bc = {}
    bc.update(dir_bc(m, "axis", lambda x: 0.0, None))
    bc.update(dir_bc(m, "wall", lambda x: 0.0, lambda x: 0.0))
    pin, _ = _pin_pressure(m)
    bc.update(pin)
    cen = m.p1[m.tri].mean(axis=1)
    inside = np.hypot(cen[:, 0], cen[:, 1]) < a
    mu = np.where(inside[:, None], lam * MU, MU) * np.ones(m.rq.shape)
    fz = np.where(inside[:, None], -1.0, 0.0) * np.ones(m.rq.shape)
    ur, uz, p = m.solve(mu, bc, m.body_force_rhs(fz))
    Uq = np.einsum("qi,ei->eq", m.N, uz[m.conn])
    wv = m.wq * m.rq * inside[:, None]
    U = -float(np.sum(wv * Uq) / np.sum(wv))
    vol = 2 * np.pi * float(np.sum(wv))
    return dict(cells=len(m.tri), U=U, vol_err=vol / (4 / 3 * np.pi) - 1)


def hr_exact(lam):
    return (2 / 3) / MU * (1 + lam) / (2 + 3 * lam)


def williams_factor(k):
    """剛体球が同心の球の容器の中心で沈むときの速さ / 無限の流体中の速さ（Happel & Brenner）"""
    return (1 - 9 / 4 * k + 5 / 2 * k ** 3 - 9 / 4 * k ** 5 + k ** 6) / (1 - k ** 5)


def hr_test():
    res = {}
    for lam in (1.0, 10.0, 1e4):
        bs = (10.0, 20.0, 40.0)
        Us = [hr_sphere(lam, b)["U"] for b in bs]
        k = 1 / np.array(bs)
        # U(k) = U0 + c1 k + c3 k³（剛体球の厳密な壁補正に k² の項はない）を 3 点で解いて k → 0 に外挿
        Amat = np.column_stack([np.ones(3), k, k ** 3])
        U0 = float(np.linalg.solve(Amat, np.array(Us))[0])
        ex = hr_exact(lam)
        r = dict(U_b10=Us[0], U_b20=Us[1], U_b40=Us[2], U_extrap=U0, U_HR=ex, extrap_err=U0 / ex - 1)
        if lam >= 1e3:  # 剛体に近い：壁補正の厳密式とも比べる
            r["vs_williams_b10_b20_b40"] = [Us[i] / (ex * williams_factor(k[i])) - 1 for i in range(3)]
        res[lam] = r
    return res


def huppert_test(outdir):
    """5. 平板上の定体積の軸対称粘性重力流（Huppert 1982）：r_N = 0.894 (g'V³/(3ν))^{1/8} t^{1/8}。
    run_axi.py を、ニュートン流体（--ovd newton、η 83.5）・広く深い前房（A 12、H 6）・重力 100 倍で回す
    （ニュートン流体のストークス流では時間が重力に反比例するので、時間を縮めるだけ）。
    注入した 80 µL が底に沈んで薄く広がった後（t ≥ 20 s）の r_proj⁸ を t に直線で合わせ、
    傾きを Huppert の 0.894⁸ G g Δρ V³/(3η) と比べる（仮想原点の分は切片に入る）。外の流体（房水）の粘度は 1e5 分の 1。"""
    import csv
    S = os.path.dirname(os.path.abspath(__file__))
    G, V, Q = 100.0, 80.0, 80.0
    cmd = [sys.executable, os.path.join(S, "run_axi.py"), outdir, "--ovd", "newton", "--A", "12", "--H", "6",
           "--zs", "1.0", "--Q", str(Q), "--tend", str(V / Q), "--trest", "200", "--gravity", str(G),
           "--hgrid", "0.05", "--nmark", "1e6", "--out_times", "10", "50", "100", "201"]
    if not os.path.exists(os.path.join(outdir, "summary.json")):
        subprocess.run(cmd, check=True)
    rows = list(csv.DictReader(open(os.path.join(outdir, "metrics.csv"))))
    t = np.array([float(r["t"]) for r in rows]); rN = np.array([float(r["r_proj_mm"]) for r in rows]) * 1e-3
    sel = t >= 20
    slope, icpt = np.polyfit(t[sel], rN[sel] ** 8, 1)
    K = 0.894 ** 8 * G * 9.81 * 40 * (V * 1e-9) ** 3 / (3 * 83.5)
    lg = np.polyfit(np.log(t[sel]), np.log(rN[sel]), 1)[0]  # 仮想原点を無視した見かけの指数（1/8 に近づくはず）
    r_h = (K * t) ** 0.125 * 1e3
    return dict(slope_ratio=float(slope / K), t0_virtual_s=float(-icpt / slope), loglog_exponent=float(lg),
                r_sim_mm_at={int(x): float(np.interp(x, t, rN * 1e3)) for x in (20, 50, 100, 200)},
                r_huppert_mm_at={int(x): float(np.interp(x, t, r_h)) for x in (20, 50, 100, 200)})


if __name__ == "__main__":
    for lc in (0.2, 0.1):
        print("ポアズイユ", lc, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in poiseuille(lc).items()})
    for lc in (0.2, 0.1):
        print("湧き出し", lc, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in source(lc).items()})
    for lc in (0.2, 0.1):
        print("静水圧（体積力で流れが起きない）", lc, hydrostatic(lc))
    for lc in (0.2, 0.1):
        print("滑り壁（円錐の中の湧き出し）", lc, slip_cone(lc))
    if "hr" in sys.argv[1:]:
        for lam, r in hr_test().items():
            print("粘性球の沈降（Hadamard–Rybczynski）λ =", lam, r)
    if "huppert" in sys.argv[1:]:
        print("Huppert の粘性重力流", huppert_test(sys.argv[sys.argv.index("huppert") + 1]))
