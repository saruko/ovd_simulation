"""Suzuki 2026（閉塞解除のサージ）と静的モデルの食い違いを、時間遅れとほかの説明で調べる。

静的モデルは validate_lumped.py の S2（Holmén 2001 の 5 点で較正、β = g(1−φ)/K ≈ 0.39 mm）をそのまま使い、
係数は動かさない。各説明は自由なパラメータを 1 つだけ持つ。

  lag-rect / lag-tri / lag-exp : 1 次遅れ dy/dt = (y_static(P_a(t)) − y)/τ。圧の波形は矩形・三角・指数回復の 3 通り
  RC-rect / RC-tri / RC-exp     : 同じ遅れを物理の形（体積流 = 圧差 / R）で書いたもの。眼球のコンプライアンスが
                                 1/P に比例するので τ は圧で変わる（30 mmHg での τ を τ30 として報告）
  (a) frame                     : 遅れなし。カメラのコマ間隔 Δt で最大変位を取りこぼす（位相は一様）
  (b) sensor                    : 遅れなし。前房圧の実際の低下 = α × 表示された低下
  (c1) beta                     : 遅れなし。β を Suzuki 専用に置き直す（係数の縮小）
  (c2) hyperbolic               : 遅れなし。高い圧で硬くなる曲線 ΔACD = −γ(1/P_min − 1/P_base)

判定の手順（2 点＝Table 1 の機械ごとの平均）：
  (i) UVCS でパラメータを決めて CAS を予測、(ii) CAS で決めて UVCS を予測、
  (iii) 両方の実測の平均 ± 2 SE に同時に入るパラメータの区間。
補助（18 点＝設定ごとの平均、Fig 2B–4 の数値ラベル）：同じ (i)(ii) と、全点で 1 つに合わせたときの残差。

実行（リポジトリ直下で）:
    $env:PYTHONIOENCODING='utf-8'
    python validate_dynamic.py
出力：tools\\ovd_simulation\\output\\fig6_dynamic.png・validation_dynamic.md（手書き）・validation_dynamic.json
"""
import csv
import io
import json
import math
import os
import sys
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_lumped as vl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
OUT = os.path.join(HERE, "output")
SRC = "Suzuki2026 JCRS 52:393 PMC12998764"
DT = 0.0005          # s
EXP_K = 3.0          # 指数回復：持続 T で基準の 95%（e^-3）に戻るとする。T/EXP_K が回復の時定数
MACH = ["UVCS", "CAS"]


# ---------------- 静的モデル（S2 をそのまま） ----------------
def static_s2():
    d = vl.load_data()
    obs = vl.porcine_obs(d)
    with redirect_stdout(io.StringIO()):
        schemes = vl.run_schemes(obs)
    s2 = schemes[1]
    return d, obs, s2


def make_ystatic(cd, g):
    """y_static(p_i, p_a)：ΔACD（mm、負 = 浅くなる）。validate_lumped.predict と同じ"""
    def f(p_i, p_a):
        return vl.predict(dict(p_i=p_i, p_a=p_a), cd, g)
    return f


# ---------------- データ ----------------
def load_suzuki():
    rows = list(csv.DictReader(open(os.path.join(HERE, "validation_dynamic_data.csv"), encoding="utf-8")))
    tab = {(r["group"], r["quantity"]): float(r["mean"]) for r in rows if r["source"] == SRC}
    sd = {(r["group"], r["quantity"]): (float(r["sd"]) if r["sd"] else None) for r in rows if r["source"] == SRC}
    return tab, sd


def build_points(d, tab, sd):
    """2 点（Table 1）と 18 点（設定ごと）。y は ΔACD mm（負）"""
    two = {}
    for m in MACH:
        drop = d[("Suzuki2026", m, "IOP_baseline_minus_min")][0]
        rate = d[("Suzuki2026", m, "IOP_reduction_rate")][0] / 100
        dacd, s, n = d[("Suzuki2026", m, "ACD_change")]
        T = d[("Suzuki2026", m, "surge_duration")][0]
        pb = drop / rate
        two[m] = dict(id=f"{m} (Table 1)", mach=m, pb=pb, pm=pb - drop, T=T, y=-dacd, se=s / math.sqrt(n))
    pts = []
    for m in MACH:
        acd0 = tab[(m, "ACD_before_surge")]
        off = tab[(m, "baseline_minus_setpoint_abs")]
        se = two[m]["se"]
        for s_ in [40, 30, 20]:
            for v_ in [550, 600, 650]:
                g = f"{m} IOP{s_} vac{v_}"
                r = tab[(g, "IOP_reduction_rate")] / 100
                pb = s_ + off
                pts.append(dict(id=g, mach=m, setp=s_, vac=v_, pb=pb, pm=pb * (1 - r), T=tab[(g, "surge_duration")],
                                y=-tab[(g, "ACD_change_ratio")] / 100 * acd0, se=se, ratio_pct=tab[(g, "ACD_change_ratio")]))
    return two, pts


# ---------------- 圧の波形 ----------------
def waveform(kind, pb, pm, T, t):
    if kind == "rect":
        return np.where(t < T, pm, pb)
    if kind == "tri":
        return np.where(t < T, pm + (pb - pm) * t / T, pb)
    if kind == "exp":
        return pb - (pb - pm) * np.exp(-EXP_K * t / T)
    raise ValueError(kind)


# ---------------- 各モデルの予測（パラメータの格子に対して） ----------------
TAU_GRID = np.geomspace(0.005, 5.0, 300)       # s
DT_GRID = np.geomspace(0.002, 2.0, 300)        # s（コマ間隔）
ALPHA_GRID = np.linspace(0.05, 1.5, 300)
BETA_GRID = np.linspace(0.02, 0.8, 300)        # mm
GAMMA_GRID = np.linspace(0.1, 15.0, 300)       # mm·mmHg


def ys_curve(ys, pb, pm):
    """y_static を P の格子で前計算して補間関数にする（brentq を時間刻みごとに呼ばない）"""
    pg = np.linspace(pm, pb, 400)
    yg = np.array([ys(pb, p) for p in pg])
    return lambda p: np.interp(p, pg, yg)


def lag_peak(ys, p, kind):
    """1 次遅れ：各 τ での y の最小値（最大の浅くなり）"""
    t_end = p["T"] + 6 * TAU_GRID.max() if kind != "exp" else 6 * TAU_GRID.max()
    t_end = min(t_end, p["T"] + 8.0)
    t = np.arange(0.0, t_end, DT)
    f = ys_curve(ys, p["pb"], p["pm"])
    yin = f(waveform(kind, p["pb"], p["pm"], p["T"], t + DT / 2))
    a = 1.0 - np.exp(-DT / TAU_GRID)
    y = np.zeros_like(TAU_GRID)
    ymin = np.zeros_like(TAU_GRID)
    for u in yin:
        y += (u - y) * a
        np.minimum(ymin, y, out=ymin)
    return ymin


def rc_peak(beta, p, kind):
    """RC 形：dy/dt = −(β/(τ30·30))(P_i e^{y/β} − P_a(t))。C_d = ∞ の極限（S2 の C_d = 1000 と同じ）"""
    t = np.arange(0.0, p["T"] + 4.0, DT / 2)
    pa = waveform(kind, p["pb"], p["pm"], p["T"], t)
    k = beta / (TAU_GRID * 30.0)
    y = np.zeros_like(TAU_GRID)
    ymin = np.zeros_like(TAU_GRID)
    h = DT / 2
    for P in pa:
        # 半陰的（線形化した陰解法）：安定のため
        e = p["pb"] * np.exp(y / beta)
        fval = -k * (e - P)
        dfdy = -k * e / beta
        y = y + h * fval / (1 - h * dfdy)
        np.minimum(ymin, y, out=ymin)
    return ymin


def frame_peak(ys, p, kind):
    """遅れなしの応答をコマ間隔 Δt・一様な位相で撮ったときの、取れる最大変位の期待値"""
    t = np.arange(0.0, p["T"] + 2.0, DT / 2)
    f = ys_curve(ys, p["pb"], p["pm"])
    yt = f(waveform(kind, p["pb"], p["pm"], p["T"], t))
    out = []
    for dt_f in DT_GRID:
        nph = 40
        vals = []
        for ph in (np.arange(nph) + 0.5) / nph * dt_f:
            ts = np.arange(ph, t[-1], dt_f)
            if ts.size == 0:
                vals.append(0.0)
                continue
            vals.append(min(0.0, np.interp(ts, t, yt).min()))
        out.append(np.mean(vals))
    return np.array(out)


def predictions(ys, beta, p):
    """各モデル：パラメータ格子 → 予測 y（負）"""
    pr = {}
    for kind in ["rect", "tri", "exp"]:
        pr[f"lag-{kind}"] = (TAU_GRID, lag_peak(ys, p, kind))
    for kind in ["rect", "tri", "exp"]:
        pr[f"RC-{kind}"] = (TAU_GRID, rc_peak(beta, p, kind))
    pr["(a) frame-tri"] = (DT_GRID, frame_peak(ys, p, "tri"))
    pr["(a) frame-exp"] = (DT_GRID, frame_peak(ys, p, "exp"))
    pr["(b) sensor"] = (ALPHA_GRID, np.array([ys(p["pb"], p["pb"] - a * (p["pb"] - p["pm"])) for a in ALPHA_GRID]))
    pr["(c1) beta"] = (BETA_GRID, BETA_GRID * math.log(p["pm"] / p["pb"]))
    pr["(c2) hyperbolic"] = (GAMMA_GRID, -GAMMA_GRID * (1 / p["pm"] - 1 / p["pb"]))
    return pr


PARAM = {"lag": ("tau (s)", True), "RC-": ("tau30 (s)", True), "(a)": ("frame interval (s)", True),
         "(b)": ("alpha", False), "(c1": ("beta (mm)", False), "(c2": ("gamma (mm*mmHg)", False)}


def pinfo(name):
    for k, v in PARAM.items():
        if name.startswith(k):
            return v
    raise KeyError(name)


def solve_param(grid, pred, target):
    """pred(grid) = target となるパラメータ（格子の線形補間。単調でない・届かないときは None）"""
    diff = pred - target
    idx = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    if idx.size == 0:
        return None
    i = idx[0]
    w = diff[i] / (diff[i] - diff[i + 1])
    return float(grid[i] + w * (grid[i + 1] - grid[i]))


def interval(grid, pred, y, se):
    ok = np.abs(pred - y) <= 2 * se
    if not ok.any():
        return None
    g = grid[ok]
    return [float(g.min()), float(g.max())]


def at(grid, pred, v):
    return float(np.interp(v, grid, pred)) if grid[0] < grid[-1] else None


def two_point(prs, two):
    res = {}
    for name in prs["UVCS"]:
        grid, pu = prs["UVCS"][name]
        _, pc = prs["CAS"][name]
        u, c = two["UVCS"], two["CAS"]
        r = dict(param=pinfo(name)[0])
        pu_fit = solve_param(grid, pu, u["y"])
        pc_fit = solve_param(grid, pc, c["y"])
        r["fit_on_UVCS"] = pu_fit
        r["pred_CAS"] = at(grid, pc, pu_fit) if pu_fit is not None else None
        r["z_CAS"] = (r["pred_CAS"] - c["y"]) / c["se"] if r["pred_CAS"] is not None else None
        r["fit_on_CAS"] = pc_fit
        r["pred_UVCS"] = at(grid, pu, pc_fit) if pc_fit is not None else None
        r["z_UVCS"] = (r["pred_UVCS"] - u["y"]) / u["se"] if r["pred_UVCS"] is not None else None
        iu = interval(grid, pu, u["y"], u["se"])
        ic = interval(grid, pc, c["y"], c["se"])
        r["interval_UVCS_2SE"] = iu
        r["interval_CAS_2SE"] = ic
        r["common_interval"] = ([max(iu[0], ic[0]), min(iu[1], ic[1])]
                                if iu and ic and max(iu[0], ic[0]) <= min(iu[1], ic[1]) else None)
        res[name] = r
    return res


def multi_point(prs_pts, pts):
    """18 点：UVCS 9 点で決めて CAS 9 点を予測、逆、全 18 点で 1 つに合わせる。SE は Table 1 の SD/√10（仮定）"""
    res = {}
    names = list(prs_pts[0].keys())
    y = np.array([p["y"] for p in pts])
    se = np.array([p["se"] for p in pts])
    isu = np.array([p["mach"] == "UVCS" for p in pts])
    for name in names:
        grid = prs_pts[0][name][0]
        P = np.array([pr[name][1] for pr in prs_pts])        # (18, ngrid)
        chi = ((P - y[:, None]) / se[:, None]) ** 2
        r = dict(param=pinfo(name)[0])
        for lab, cal, val in [("UVCS->CAS", isu, ~isu), ("CAS->UVCS", ~isu, isu), ("all", np.ones(18, bool), np.ones(18, bool))]:
            k = int(np.argmin(chi[cal].sum(0)))
            edge = k in (0, len(grid) - 1)
            r[lab] = dict(param=float(grid[k]), at_grid_edge=edge, chi2_cal=float(chi[cal, k].sum()),
                          chi2_pred=float(chi[val, k].sum()) if lab != "all" else None,
                          mean_z_pred=float(((P[val, k] - y[val]) / se[val]).mean()),
                          pred=P[:, k].tolist())
        # 全点で合わせたときの残差を設定眼圧ごとに
        k = int(np.argmin(chi.sum(0)))
        resid = (P[:, k] - y)
        r["all"]["resid_by_setpoint"] = {m: {s: float(np.mean([resid[i] for i, p in enumerate(pts) if p["mach"] == m and p["setp"] == s]))
                                             for s in [40, 30, 20]} for m in MACH}
        res[name] = r
    return res


# ---------------- 図 ----------------
def make_figure(two, pts, tp, mp, prs_two, ys):
    fig, ax = plt.subplots(2, 2, figsize=(14, 10.5))
    col = {"rect": "C0", "tri": "C1", "exp": "C2"}
    sty = {"UVCS": "o", "CAS": "s"}
    scol = {40: "#4c72b0", 30: "#dd8452", 20: "#55a868"}

    # A：静的予測に対する到達率と持続
    a = ax[0, 0]
    for p in pts:
        st = ys(p["pb"], p["pm"])
        a.plot(p["T"], p["y"] / st, sty[p["mach"]], color=scol[p["setp"]], mfc="white", ms=6, mew=1.3)
    for m in MACH:
        p = two[m]
        st = ys(p["pb"], p["pm"])
        a.errorbar(p["T"], p["y"] / st, yerr=2 * p["se"] / abs(st), fmt=sty[m], color="k", ms=8, capsize=3, zorder=5)
    Ts = np.linspace(0.05, 1.3, 60)
    for kind in ["rect", "tri", "exp"]:
        tau = mp[f"lag-{kind}"]["all"]["param"]
        frac = []
        for T in Ts:
            q = dict(pb=32.0, pm=32.0 * (1 - 0.72), T=T)
            pr = lag_peak(ys, q, kind)
            frac.append(np.interp(tau, TAU_GRID, pr) / ys(q["pb"], q["pm"]))
        a.plot(Ts, frac, "-", color=col[kind], lw=1.4, label=f"1st-order lag, {kind} IOP waveform, tau={tau:.2f} s (fit to 18)")
    a.axhline(1, color="gray", lw=0.6, ls=":")
    for s_, c_ in scol.items():
        a.plot([], [], "o", color=c_, mfc="white", label=f"setting {s_} mmHg (circle UVCS, square CAS)")
    a.plot([], [], "ks", label="Table 1 mean +/- 2 SE")
    a.set(xlabel="surge duration T (s): IOP back to baseline", ylabel="observed / static-model ACD change",
          xlim=(0, 1.3), ylim=(0, 1.1),
          title="A  Suzuki 2026: fraction of the static (Holmen-calibrated) ACD change\nreached during the surge (curves at 72% IOP drop)")
    a.legend(fontsize=7, loc="lower right")

    # B：2 点の手順 (iii) の区間（τ の系だけ）
    a = ax[0, 1]
    names = ["lag-rect", "lag-tri", "lag-exp", "RC-rect", "RC-tri", "RC-exp", "(a) frame-tri", "(a) frame-exp"]
    for i, nm in enumerate(names):
        r = tp[nm]
        for j, (key, c_) in enumerate([("interval_UVCS_2SE", "C0"), ("interval_CAS_2SE", "C3")]):
            iv = r[key]
            if iv:
                a.plot(iv, [-i + 0.12 - 0.24 * j] * 2, "-", color=c_, lw=5, solid_capstyle="butt")
        if r["common_interval"]:
            a.plot(r["common_interval"], [-i] * 2, "-", color="k", lw=2)
    a.plot([], [], "-", color="C0", lw=5, label="consistent with UVCS")
    a.plot([], [], "-", color="C3", lw=5, label="consistent with CAS")
    a.plot([], [], "-", color="k", lw=2, label="common to both")
    a.axvline(1 / 25, color="gray", ls="--", lw=0.8)
    a.text(1 / 25 * 1.05, -len(names) + 0.6, "1/25 s (video frame)", fontsize=7.5, color="gray")
    a.set_xscale("log")
    a.set_yticks([-i for i in range(len(names))], names)
    a.set(xlabel="time constant (s)  [RC: value at 30 mmHg; (a): camera frame interval]", xlim=(0.004, 3),
          title="B  Two-point test (Table 1): parameter values\nconsistent with each machine (mean +/- 2 SE)")
    a.legend(fontsize=7.5, loc="lower right")

    # C：18 点の交差予測（UVCS で決めて CAS を予測）
    a = ax[1, 0]
    show = ["lag-rect", "lag-tri", "lag-exp", "(a) frame-tri", "(b) sensor", "(c1) beta", "(c2) hyperbolic"]
    mk = ["o", "^", "v", "x", "D", "s", "P"]
    lim = [-0.75, 0.0]
    a.plot(lim, lim, "k:", lw=0.8)
    for nm, m_ in zip(show, mk):
        r = mp[nm]["UVCS->CAS"]
        xs_ = [p["y"] for p in pts]
        a.plot(xs_[9:], r["pred"][9:], m_, ms=6, mfc="none", label=f"{nm}: chi2(CAS, 9 pts) = {r['chi2_pred']:.0f}")
    a.set(xlim=lim, ylim=lim, xlabel="observed ACD change, CAS settings (mm)", ylabel="predicted (parameter fixed on UVCS 9 settings)",
          title="C  Cross-prediction on 18 settings: fit on UVCS, predict CAS")
    a.legend(fontsize=7, loc="upper left")

    # D：全 18 点で合わせたときの残差（設定眼圧ごと）
    a = ax[1, 1]
    show2 = ["lag-rect", "lag-tri", "lag-exp", "RC-tri", "(c1) beta", "(c2) hyperbolic"]
    w = 0.13
    for j, nm in enumerate(show2):
        rb = mp[nm]["all"]["resid_by_setpoint"]
        xs_ = []
        vs = []
        for i, (m, s_) in enumerate([(m, s_) for m in MACH for s_ in [40, 30, 20]]):
            xs_.append(i + (j - 2.5) * w)
            vs.append(rb[m][s_])
        a.bar(xs_, vs, w, label=f"{nm} (chi2 all 18 = {mp[nm]['all']['chi2_cal']:.0f})")
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(range(6), [f"{m}\n{s_} mmHg" for m in MACH for s_ in [40, 30, 20]])
    a.set(ylabel="predicted - observed ACD change (mm), mean of 3 vacuum settings",
          title="D  Residuals by IOP setting after one common fit to all 18 settings\n(negative = model predicts too much shallowing)")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_dynamic.png"), dpi=150)
    plt.close(fig)


def main():
    global EXP_K
    os.makedirs(OUT, exist_ok=True)
    d, obs, s2 = static_s2()
    cd, g = s2["C_d"], s2["g_mm_per_uL"]
    beta = g * (1 - vl.PHI) / vl.K_PIG
    ys = make_ystatic(cd, g)
    tab, sd = load_suzuki()
    two, pts = build_points(d, tab, sd)
    res = dict(static=dict(scheme="S2", C_d=cd, g=g, beta_mm=beta, phi=vl.PHI, K=vl.K_PIG), dt=DT, exp_recovery_k=EXP_K)

    # 静的予測の再現（validation.json の S2 と同じはず）
    st2 = {m: ys(two[m]["pb"], two[m]["pm"]) for m in MACH}
    s2pts = {p["id"]: p["pred"] for p in s2["points"]}
    res["two_points"] = {m: dict(two[m], static=st2[m], ratio=two[m]["y"] / st2[m], static_S2_validation=s2pts[f"SU_{m}"]) for m in MACH}
    print("2 点（Table 1）:")
    for m in MACH:
        p = two[m]
        print(f"  {m}: P {p['pb']:.1f}->{p['pm']:.1f} mmHg, T {p['T']} s, 実測 {p['y']:+.3f}±{p['se']:.3f}, 静的 {st2[m]:+.3f}"
              f"（validate_lumped S2 {s2pts['SU_' + m]:+.3f}）, 比 {p['y'] / st2[m]:.2f}")
    obs_ratio = two["CAS"]["y"] / two["UVCS"]["y"]
    se_lr = math.hypot(two["CAS"]["se"] / two["CAS"]["y"], two["UVCS"]["se"] / two["UVCS"]["y"])
    stat_ratio = st2["CAS"] / st2["UVCS"]
    res["scale_free_ratio"] = dict(obs_CAS_over_UVCS=obs_ratio, se_log=se_lr, static_log_model=stat_ratio,
                                   z_log=math.log(obs_ratio / stat_ratio) / se_lr)
    print(f"尺度によらない比 CAS/UVCS：実測 {obs_ratio:.2f}（log の SE {se_lr:.3f}）、静的（β によらない）{stat_ratio:.2f}、"
          f"z {res['scale_free_ratio']['z_log']:.1f}")

    # 予測の格子
    prs_two = {m: predictions(ys, beta, two[m]) for m in MACH}
    tp = two_point(prs_two, two)
    res["two_point_tests"] = tp
    print("\n== 2 点の手順 ==")
    for nm, r in tp.items():
        f = lambda v: "—" if v is None else f"{v:.3g}"
        civ = lambda v: "なし" if v is None else f"{v[0]:.3g}–{v[1]:.3g}"
        print(f"  {nm:16s} [{r['param']}] UVCS で {f(r['fit_on_UVCS'])} → CAS 予測 {f(r['pred_CAS'])} (z {f(r['z_CAS'])}) | "
              f"CAS で {f(r['fit_on_CAS'])} → UVCS 予測 {f(r['pred_UVCS'])} (z {f(r['z_UVCS'])}) | "
              f"区間 UVCS {civ(r['interval_UVCS_2SE'])}, CAS {civ(r['interval_CAS_2SE'])}, 共通 {civ(r['common_interval'])}")

    # 指数回復の仮定（95% で戻る）の感度：90%（k = ln 10）
    sens = {}
    for k in [math.log(10), math.log(20), math.log(100)]:
        EXP_K = k
        pr = {m: {"lag-exp": (TAU_GRID, lag_peak(ys, two[m], "exp"))} for m in MACH}
        r = two_point(pr, two)["lag-exp"]
        sens[f"recovery to {100 * (1 - math.exp(-k)):.0f}% at T"] = dict(fit_UVCS=r["fit_on_UVCS"], fit_CAS=r["fit_on_CAS"],
                                                                         common=r["common_interval"])
    EXP_K = 3.0
    res["sens_exp_recovery"] = sens
    print("  指数回復の定義の感度:", {k: {kk: (None if vv is None else np.round(vv, 3).tolist()) for kk, vv in v.items()} for k, v in sens.items()})

    # 18 点
    prs_pts = [predictions(ys, beta, p) for p in pts]
    mp = multi_point(prs_pts, pts)
    res["points18"] = [dict(p, static=ys(p["pb"], p["pm"])) for p in pts]
    res["multi_point_tests"] = {k: {kk: ({x: y for x, y in vv.items() if x != "pred"} if isinstance(vv, dict) else vv)
                                    for kk, vv in v.items()} for k, v in mp.items()}
    print("\n== 18 点（SE は Table 1 の SD/√10、設定間の相関は無視） ==")
    for nm, r in mp.items():
        a, b, c = r["UVCS->CAS"], r["CAS->UVCS"], r["all"]
        print(f"  {nm:16s} UVCS→CAS: {a['param']:.3g}{'*' if a['at_grid_edge'] else ''} χ²cal {a['chi2_cal']:.1f} χ²pred {a['chi2_pred']:.1f} 平均z {a['mean_z_pred']:+.1f} | "
              f"CAS→UVCS: {b['param']:.3g}{'*' if b['at_grid_edge'] else ''} χ²pred {b['chi2_pred']:.1f} 平均z {b['mean_z_pred']:+.1f} | "
              f"全 18: {c['param']:.3g} χ² {c['chi2_cal']:.1f}  残差(設定 40/30/20) UVCS "
              + "/".join(f"{c['resid_by_setpoint']['UVCS'][s]:+.3f}" for s in [40, 30, 20]) + " CAS "
              + "/".join(f"{c['resid_by_setpoint']['CAS'][s]:+.3f}" for s in [40, 30, 20]))

    # 18 点の観測の到達率（静的予測に対する比）
    print("\n設定ごとの到達率（実測 / 静的）:")
    for p in pts:
        st = ys(p["pb"], p["pm"])
        print(f"  {p['id']:20s} T {p['T']:.2f}  低下 {100 * (1 - p['pm'] / p['pb']):.1f}%  実測 {p['y']:+.3f}  静的 {st:+.3f}  比 {p['y'] / st:.2f}")

    # (a) 実際のビデオのコマ間隔（30・60 fps）での取りこぼし（遅れなし）
    fr = {}
    for m in MACH:
        for kind in ["tri", "exp"]:
            grid, pr = prs_two[m][f"(a) frame-{kind}"]
            st = st2[m]
            fr[f"{m} {kind}"] = {f"{fps} fps": float(np.interp(1 / fps, grid, pr) / st) for fps in [25, 30, 60]}
    res["frame_capture_fraction"] = fr
    print("\n(a) 遅れなしの応答を通常のビデオで撮ったときの到達率:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in fr.items()})

    with open(os.path.join(OUT, "validation_dynamic.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    make_figure(two, pts, tp, mp, prs_two, ys)
    print("\n出力:", OUT)


if __name__ == "__main__":
    main()
