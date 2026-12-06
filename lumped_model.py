"""前房 OVD 充填の 2 区画集中定数モデル（概算）。

問い：前嚢を抑えるのに、前房を OVD で全置換する必要はあるか。
単位：体積 µL、圧 mmHg（ゲージ圧）、時間 s。モデルと仮定は README.md。

実行（cat\\tools\\ovd_simulation で）:
    python lumped_model.py
出力：output\\ に図 3 枚と summary.json
"""
import json
import math
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Meiryo"

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
MMHG = 133.322  # Pa

# ---------------- パラメータ（出典・根拠は README.md） ----------------
P0 = 24.4                       # 術前眼圧（Handzel T1 全体）
E_FRIED = 0.0215                # Friedenwald の眼球剛性係数（log10 / µL）
K = math.log(10) * E_FRIED      # 自然対数に直した係数 / µL
PHI = 0.10                      # 眼球のコンプライアンスのうち角膜が担う割合（仮定）
C_D_LIST = [0.2, 0.5, 1.0, 2.0, math.inf]  # 水晶体・虹彩隔膜のコンプライアンス µL/mmHg（仮定・掃引）
C_D_REF = 0.5                   # 時間経過の計算に使う値（仮定）
R_DOME = 4.5                    # 前嚢の動くドームの半径 mm（仮定）
A_DOME = math.pi * R_DOME ** 2  # mm²
V_AC = 196.0                    # 前房容積 µL（Watanabe）
MU_WATER = 0.75e-3              # 房水・BSS の粘度 Pa·s（33℃前後）
CROSS = {                       # η0 Pa·s, λ s, n（Watanabe の Cross モデル）
    "凝集型": (200.0, 3.0, 0.883),
    "分散型": (83.5, 0.14, 0.875),
}
PORTS = {  # 漏れ口：幅 w、トンネル長 L は仮定。眼圧は Handzel の実測
    "26G 針（サイドポート）": dict(w=0.9, L=1.0, p_t2=78.6, p_t3=22.1),
    "Utrata 鑷子（主創口）": dict(w=2.5, L=1.75, p_t2=76.5, p_t3=9.4),
}
T_CCC = 30.0                    # CCC の所要時間 s（仮定。Handzel に記載なし）
V_RESID = [0, 10, 20, 40, 60]   # 漏れ口とつながった房水の量 µL
Q_INJ = [11.0, 20.0]            # OVD の注入速度 µL/s（Watanabe：0.1 mL を 9 秒・5 秒）
R_LENS_CURV = 10.0              # 水晶体前面の曲率半径 mm（仮定）
CAPSULE_E, CAPSULE_NU = 1.5e6, 0.47   # 前嚢のヤング率 Pa・ポアソン比（Reyes Lua）
CAPSULE_T_UM = [12, 20]         # 前嚢の厚さ µm（Han 11.7、Krag 20）
FLAP_L_MM = [1, 2]              # フラップの長さ mm（仮定）


# ---------------- 静的：前房の内容量 → 圧と隔膜の位置 ----------------
def solve_static(W, cd, phi=PHI):
    """前房の内容量の増分 W (µL) から (P_a, P_p, x) を返す。

    x は隔膜の前方への移動体積 µL（正 = 前房が浅くなる）。
    角膜：前房の容積 = (phi/K) ln(P_a/P0)、強膜：後方の容積 = ((1-phi)/K) ln(P_p/P0)。
    後方の中身（硝子体・水晶体）は非圧縮なので、強膜の伸びは -x。
    隔膜：x = cd (P_p - P_a)。cd = inf なら P_a = P_p で Friedenwald に一致する。
    """
    if math.isinf(cd):
        pa = P0 * math.exp(K * W)
        return pa, pa, -(1 - phi) / K * math.log(pa / P0)
    lo, hi = _x_of_pa(500.0, cd, phi), _x_of_pa(1e-3, cd, phi)
    x = brentq(lambda x: _W_of_x(x, cd, phi) - W, lo, hi)
    return _pa_of_x(x, cd, phi), _pp_of_x(x, phi), x


def _pp_of_x(x, phi=PHI):
    return P0 * math.exp(-K * x / (1 - phi))


def _pa_of_x(x, cd, phi=PHI):
    return _pp_of_x(x, phi) - x / cd


def _x_of_pa(pa, cd, phi=PHI):
    """P_a は x について単調減少"""
    return brentq(lambda x: _pa_of_x(x, cd, phi) - pa, -400.0, 400.0)


def _W_of_x(x, cd, phi=PHI):
    return (phi / K) * math.log(_pa_of_x(x, cd, phi) / P0) - x


def W_of_pa(pa, cd, phi=PHI):
    """前房圧 pa にするのに要る前房の内容量の増分 µL"""
    if math.isinf(cd):
        return math.log(pa / P0) / K
    return _W_of_x(_x_of_pa(pa, cd, phi), cd, phi)


def dome_depth(x):
    """隔膜の移動体積 x → 前嚢中央の後退量 mm（正 = 後ろへ押されている）。放物面ドームを仮定"""
    return -2.0 * x / A_DOME


class StaticTable:
    """W → P_a, x を補間で引く（時間積分を速くするため）。

    P_a 0.5–300 mmHg の範囲。0.5 mmHg で頭打ちにするので、出力の 0.5 mmHg は「大気圧まで落ちた」と読む。
    """

    def __init__(self, cd):
        pas = np.geomspace(0.5, 300.0, 3000)
        if math.isinf(cd):
            self.W = np.log(pas / P0) / K
            self.x = -(1 - PHI) / K * np.log(pas / P0)
        else:
            xs = np.array([_x_of_pa(p, cd) for p in pas])
            self.W = np.array([_W_of_x(x, cd) for x in xs])
            self.x = xs
        self.pa = pas

    def pa_at(self, W):
        return float(np.interp(W, self.W, self.pa))

    def x_at(self, W):
        return float(np.interp(W, self.W, self.x))


# ---------------- 漏れ：スリット内の一般化ニュートン流体 ----------------
class Fluid:
    """スリット流の流量に要る F(τw) = ∫0^τw τ γ̇(τ) dτ を表にしておく。

    Cross モデルに η∞ = 水の粘度を足す（Watanabe の式は η∞ なし。高ずり速度で η → 0 になるのを防ぐ）。
    """

    def __init__(self, name, cross=None):
        self.name = name
        g = np.logspace(-8, 10, 6000)
        if cross is None:
            eta = np.full_like(g, MU_WATER)
        else:
            eta0, lam, n = cross
            eta = MU_WATER + (eta0 - MU_WATER) / (1.0 + (lam * g) ** n)
        tau = eta * g
        integ = tau * g
        F = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(tau))])
        F += tau[0] ** 3 / (3.0 * eta[0])
        self.eta0 = eta[0]
        self.logtau, self.logF, self.logg = np.log(tau), np.log(F), np.log(g)
        self.g, self.eta = g, eta

    def F(self, tw):
        if tw <= 0:
            return 0.0
        lt = math.log(tw)
        if lt < self.logtau[0]:
            return tw ** 3 / (3.0 * self.eta0)
        return math.exp(np.interp(lt, self.logtau, self.logF))

    def wall_shear_rate(self, tw):
        return math.exp(np.interp(math.log(tw), self.logtau, self.logg))


def leak_flow(dp_mmhg, h_um, port, fluid):
    """高さ h、幅 w、長さ L のスリットを通る流量 µL/s"""
    if dp_mmhg <= 0:
        return 0.0
    b = h_um * 1e-6 / 2.0
    L = port["L"] * 1e-3
    w = port["w"] * 1e-3
    tw = dp_mmhg * MMHG * b / L
    q = 2.0 * (b / tw) ** 2 * fluid.F(tw)  # m²/s
    return w * q * 1e9


def run_leak(table, port, h_um, ovd, w_start, v_resid, t_end, water):
    """CCC 中の漏れ。最初の v_resid µL は房水、その後は OVD が漏れ口にある"""

    def rhs(t, y):
        W, leaked = y
        fluid = water if leaked < v_resid else ovd
        q = leak_flow(table.pa_at(W), h_um, port, fluid)
        return [-q, q]

    ev = lambda t, y: y[1] - v_resid
    ev.terminal = False
    sol = solve_ivp(rhs, (0.0, t_end), [w_start, 0.0], method="LSODA",
                    events=ev if v_resid > 0 else None,
                    max_step=0.05, rtol=1e-7, atol=1e-9, dense_output=True)
    t_pocket = float(sol.t_events[0][0]) if (v_resid > 0 and len(sol.t_events[0])) else None
    return sol, t_pocket


def calibrate_h(table, port, ovd, water):
    """OVD だけが漏れるとして、T_CCC 秒で Handzel の T2 → T3 になる隙間 h µm"""
    w2 = W_of_pa(port["p_t2"], table.cd)

    def final_pa(log_h):
        sol, _ = run_leak(table, port, math.exp(log_h), ovd, w2, 0.0, T_CCC, water)
        return table.pa_at(sol.y[0, -1]) - port["p_t3"]

    return math.exp(brentq(final_pa, math.log(1.0), math.log(2000.0), xtol=1e-6))


# ---------------- 実行 ----------------
def main():
    os.makedirs(OUT, exist_ok=True)
    water = Fluid("房水")
    ovds = {k: Fluid(k, v) for k, v in CROSS.items()}
    summary = {"params": dict(P0=P0, E_FRIED=E_FRIED, PHI=PHI, C_D_REF=C_D_REF, R_DOME=R_DOME,
                              T_CCC=T_CCC, MU_WATER=MU_WATER)}

    # 1) 静的：内容量と圧・前嚢の位置。Handzel の T2/T3 に要る体積
    print("== 1. 静的（中身の種類によらない） ==")
    rows = []
    for cd in C_D_LIST:
        row = {"C_d": "inf" if math.isinf(cd) else cd}
        for name, port in PORTS.items():
            w2, w3 = W_of_pa(port["p_t2"], cd), W_of_pa(port["p_t3"], cd)
            d2 = dome_depth(solve_static(w2, cd)[2])
            d3 = dome_depth(solve_static(w3, cd)[2])
            row[name] = dict(W_T2=w2, W_T3=w3, leaked=w2 - w3, depth_T2_mm=d2, depth_T3_mm=d3)
        rows.append(row)
        r = row["26G 針（サイドポート）"]; u = row["Utrata 鑷子（主創口）"]
        print(f"C_d={row['C_d']!s:>4}: 過充填 {r['W_T2']:5.1f} µL で 78.6 mmHg、前嚢 {r['depth_T2_mm']:+.2f} mm | "
              f"CCC 中の流出 26G {r['leaked']:5.1f} µL（終了時 {r['depth_T3_mm']:+.2f} mm）、"
              f"Utrata {u['leaked']:5.1f} µL（終了時 {u['depth_T3_mm']:+.2f} mm）")
    summary["static"] = rows

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    Ws = np.linspace(-20, 40, 241)
    for cd in C_D_LIST:
        res = [solve_static(w, cd) for w in Ws]
        lab = "∞" if math.isinf(cd) else f"{cd}"
        ax[0].plot(Ws, [r[0] for r in res], label=f"C_d = {lab}")
        ax[1].plot(Ws, [dome_depth(r[2]) for r in res], label=f"C_d = {lab}")
    for p, ls in [(77.6, "--"), (P0, ":"), (16.4, "-.")]:
        ax[0].axhline(p, color="gray", ls=ls, lw=0.8)
    ax[0].set_ylim(0, 160)
    ax[0].set(xlabel="前房の内容量の増分 W (µL)", ylabel="前房圧 P_a (mmHg)",
              title="内容量と前房圧（破線 T2 77.6、点線 T1、一点鎖線 T3）")
    ax[1].axhline(0, color="gray", lw=0.8)
    ax[1].set(xlabel="前房の内容量の増分 W (µL)", ylabel="前嚢中央の後退量 (mm)",
              title="内容量と前嚢の位置（正 = 後ろへ押されている）")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_static.png"), dpi=150); plt.close(fig)

    # 2) 漏れ口の隙間を較正し、房水と OVD の漏れやすさを比べる
    print("\n== 2. 漏れ口の較正（凝集型 OVD だけが漏れるとして T2→T3 を再現） ==")
    table = StaticTable(C_D_REF); table.cd = C_D_REF
    calib = {}
    for name, port in PORTS.items():
        h = calibrate_h(table, port, ovds["凝集型"], water)
        dp = 50.0
        qw = leak_flow(dp, h, port, water)
        qc = leak_flow(dp, h, port, ovds["凝集型"])
        qd = leak_flow(dp, h, port, ovds["分散型"])
        tw = dp * MMHG * (h * 1e-6 / 2) / (port["L"] * 1e-3)
        w2 = W_of_pa(port["p_t2"], C_D_REF)
        sol_d, _ = run_leak(table, port, h, ovds["分散型"], w2, 0.0, T_CCC, water)
        pa_disp = table.pa_at(sol_d.y[0, -1])
        inj = {f"{q:.0f}µL/s": brentq(lambda p: leak_flow(p, h, port, water) - q, 1e-6, 1e5) for q in Q_INJ}
        calib[name] = dict(h_um=h, Q_water_50=qw, Q_cohesive_50=qc, Q_dispersive_50=qd,
                           ratio_water_cohesive=qw / qc, ratio_disp_cohesive=qd / qc,
                           shear_rate_cohesive_50=ovds["凝集型"].wall_shear_rate(tw),
                           pa_T3_if_dispersive=pa_disp, inj_dp_water=inj)
        print(f"{name}: 隙間 h = {h:.1f} µm | 50 mmHg での流量 房水 {qw:.2f} / 凝集型 {qc:.4f} / 分散型 {qd:.4f} µL/s"
              f"（房水は凝集型の {qw / qc:.0f} 倍、分散型は凝集型の {qd / qc:.1e} 倍）")
        print(f"    凝集型の壁ずり速度 {calib[name]['shear_rate_cohesive_50']:.0f} 1/s | "
              f"同じ隙間で分散型なら T3 = {pa_disp:.1f} mmHg（実測 {port['p_t3']}）| "
              f"房水が漏れ口にあるとき、注入で上がる圧 " +
              ", ".join(f"{k}: {v:.1f} mmHg" for k, v in inj.items()))
    summary["calibration"] = calib

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    port = PORTS["Utrata 鑷子（主創口）"]; h = calib["Utrata 鑷子（主創口）"]["h_um"]
    dps = np.linspace(1, 100, 200)
    for fl, c in [(water, "C0"), (ovds["凝集型"], "C3"), (ovds["分散型"], "C2")]:
        ax.semilogy(dps, [leak_flow(p, h, port, fl) for p in dps], color=c, label=fl.name)
    ax.set(xlabel="前房圧 (mmHg)", ylabel="漏れ流量 (µL/s)",
           title=f"主創口からの漏れ（較正した隙間 h = {h:.0f} µm）")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_leak.png"), dpi=150); plt.close(fig)

    # 3) CCC 中：漏れ口とつながった房水の量を振る
    print("\n== 3. CCC 中の経過（C_d = %.1f、漏れ口とつながった房水 V_r を振る） ==" % C_D_REF)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    dyn = {}
    for j, (name, port) in enumerate(PORTS.items()):
        h = calib[name]["h_um"]
        w2 = W_of_pa(port["p_t2"], C_D_REF)
        dyn[name] = []
        for vr in V_RESID:
            sol, tp = run_leak(table, port, h, ovds["凝集型"], w2, vr, T_CCC, water)
            t = np.linspace(0, T_CCC, 601)
            Wt = sol.sol(t)[0]
            pa = [table.pa_at(w) for w in Wt]
            dd = [dome_depth(table.x_at(w)) for w in Wt]
            fill = 100.0 * (V_AC - vr) / V_AC
            lab = f"V_r = {vr} µL（充填 {fill:.0f}%）"
            ax[0, j].plot(t, pa, label=lab); ax[1, j].plot(t, dd, label=lab)
            rec = dict(V_r=vr, fill_pct=fill, t_pocket_s=tp, pa_end=pa[-1], depth_end_mm=dd[-1],
                       depth_start_mm=dd[0])
            if tp is not None:
                wp = sol.sol(tp)[0]
                rec.update(pa_after_pocket=table.pa_at(wp), depth_after_pocket_mm=dome_depth(table.x_at(wp)))
            dyn[name].append(rec)
            msg = f"  V_r={vr:2d} µL: 終了時 {pa[-1]:5.1f} mmHg・前嚢 {dd[-1]:+.2f} mm"
            if tp is not None:
                msg += (f" | 房水が抜けるまで {tp:.2f} s、その直後 {rec['pa_after_pocket']:5.1f} mmHg・"
                        f"前嚢 {rec['depth_after_pocket_mm']:+.2f} mm")
            print(f"{name}" + msg if vr == 0 else msg)
        ax[0, j].set(title=name, ylabel="前房圧 (mmHg)")
        ax[0, j].axhline(port["p_t3"], color="gray", ls=":", lw=0.8)
        ax[1, j].set(xlabel="CCC 開始からの時間 (s)", ylabel="前嚢中央の後退量 (mm)")
        ax[1, j].axhline(0, color="gray", lw=0.8)
        ax[0, j].legend(fontsize=7); ax[1, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_ccc_dynamics.png"), dpi=150); plt.close(fig)
    summary["dynamics"] = dyn

    # 感度：角膜の割合、CCC の時間
    print("\n== 4. 感度 ==")
    sens = []
    for phi in [0.05, 0.10, 0.20]:
        for cd in [0.5, math.inf]:
            w2 = W_of_pa(77.6, cd, phi)
            d2 = dome_depth(solve_static(w2, cd, phi)[2])
            sens.append(dict(phi=phi, C_d="inf" if math.isinf(cd) else cd, W_T2=w2, depth_T2_mm=d2))
            print(f"phi={phi:.2f} C_d={'inf' if math.isinf(cd) else cd}: 77.6 mmHg に要る過充填 {w2:5.1f} µL、前嚢 {d2:+.2f} mm")
    summary["sensitivity_phi"] = sens

    # 5) フラップの扱いやすさ：前嚢の張力の増分と、フラップの動きの時定数
    print("\n== 5. フラップ：前嚢の張力（球殻 T = ΔP R / 2、R = %.0f mm）と曲げ緩和の時定数 ==" % R_LENS_CURV)
    flap = {"tension": [], "tau": []}
    for pa in [77.6, 22.1, 9.4]:
        for cd in C_D_LIST:  # C_d = ∞ なら P_p = P_a で張力の増分は 0
            _, pp, x = solve_static(W_of_pa(pa, cd), cd)
            dp = pp - pa
            T = dp * MMHG * R_LENS_CURV * 1e-3 / 2  # N/m = mN/mm
            flap["tension"].append(dict(P_a=pa, C_d=cd, dP=dp, T_mN_per_mm=T))
            print(f"P_a={pa:5.1f} C_d={cd}: P_p-P_a={dp:+6.1f} mmHg、張力の増分 {T:+5.1f} mN/mm")
    for t in CAPSULE_T_UM:
        D = CAPSULE_E * (t * 1e-6) ** 3 / (12 * (1 - CAPSULE_NU ** 2))
        for L in FLAP_L_MM:
            for name, eta in [("房水", MU_WATER), ("OVD 10 Pa·s", 10.0), ("OVD 100 Pa·s", 100.0)]:
                tau = eta * (L * 1e-3) ** 3 / D
                flap["tau"].append(dict(t_um=t, L_mm=L, fluid=name, tau_s=tau))
                print(f"厚さ {t} µm・長さ {L} mm・{name}: τ = {tau:.3g} s")
    summary["flap"] = flap

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("\n出力:", OUT)


if __name__ == "__main__":
    main()
