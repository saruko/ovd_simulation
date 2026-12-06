#!/usr/bin/env python3
"""2 次元断面（創口と前房の中心を通る断面）の OpenFOAM ケースを作る（段階 1：計算の仕組みの確認用）。

WSL の python3 で実行する（numpy だけ使う）:
    python3 make_case2d.py ~/ovd_cfd/c2d_test --ovd discovisc --fill 0.5 --tinj 9 --gap 0.05
その後 run2d.sh でメッシュを作って interFoam を回す。

形（mm、y が前方。仰臥位なので重力は −y）:
- 底：虹彩・水晶体前面の面 y = 0、隅角は x = ±5.5。|x| ≤ 3.5 を前嚢（capsule）とする。
- 角膜後面：(±5.5, 0) と頂点 (0, 3) を通る円弧（半径 6.54 mm）。前房深度 3 mm、隅角間 11 mm。
- 創口：左の角膜（x = −5.0 の点）から針の軸に沿って外へ伸びるトンネル。幅は針の外径 0.40 mm ＋ 上下の隙間 gap。
- 針：外径 0.40 mm の板。トンネルを通って先端 (tip_x, tip_y) まで。先端の面から OVD を注入する（内腔は解かない）。
2 次元では針が板になり前房を上下に仕切るので、創口へのつながりの結論には使わない（README 参照）。
"""
import argparse
import math
import os

import numpy as np

# Cross モデル：nu = nuInf + (nu0 - nuInf)/(1 + (m*sr)^n)。粘度（Pa·s）と密度から動粘度に直す
OVDS = {
    "discovisc": dict(eta0=282.6, lam=1.56, n=0.919, rho=1040.0, src="Watanabe 2019 Fig.2b の数値化（fit_rheology.py）"),
    "cohesive": dict(eta0=200.0, lam=3.0, n=0.883, rho=1010.0, src="Watanabe 2025（1% HA SEIKAGAKU）"),
    "dispersive": dict(eta0=83.5, lam=0.14, n=0.875, rho=1040.0, src="Watanabe 2025（シェルガン）"),
}
MU_WATER = 0.75e-3
RHO_WATER = 1000.0

A, H = 5.5, 3.0                      # 隅角の半幅、前房深度 mm
R = (A * A + H * H) / (2 * H)        # 角膜後面の半径 6.54 mm
C = np.array([0.0, H - R])           # 円の中心
CAPSULE = 3.5                        # 前嚢とみなす半幅 mm
ENTRY_X = -5.0                       # 創口が前房に開く点の x
L_TUNNEL = 1.75                      # トンネル長 mm
R_OUT = 0.20                         # 針の外径の半分 mm
DZ = 0.1                             # 押し出しの厚さ mm（2 次元の奥行き）


def arc_y(x):
    return C[1] + math.sqrt(R * R - x * x)


def circle_line(p, d):
    """p + s d と円の交点の s（0 に近いほう）"""
    f = p - C
    b = 2 * f.dot(d)
    c = f.dot(f) - R * R
    disc = b * b - 4 * c
    s1 = (-b + math.sqrt(disc)) / 2
    s2 = (-b - math.sqrt(disc)) / 2
    return s1 if abs(s1) < abs(s2) else s2


def geometry(tip, gap):
    entry = np.array([ENTRY_X, arc_y(ENTRY_X)])
    e = tip - entry
    s_tip = float(np.linalg.norm(e))
    e = e / s_tip
    nv = np.array([-e[1], e[0]])  # 前方（上）向きの法線
    w = R_OUT + gap
    ap = entry + w * nv + circle_line(entry + w * nv, e) * e   # 上のトンネル壁と角膜の交点
    am = entry - w * nv + circle_line(entry - w * nv, e) * e   # 下のトンネル壁と角膜の交点
    out = entry - L_TUNNEL * e
    return dict(entry=entry, e=e, nv=nv, s_tip=s_tip,
                ap=ap, am=am,
                op=out + w * nv, qp=out + R_OUT * nv,
                qm=out - R_OUT * nv, om=out - w * nv,
                tp=tip + R_OUT * nv, tm=tip - R_OUT * nv)


def write_geo(path, g, lc, lc_fine):
    """gmsh の .geo。境界を反時計回りに 1 周する（流体が左手側）"""
    P = {
        "angL": (-A, 0.0), "capL": (-CAPSULE, 0.0), "capR": (CAPSULE, 0.0), "angR": (A, 0.0),
        "apex": (0.0, H), "ap": tuple(g["ap"]), "op": tuple(g["op"]), "qp": tuple(g["qp"]),
        "tp": tuple(g["tp"]), "tm": tuple(g["tm"]), "qm": tuple(g["qm"]), "om": tuple(g["om"]),
        "am": tuple(g["am"]), "ctr": tuple(C),
    }
    fine = {"ap", "op", "qp", "tp", "tm", "qm", "om", "am"}
    ids = {k: i + 1 for i, k in enumerate(P)}
    L = ["// 自動生成：make_case2d.py", "SetFactory(\"Built-in\");"]
    for k, (x, y) in P.items():
        L.append(f"Point({ids[k]}) = {{{x:.6f}, {y:.6f}, 0, {lc_fine if k in fine else lc}}};")
    curves = []  # (名前, 種類, 点...)
    seq = [
        ("iris", "line", "angL", "capL"), ("capsule", "line", "capL", "capR"), ("iris", "line", "capR", "angR"),
        ("cornea", "circ", "angR", "apex"), ("cornea", "circ", "apex", "ap"),
        ("tunnel", "line", "ap", "op"), ("outlet", "line", "op", "qp"),
        ("cannula", "line", "qp", "tp"), ("inlet", "line", "tp", "tm"), ("cannula", "line", "tm", "qm"),
        ("outlet", "line", "qm", "om"), ("tunnel", "line", "om", "am"), ("cornea", "circ", "am", "angL"),
    ]
    for i, (name, kind, a, b) in enumerate(seq, start=1):
        if kind == "line":
            L.append(f"Line({i}) = {{{ids[a]}, {ids[b]}}};")
        else:
            L.append(f"Circle({i}) = {{{ids[a]}, {ids['ctr']}, {ids[b]}}};")
        curves.append(name)
    n = len(seq)
    L.append(f"Curve Loop(1) = {{{', '.join(str(i) for i in range(1, n + 1))}}};")
    L.append("Plane Surface(1) = {1};")
    # 創口・針・先端の近くを細かく
    near = [i for i, nm in enumerate(curves, 1) if nm in ("tunnel", "outlet", "cannula", "inlet")]
    L += [
        "Field[1] = Distance;", f"Field[1].CurvesList = {{{', '.join(map(str, near))}}};", "Field[1].Sampling = 200;",
        "Field[2] = Threshold;", "Field[2].InField = 1;", f"Field[2].SizeMin = {lc_fine};",
        f"Field[2].SizeMax = {lc};", "Field[2].DistMin = 0.05;", "Field[2].DistMax = 1.0;",
        "Background Field = 2;",
        "Mesh.MeshSizeExtendFromBoundary = 0;", "Mesh.Algorithm = 6;",
        f"out[] = Extrude {{0, 0, {DZ}}} {{ Surface{{1}}; Layers{{1}}; Recombine; }};",
        'Physical Surface("front") = {1};', 'Physical Surface("back") = {out[0]};',
        'Physical Volume("fluid") = {out[1]};',
    ]
    groups = {}
    for i, nm in enumerate(curves):
        groups.setdefault(nm, []).append(f"out[{i + 2}]")
    for nm, lst in groups.items():
        L.append(f'Physical Surface("{nm}") = {{{", ".join(lst)}}};')
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def header(cls, obj, loc=None):
    loc_line = f'    location    "{loc}";\n' if loc else ""
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n{loc_line}    object      {obj};\n}}\n\n")


WALLS = ["capsule", "iris", "cornea", "tunnel", "cannula"]


def write_case(case, args, g):
    os.makedirs(os.path.join(case, "0"), exist_ok=True)
    os.makedirs(os.path.join(case, "constant"), exist_ok=True)
    os.makedirs(os.path.join(case, "system"), exist_ok=True)
    o = OVDS[args.ovd]
    # 2 次元の前房の面積（mm²）。注入量は面積の割合 fill で決める
    area = R * R * math.acos((R - H) / R) - (R - H) * math.sqrt(2 * R * H - H * H)
    q = args.fill * area * DZ * 1e-9 / args.tinj   # m³/s（奥行き DZ 分）

    def w(rel, text):
        with open(os.path.join(case, rel), "w") as f:
            f.write(text)

    mu_w = args.muwater
    wall_U = "".join(f"    {p}\n    {{\n        type noSlip;\n    }}\n" for p in WALLS)
    wall_p = "".join(f"    {p}\n    {{\n        type fixedFluxPressure;\n        value uniform 0;\n    }}\n" for p in WALLS)
    wall_a = "".join(f"    {p}\n    {{\n        type zeroGradient;\n    }}\n" for p in WALLS)
    empty = "    \"(front|back)\"\n    {\n        type empty;\n    }\n"
    w("0/U", header("volVectorField", "U") + "dimensions [0 1 -1 0 0 0 0];\ninternalField uniform (0 0 0);\n"
      "boundaryField\n{\n" + wall_U +
      f"    inlet\n    {{\n        type flowRateInletVelocity;\n        volumetricFlowRate constant {q:.6e};\n        value uniform (0 0 0);\n    }}\n"
      "    outlet\n    {\n        type pressureInletOutletVelocity;\n        value uniform (0 0 0);\n    }\n" + empty + "}\n")
    w("0/p_rgh", header("volScalarField", "p_rgh") + "dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\n"
      "boundaryField\n{\n" + wall_p +
      "    inlet\n    {\n        type fixedFluxPressure;\n        value uniform 0;\n    }\n"
      "    outlet\n    {\n        type totalPressure;\n        p0 uniform 0;\n        value uniform 0;\n    }\n" + empty + "}\n")
    w("0/alpha.ovd", header("volScalarField", "alpha.ovd") + "dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\n"
      "boundaryField\n{\n" + wall_a +
      "    inlet\n    {\n        type fixedValue;\n        value uniform 1;\n    }\n"
      "    outlet\n    {\n        type inletOutlet;\n        inletValue uniform 0;\n        value uniform 0;\n    }\n" + empty + "}\n")
    w("constant/g", header("uniformDimensionedVectorField", "g", "constant") +
      f"dimensions [0 1 -2 0 0 0 0];\nvalue (0 {-9.81 * args.gravity:g} 0);\n")
    ovd_model = ("    transportModel CrossPowerLaw;\n    CrossPowerLawCoeffs\n    {\n"
                 f"        nu0    {o['eta0'] / o['rho']:.6e};\n        nuInf  {mu_w / o['rho']:.6e};\n"
                 f"        m      {o['lam']:.6g};\n        n      {o['n']:.6g};\n    }}\n")
    if args.newtonian > 0:  # 切り分け用：OVD を一定粘度にする
        ovd_model = f"    transportModel Newtonian;\n    nu {args.newtonian / o['rho']:.6e};\n"
    w("constant/transportProperties", header("dictionary", "transportProperties", "constant") +
      f"// OVD: {args.ovd}（{o['src']}）\nphases (ovd water);\n\n"
      "ovd\n{\n" + ovd_model + f"    rho {o['rho']:.1f};\n}}\n\n"
      f"// 房水の粘度 {mu_w:g} Pa·s（実際は 0.75e-3。粘度比を下げる数値上の工夫で上げることがある）\n"
      f"water\n{{\n    transportModel Newtonian;\n    nu {mu_w / RHO_WATER:.6e};\n    rho {RHO_WATER:.1f};\n}}\n\n"
      "sigma 0;  // OVD と房水は混ざる液なので表面張力なし\n")
    w("constant/turbulenceProperties", header("dictionary", "turbulenceProperties", "constant") +
      "simulationType laminar;\n")
    # 境界の種類を直す（gmshToFoam は全部 patch にする）
    w("system/changeDictionaryDict", header("dictionary", "changeDictionaryDict") +
      "boundary\n{\n    \"(front|back)\"\n    {\n        type empty;\n        inGroups 1(empty);\n    }\n"
      f"    \"({'|'.join(WALLS)})\"\n    {{\n        type wall;\n        inGroups 1(wall);\n    }}\n}}\n")
    funcs = f"""functions
{{
    ovdVolume
    {{
        type volFieldValue; libs (fieldFunctionObjects);
        fields (alpha.ovd); operation volIntegrate; regionType all;
        writeControl timeStep; writeInterval 20; writeFields false;
    }}
    meanPressure
    {{
        type volFieldValue; libs (fieldFunctionObjects);
        fields (p); operation volAverage; regionType all;
        writeControl timeStep; writeInterval 20; writeFields false;
    }}
    inletFlux
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects);
        regionType patch; name inlet; operation sum; fields (phi);
        writeControl timeStep; writeInterval 1; writeFields false;
    }}
    outletFlux
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects);
        regionType patch; name outlet; operation sum; fields (phi);
        writeControl timeStep; writeInterval 1; writeFields false;
    }}
    outletOvdFlux
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects);
        regionType patch; name outlet; operation weightedSum; weightField alpha.ovd; fields (phi);
        writeControl timeStep; writeInterval 1; writeFields false;
    }}
    outletOvdFraction
    {{
        type surfaceFieldValue; libs (fieldFunctionObjects);
        regionType patch; name outlet; operation areaAverage; fields (alpha.ovd);
        writeControl timeStep; writeInterval 20; writeFields false;
    }}
}}
"""
    w("system/controlDict", header("dictionary", "controlDict") +
      f"application interFoam;\nstartFrom latestTime;\nstartTime 0;\nstopAt endTime;\nendTime {args.tinj:g};\n"
      f"deltaT 1e-5;\nwriteControl adjustable;\nwriteInterval {args.write:g};\npurgeWrite 0;\n"
      "writeFormat ascii;\nwritePrecision 8;\nwriteCompression off;\ntimeFormat general;\ntimePrecision 6;\n"
      f"runTimeModifiable yes;\nadjustTimeStep yes;\nmaxCo {args.maxco:g};\nmaxAlphaCo {args.maxco:g};\nmaxDeltaT 0.01;\n\n" + funcs)
    w("system/fvSchemes", header("dictionary", "fvSchemes") +
      "ddtSchemes { default Euler; }\n"
      "gradSchemes { default Gauss linear; }\n"
      "divSchemes\n{\n    div(rhoPhi,U) Gauss linearUpwind grad(U);\n    div(phi,alpha) Gauss vanLeer;\n"
      "    div(phirb,alpha) Gauss linear;\n    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n"
      "laplacianSchemes { default Gauss linear limited corrected 0.5; }\n"
      "interpolationSchemes { default linear; }\n"
      "snGradSchemes { default limited corrected 0.5; }\n")
    w("system/fvSolution", header("dictionary", "fvSolution") +
      "solvers\n{\n"
      "    \"alpha.ovd.*\"\n    {\n        nAlphaCorr 2;\n        nAlphaSubCycles 1;\n"
      f"        cAlpha {args.calpha:g};  // 0 = 界面圧縮なし（混ざる 2 液）\n"
      "        MULESCorr yes;\n        nLimiterIter 5;\n        solver smoothSolver;\n        smoother symGaussSeidel;\n"
      "        tolerance 1e-8;\n        relTol 0;\n    }\n"
      "    \"pcorr.*\" { solver PCG; preconditioner DIC; tolerance 1e-7; relTol 0; }\n"
      "    p_rgh { solver GAMG; smoother DIC; tolerance 1e-8; relTol 0.01; }\n"
      "    p_rghFinal { $p_rgh; relTol 0; }\n"
      "    \"U.*\" { solver PBiCGStab; preconditioner DILU; tolerance 1e-8; relTol 0; }\n"
      f"}}\n\nPIMPLE\n{{\n    momentumPredictor {args.mompred};\n    nOuterCorrectors {args.nouter};\n    nCorrectors {args.ncorr};\n"
      "    nNonOrthogonalCorrectors 1;\n}\n\nrelaxationFactors { equations { \".*\" 1; } }\n")
    return area, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--ovd", default="discovisc", choices=list(OVDS))
    ap.add_argument("--fill", type=float, default=0.5, help="注入量（2 次元の前房の面積に対する割合）")
    ap.add_argument("--tinj", type=float, default=9.0, help="注入時間 s")
    ap.add_argument("--gap", type=float, default=0.05, help="針とトンネル壁の隙間 mm")
    ap.add_argument("--tip", type=float, nargs=2, default=[0.0, 1.5], help="針先の位置 mm")
    ap.add_argument("--lc", type=float, default=0.08, help="前房の格子の大きさ mm")
    ap.add_argument("--lcfine", type=float, default=0.0, help="創口・針の近くの格子 mm（0 なら gap/4）")
    ap.add_argument("--calpha", type=float, default=0.0)
    ap.add_argument("--maxco", type=float, default=0.5)
    ap.add_argument("--write", type=float, default=0.5, help="場を書き出す間隔 s")
    ap.add_argument("--muwater", type=float, default=MU_WATER, help="房水の粘度 Pa·s（数値上の工夫で上げる場合）")
    ap.add_argument("--mompred", default="yes", choices=["yes", "no"])
    ap.add_argument("--gravity", type=float, default=1.0, help="重力の倍率（0 で重力なし）")
    ap.add_argument("--newtonian", type=float, default=0.0, help="0 より大きければ OVD を一定粘度（Pa·s）にする")
    ap.add_argument("--nouter", type=int, default=1)
    ap.add_argument("--ncorr", type=int, default=3)
    args = ap.parse_args()
    case = os.path.abspath(os.path.expanduser(args.case))
    g = geometry(np.array(args.tip, dtype=float), args.gap)
    lc_fine = args.lcfine or max(args.gap / 4, 0.008)
    os.makedirs(case, exist_ok=True)
    write_geo(os.path.join(case, "geom.geo"), g, args.lc, lc_fine)
    area, q = write_case(case, args, g)
    with open(os.path.join(case, "params.txt"), "w") as f:
        f.write(f"ovd={args.ovd} fill={args.fill} tinj={args.tinj} gap={args.gap} tip={args.tip} "
                f"lc={args.lc} lcfine={lc_fine} calpha={args.calpha} maxco={args.maxco} muwater={args.muwater} "
                f"mompred={args.mompred} nouter={args.nouter} ncorr={args.ncorr}\n"
                f"area_mm2={area:.4f} dz_mm={DZ} Q_m3s={q:.6e} R_cornea={R:.4f}\n"
                f"entry={g['entry'].tolist()} s_tip={g['s_tip']:.4f}\n")
    print(f"ケースを作成: {case}（前房の面積 {area:.2f} mm²、注入 {args.fill * area:.2f} mm² を {args.tinj} s、"
          f"流量 {q:.3e} m³/s）")


if __name__ == "__main__":
    main()
