#!/bin/bash
# Watanabe 2026（豚眼、シェルガン、正面から見た OVD の面積）を重力ありで計算し直す（2026-11-28）。
#   bash batch_w26_gravity.sh <出力フォルダ> <組> [組 ...]
# 50・100・150 µL をそれぞれ別の計算として Q 11.1 µL/s で注入して止め、その後 TREST 秒（既定 600）追う。
# 組（感度は基準から 1 つずつ変える）：
#   base   A 6.6、H 3.3、zs = H/2、房水 0.75 mPa·s、重力 1、ρ_ovd 1040
#   H23 H35 zs11 zs23 muw001 muw01 fine hg005 eta05 rho1020 nograv
#   slipC（角膜を滑り壁）slipCL（角膜と水晶体・虹彩を滑り壁）：OVD が壁に付かない場合
#   dt2（解き直しの間隔を細かく）psi（マーカーを流れ関数の速度で動かす）
#   hD1040 hD1010（ヒトの前房にディスコビスコ。TREST=120 で）
# 比べる：python3 compare_w26.py time <out> <出力フォルダ> base H23 ...（ヒトは human）
# 注意：実行中のこのファイルを上書きしない（bash は少しずつ読む）。
S=$(dirname "$(realpath "$0")")
OUT=$1; shift
TREST=${TREST:-600}
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
args_of() {
  case $1 in
    base) echo "" ;;
    H23) echo "--H 2.3" ;;
    H35) echo "--H 3.5" ;;
    zs11) echo "--zs 1.1" ;;
    zs23) echo "--zs 2.3" ;;
    muw001) echo "--muw 0.01" ;;
    muw01) echo "--muw 0.1" ;;
    fine) echo "--lc 0.1 --lc_src 0.035 --lc_wall 0.04 --lc_out 0.02" ;;
    hg005) echo "--hgrid 0.05 --nmark 1.2e6" ;;
    eta05) echo "--eta0_scale 0.5" ;;
    rho1020) echo "--rho_ovd 1020" ;;
    nograv) echo "--gravity 0" ;;
    dt2) echo "--dt_max 2 --cfl_solve 0.25" ;;
    psi) echo "--advect psi" ;;
    slipC) echo "--slip cornea" ;;
    slipCL) echo "--slip cornea lens" ;;
    # ヒトの前房（A 5.5、H 3.0）にディスコビスコ。密度は不明なので 2 通り（Watanabe 2026 との比較ではない。TREST=120 で回す）
    hD1040) echo "--ovd discovisc --A 5.5 --H 3.0 --rho_ovd 1040" ;;
    hD1010) echo "--ovd discovisc --A 5.5 --H 3.0 --rho_ovd 1010" ;;
  esac
}
run() {
  set_=$1; v=$2
  name=g_${set_}_v${v}
  tend=$(python3 -c "print(f'{$v/11.1:.4f}')")
  outs=$(python3 -c "t=$v/11.1; print(' '.join(f'{t+x:.4f}' for x in (0,30,60,120,300,600) if x <= $TREST))")
  python3 "$S/run_axi.py" "$OUT/$name" --Q 11.1 --tend "$tend" --trest "$TREST" --gravity 1 --out_times $outs \
    $(args_of "$set_") > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
for s in "$@"; do
  for v in 50 100 150; do
    run "$s" "$v" &
  done
done
wait
