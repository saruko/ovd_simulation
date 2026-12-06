#!/bin/bash
# 緩い山の OVD と前嚢の接触（pile_cell.py）を一括で回す（2026-11-29）。
#   bash batch_pile.sh <出力フォルダ>
# 各ケースは 1 スレッドで、すべて同時に回す（24 スレッドの WSL で 29 本）。1 本の計算時間は WALL_MAX 秒（既定 2700）で打ち切る。
S=$(dirname "$(realpath "$0")")
OUT=$1
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run() {
  name=$1; shift
  python3 -I "$S/pile_cell.py" "$OUT/$name" "$@" --wall_max $WALL > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
TE=${TSTAR_END:-100}
export WALL=${WALL_MAX:-2700}
# 主：ディスコビスコ、d 0.2 mm、h 1 mm、φ0 3 通り × 駆動（自重 k=1、締め付け k=100・1000）
for p in 0.56 0.71 0.785; do
  for k in 1 100 1000; do
    run D_d20_h1_p${p#0.}_k$k --ovd discovisc --d 0.2 --h 1 --phi0 $p --k $k --tstar_end $TE &
  done
done
# 比較：シェルガン
for p in 0.56 0.71 0.785; do run S_d20_h1_p${p#0.}_k1 --ovd shellgan --d 0.2 --h 1 --phi0 $p --k 1 --tstar_end $TE & done
run S_d20_h1_p71_k1000 --ovd shellgan --d 0.2 --h 1 --phi0 0.71 --k 1000 --tstar_end $TE &
# 山の高さ 2 mm、糸 0.3 mm
for p in 0.56 0.71; do run D_d20_h2_p${p#0.}_k1 --ovd discovisc --d 0.2 --h 2 --phi0 $p --k 1 --tstar_end $TE & done
run D_d30_h1_p71_k1 --ovd discovisc --d 0.3 --h 1 --phi0 0.71 --k 1 --tstar_end $TE &
run D_d30_h2_p71_k1 --ovd discovisc --d 0.3 --h 2 --phi0 0.71 --k 1 --tstar_end $TE &
# 背景格子 d/10（既定は d/20）
for p in 0.56 0.71 0.785; do run D_d20_h1_p${p#0.}_k1_hg10 --ovd discovisc --d 0.2 --h 1 --phi0 $p --k 1 --hfrac 10 --tstar_end $TE & done
# 要素を細かく（山の中 d/15、底 d/30）
run D_d20_h1_p71_k1_fineFE --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --lcfrac 15 --lcwfrac 30 --tstar_end $TE &
# 箱の幅（列の数）、初めの隙間、マーカーの数
run D_d20_h1_p71_k1_ncol1 --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --ncol 1 --tstar_end $TE &
run D_d20_h1_p71_k1_ncol8 --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --ncol 8 --tstar_end $TE &
run D_d20_h1_p71_k1_gap1 --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --gap 1 --tstar_end $TE &
run D_d20_h1_p71_k1_psiadv --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --advect psi --tstar_end $TE &
# 検算：重力 0、単独の円柱（箱の幅 6d と 12d）
run CHK_k0 --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 0 &
run CHK_single_W6 --ovd discovisc --d 0.2 --single --W_single 6 --k 1 --tstar_end $TE &
run CHK_single_W12 --ovd discovisc --d 0.2 --single --W_single 12 --k 1 --tstar_end $TE &
run CHK_single_W6_newton --ovd newton --d 0.2 --single --W_single 6 --k 1 --tstar_end $TE &
wait
echo ALL DONE
