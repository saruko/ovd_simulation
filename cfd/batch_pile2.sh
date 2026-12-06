#!/bin/bash
# batch_pile.sh の φ0 0.56・ディスコビスコの 4 本を --u99_core で回し直す（2026-11-29）。
# 元の設定では、境界からはみ出した分率の低い縁の速さで刻みが決まり、45 分で t* 1 前後にしか届かない見込みだったため。
# 同じ名前で上書きする。比べるために φ0 0.71、k 1 も --u99_core で 1 本回す（D_d20_h1_p71_k1_core）。
#   bash batch_pile2.sh <出力フォルダ（batch_pile.sh と同じ）>
S=$(dirname "$(realpath "$0")")
OUT=$1
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WALL=${WALL_MAX:-1800}
TE=${TSTAR_END:-100}
run() {
  name=$1; shift
  rm -rf "$OUT/$name"
  python3 -I "$S/pile_cell.py" "$OUT/$name" "$@" --u99_core --wall_max $WALL > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
for k in 1 100 1000; do run D_d20_h1_p56_k$k --ovd discovisc --d 0.2 --h 1 --phi0 0.56 --k $k --tstar_end $TE & done
run D_d20_h2_p56_k1 --ovd discovisc --d 0.2 --h 2 --phi0 0.56 --k 1 --tstar_end $TE &
run D_d20_h1_p71_k1_core --ovd discovisc --d 0.2 --h 1 --phi0 0.71 --k 1 --tstar_end $TE &
wait
echo ALL2 DONE
