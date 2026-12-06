#!/bin/bash
# batch_bounds.sh と同じ計算を、マーカーを置く Halton 列の種（--seed）だけ変えて繰り返す（2026-11-28）。
# ヒトの被覆率が、マーカー 1 個の体積が 2×10⁻⁶ だけ違う 2 本の計算で 50 µL のとき 0.43 と 0.33 に分かれたため、
# 種によるばらつきの幅を見る。  bash batch_bounds_seed.sh <出力フォルダ>
S=$(dirname "$(realpath "$0")")
OUT=$1
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
  name=$1; v=$2; shift 2
  tend=$(python3 -c "print(f'{$v/11.1:.4f}')")
  nm=$(python3 -c "print(f'{6e5*$v/150:.0f}')")
  python3 "$S/run_axi.py" "$OUT/$name" --Q 11.1 --tend "$tend" --trest 0 --gravity 0 --nmark "$nm" --out_times "$tend" "$@" \
    > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
for s in 2 3; do run p_H33_s$s 270 --A 6.6 --H 3.3 --seed $s & done
for s in 2 3 4; do run h_D_s$s 175 --ovd discovisc --A 5.5 --H 3.0 --seed $s & done
wait
