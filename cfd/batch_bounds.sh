#!/bin/bash
# 上下限（栓＝下限、緩い山＝上限）のための栓の曲線を、前房がいっぱいになるまで計算する（2026-11-28）。
#   bash batch_bounds.sh <出力フォルダ>
# 重力なし・注入だけ（Q 11.1 µL/s）。マーカー 1 個の体積を既存の 150 µL の計算とそろえるため nmark を体積に比例させる。
#   p_H33  豚眼 A 6.6、H 3.3（容積 244.6 µL）、シェルガン、270 µL まで
#   p_H35  豚眼 A 6.6、H 3.5（容積 261.9 µL）、シェルガン、290 µL まで
#   p_H23  豚眼 A 6.6、H 2.3（容積 163.7 µL）、シェルガン、180 µL まで
#   h_D    ヒト A 5.5、H 3.0（容積 156.7 µL）、ディスコビスコ、175 µL まで
S=$(dirname "$(realpath "$0")")
OUT=$1
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
  name=$1; v=$2; shift 2
  tend=$(python3 -c "print(f'{$v/11.1:.4f}')")
  nm=$(python3 -c "print(f'{6e5*$v/150:.0f}')")
  outs=$(python3 -c "print(' '.join(f'{x/11.1:.4f}' for x in (50,100,150,200,250,$v) if x <= $v))")
  python3 "$S/run_axi.py" "$OUT/$name" --Q 11.1 --tend "$tend" --trest 0 --gravity 0 --nmark "$nm" --out_times $outs "$@" \
    > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
run p_H33 270 --A 6.6 --H 3.3 &
run p_H35 290 --A 6.6 --H 3.5 &
run p_H23 180 --A 6.6 --H 2.3 &
run h_D 175 --ovd discovisc --A 5.5 --H 3.0 &
wait
