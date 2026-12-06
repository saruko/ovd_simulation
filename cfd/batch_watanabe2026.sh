#!/bin/bash
# Watanabe 2026（豚眼、シェルガンを前房の中央に注入、正面から見た OVD の面積）の再現と感度。
#   bash batch_watanabe2026.sh [出力フォルダ]   （WSL で。既定 ~/ovd_cfd/w26b）
# 基準：A 6.6、H 3.3、Q 11.1 µL/s、150 µL まで。感度は 1 つずつ変える。
# 最後に compare_w26.py で実測と比べる（図と表は 出力フォルダ/compare）。
S=$(dirname "$(realpath "$0")")
OUT=${1:-~/ovd_cfd/w26b}
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# 出力時刻は注入量 25, 50, ..., 150 µL のとき
times() { python3 -c "import sys; q=float(sys.argv[1]); print(' '.join(f'{v/q:.4f}' for v in (25,50,75,100,125,150)))" "$1"; }
run() {
  name=$1; q=$2; shift 2
  tend=$(python3 -c "print(f'{150/$q:.4f}')")
  python3 "$S/run_axi.py" "$OUT/$name" --Q "$q" --tend "$tend" --out_times $(times "$q") "$@" > "$OUT/$name.log" 2>&1
  echo "$name done: $(tail -n 1 "$OUT/$name.log")"
}
run w_base 11.1 &
run w_H23 11.1 --H 2.3 &
run w_H35 11.1 --H 3.5 &
run w_Q6 6.0 &
run w_zs11 11.1 --zs 1.1 &
run w_rs02 11.1 --rs 0.2 --lc_src 0.035 &
run w_fine 11.1 --lc 0.1 --lc_src 0.035 --lc_wall 0.04 --lc_out 0.02 &
run w_hg005 11.1 --hgrid 0.05 --nmark 1.2e6 &
# ヒトの前房にディスコビスコ（Watanabe 2026 との比較ではない）
run h_discovisc 11.1 --ovd discovisc --A 5.5 --H 3.0 &
wait
python3 "$S/compare_w26.py" "$OUT/compare" "$OUT"/w_base "$OUT"/w_H23 "$OUT"/w_H35 "$OUT"/w_Q6 "$OUT"/w_zs11 \
  "$OUT"/w_rs02 "$OUT"/w_fine "$OUT"/w_hg005
