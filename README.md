# OVD Overfill and Anterior Capsule Position Simulation

[English](#english) | [日本語](#日本語)

---

## English

Model code, literature-extracted validation data, and figure generation scripts for:

> **Ophthalmic viscosurgical device overfill and anterior capsule position before capsulorrhexis: a lumped-parameter model**

### Requirements

- Python 3.12+
- `numpy`, `scipy`, `matplotlib`

```bash
pip install -r requirements.txt
```

### Repository Contents

- `lumped_model.py`: Two-compartment lumped-parameter model (anterior chamber and posterior compartment).
- `fit_rheology.py`: Cross-model rheology fitting for OVD flow curves.
- `validate_lumped.py`, `validate_dynamic.py`, `validate_new3.py`: Validation against published porcine datasets.
- `validation_data.csv`, `validation_dynamic_data.csv`, `validation_new3_data.csv`: Aggregate values extracted from published literature.
- `paper_numbers.py`: Generates numerical summaries (`data/paper_numbers.json`, `data/paper_numbers.md`).
- `paper_figures.py`: Generates Figures 1–3 (`figures/Fig1`–`Fig3`).
- `paper_fig4_cfd.py`: Generates Figure 4 (`figures/Fig4`) from axisymmetric Stokes-flow results (set `OVD_CFD_BND_DIR` to the CFD boundary run directory).
- `cfd/`: Axisymmetric finite-element Stokes-flow solver, verification tests, bound calculations, and 2D mound-compaction scripts.
- `data/`, `output/`: Numerical outputs supporting the manuscript and Online Resources 1–4.

### Reproducing Main Results and Figures

```bash
python validate_lumped.py
python paper_numbers.py
python paper_figures.py
```

---

## 日本語

以下の論文に対応するモデルコード、公表文献から抽出した検証データ、および図作成スクリプトを公開しています。

> **連続円形切囊の前の眼粘弾剤の過充填量と前囊の位置：集中定数モデルによる検討**
> (*Ophthalmic viscosurgical device overfill and anterior capsule position before capsulorrhexis: a lumped-parameter model*)

### 動作環境

- Python 3.12 以上
- `numpy`, `scipy`, `matplotlib`

```bash
pip install -r requirements.txt
```

### ファイル構成

- `lumped_model.py`：前房と後方区画の 2 区画からなる集中定数モデル。
- `fit_rheology.py`：OVD の流動曲線に対する Cross モデルの当てはめ。
- `validate_lumped.py`, `validate_dynamic.py`, `validate_new3.py`：公表済みの豚眼データとの照合スクリプト。
- `validation_data.csv`, `validation_dynamic_data.csv`, `validation_new3_data.csv`：公表論文から抽出した集計値データ。
- `paper_numbers.py`：本文・表・図に用いる数値サマリー（`data/paper_numbers.json`, `data/paper_numbers.md`）の生成。
- `paper_figures.py`：Fig. 1–3（`figures/Fig1`–`Fig3`）の作図。
- `paper_fig4_cfd.py`：軸対称ストークス流の計算結果から Fig. 4（`figures/Fig4`）を作図（CFD 出力ディレクトリは環境変数 `OVD_CFD_BND_DIR` で指定）。
- `cfd/`：軸対称有限要素ストークス流ソルバー、厳密解による検算、上限・下限計算、2 次元での山の締まり計算スクリプト。
- `data/`, `output/`：本文および Online Resources 1–4 の裏付けとなる数値出力。

### 主な計算と図の再現手順

```bash
python validate_lumped.py
python paper_numbers.py
python paper_figures.py
```
