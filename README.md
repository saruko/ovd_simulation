# OVD Overfill and Anterior Capsule Position Simulation

Model code, literature-extracted validation data, and figure generation scripts for:

> **Ophthalmic viscosurgical device overfill and anterior capsule position before capsulorrhexis: a lumped-parameter model**

## Requirements

- Python 3.12+
- `numpy`, `scipy`, `matplotlib`

```bash
pip install -r requirements.txt
```

## Repository Contents

- `lumped_model.py`: Two-compartment lumped-parameter model (anterior chamber and posterior compartment).
- `fit_rheology.py`: Cross-model rheology fitting for OVD flow curves.
- `validate_lumped.py`, `validate_dynamic.py`, `validate_new3.py`: Validation against published porcine datasets.
- `validation_data.csv`, `validation_dynamic_data.csv`, `validation_new3_data.csv`: Aggregate values extracted from published literature.
- `paper_numbers.py`: Generates numerical summaries (`data/paper_numbers.json`, `data/paper_numbers.md`).
- `paper_figures.py`: Generates Figures 1–3 (`figures/Fig1`–`Fig3`).
- `paper_fig4_cfd.py`: Generates Figure 4 (`figures/Fig4`) from axisymmetric Stokes-flow results (`OVD_CFD_BND_DIR` environment variable points to the CFD boundary run directory).
- `cfd/`: Axisymmetric finite-element Stokes-flow solver, verification tests, bound calculations, and 2D mound-compaction scripts.
- `data/`, `output/`: Numerical outputs supporting the manuscript and Online Resources 1–4.

## Reproducing Main Results and Figures

```bash
python validate_lumped.py
python paper_numbers.py
python paper_figures.py
```
