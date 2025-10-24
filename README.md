
# Comeback Bridging Study — Reproducibility Repository

This repository contains a minimal, end‑to‑end pipeline to reproduce the key analyses from
**“Bridging Through Absence: How Comeback Researchers Bridge Knowledge Gaps Through Structural Re‑emergence.”**

## What’s here
- **configs/**: Example configuration (`config.example.yaml`) with file paths and parameters.
- **data/**: Place your input CSVs here (see data/README.md for expected schema).
- **src/**: Core Python modules for metrics, modeling, and evaluation.
- **scripts/**: Command‑line entry points to run the pipeline.
- **figures/**, **results/**: Outputs (plots, tables, and serialized metrics).
- **notebooks/**: A quickstart notebook to explore results interactively.
- **requirements.txt** / **environment.yml**: Reproducible environments.
- **CITATION.cff**: How to cite this work.

## Quickstart

```bash
# (Option A) Using Python + pip
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Option B) Using conda/mamba
conda env create -f environment.yml
conda activate comeback-bridging
```

1) Copy your data into `data/` using the schemas in `data/README.md`.
2) Edit `configs/config.example.yaml` with your local file paths & settings.
3) Run the full pipeline:
```bash
python scripts/compute_metrics.py --config configs/config.example.yaml
python scripts/train_models.py   --config configs/config.example.yaml
python scripts/survival_analysis.py --config configs/config.example.yaml
python scripts/make_figures.sh
```

## Data expectations (CSV)
- **papers.csv**: `paper_id, year, title, venue`
- **citations.csv**: `citing_paper_id, cited_paper_id`
- **authors.csv**: `author_id, paper_id`
- **author_labels.csv**: `author_id, label` where label ∈ {CB, DO, AC}
- (Optional, if you already have communities per paper) **paper_communities.csv**: `paper_id, community_id`

If you don’t have communities, `src/metrics.py` can infer them with Louvain on the paper‑citation graph.

## Repro tips
- We fix all random seeds in training/evaluation.
- Use the **non‑leaky observation window**: for CB, compute features up to year before the comeback; for DO, use a matched-length window ending at last active year.
- Figures (ROC, SHAP, distribution plots) will be saved in `figures/`.

## License
MIT — see [LICENSE](LICENSE).

## Citation
See [CITATION.cff](CITATION.cff).
