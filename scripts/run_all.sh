
#!/usr/bin/env bash
set -e
python scripts/compute_metrics.py --config configs/config.example.yaml
python scripts/train_models.py --config configs/config.example.yaml
python scripts/survival_analysis.py --config configs/config.example.yaml
