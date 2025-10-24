
#!/usr/bin/env python3
import argparse, yaml, pandas as pd
from src.modeling import load_config, build_xy, get_models, evaluate_models, shap_summary
from src.utils import ensure_dir

def main(cfg_path):
    cfg = load_config(cfg_path)
    outdir = cfg['paths']['outdir']; figdir = cfg['paths']['figdir']
    ensure_dir(outdir); ensure_dir(figdir)

    metrics = pd.read_csv(f"{outdir}/author_metrics.csv")
    labels = pd.read_csv(cfg['paths']['labels'])

    X, y, _ = build_xy(metrics, labels, cfg['features']['include'])
    models = get_models(cfg)
    results = evaluate_models(models, X, y, figdir)
    results.to_csv(f"{outdir}/model_performance.csv", index=False)
    print(results)

    # SHAP for a strong model if available
    if 'xgb' in models:
        model = models['xgb']
        # retrain on full data for a SHAP summary
        model.fit(X, y)
        shap_summary(model, X, f"{figdir}/SHAP_summary_xgb.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
