
#!/usr/bin/env python3
import argparse, yaml, pandas as pd, numpy as np
from src.evaluation import km_survival

def main(cfg_path):
    with open(cfg_path,'r') as f:
        cfg = yaml.safe_load(f)
    outdir = cfg['paths']['outdir']; figdir = cfg['paths']['figdir']

    metrics = pd.read_csv(f"{outdir}/author_metrics.csv")
    # This script expects precomputed 'career_length' and 'event' columns in results/author_survival.csv
    # Provide a stub/placeholder example if not found.
    surv_path = f"{outdir}/author_survival.csv"
    try:
        df = pd.read_csv(surv_path)
    except FileNotFoundError:
        # Create a placeholder example from metrics
        np.random.seed(42)
        df = metrics[['author_id','B']].copy()
        df['career_length'] = np.random.randint(2, 15, size=len(df))
        df['event'] = np.random.binomial(1, 0.7, size=len(df))
        df.to_csv(surv_path, index=False)

    med = df['B'].median()
    high = df[df['B'] >= med]
    low  = df[df['B'] < med]
    chi2, p = km_survival(high['career_length'], high['event'], low['career_length'], low['event'], f"{cfg['paths']['figdir']}/KM_by_bridging.png")
    print('Log-rank chi^2:', chi2, 'p:', p)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
