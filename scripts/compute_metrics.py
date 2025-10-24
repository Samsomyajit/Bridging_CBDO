
#!/usr/bin/env python3
import argparse, yaml, pandas as pd
from src.data_prep import load_data, build_author_papers
from src.metrics import louvain_communities, compute_cross_metrics
from src.utils import ensure_dir

def main(cfg_path):
    with open(cfg_path,'r') as f:
        cfg = yaml.safe_load(f)
    paths = cfg['paths']
    papers, citations, authors, labels = load_data(paths['papers'], paths['citations'], paths['authors'], paths['labels'])

    if paths.get('paper_communities') and paths['paper_communities'] is not None:
        paper_comms = pd.read_csv(paths['paper_communities'])
    else:
        print('Inferring communities via Louvain...')
        paper_comms = louvain_communities(papers, citations, cfg['experiment']['community_detection']['resolution'])

    author_metrics = compute_cross_metrics(papers, citations, paper_comms, authors)
    ensure_dir(paths['outdir'])
    author_metrics.to_csv(f"{paths['outdir']}/author_metrics.csv", index=False)
    print('Wrote:', f"{paths['outdir']}/author_metrics.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    main(args.config)
