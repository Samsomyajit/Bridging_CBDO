
import pandas as pd
import numpy as np
import networkx as nx
from community import community_louvain

def louvain_communities(papers, citations, resolution=1.0):
    G = nx.DiGraph()
    G.add_nodes_from(papers['paper_id'].tolist())
    G.add_edges_from(citations[['citing_paper_id','cited_paper_id']].itertuples(index=False, name=None))
    UG = G.to_undirected()
    part = community_louvain.best_partition(UG, resolution=resolution)
    return pd.DataFrame({'paper_id': list(part.keys()), 'community_id': list(part.values())})

def compute_acc(author_papers_with_comms):
    return author_papers_with_comms.groupby('author_id')['community_id'].nunique().rename('ACC')

def compute_gap_entropy(author_years_series):
    H = {}
    for a, years in author_years_series.items():
        y = sorted(set(years))
        if len(y) < 2:
            H[a] = 0.0
            continue
        gaps = np.diff(y)
        vals, counts = np.unique(gaps, return_counts=True)
        p = counts / counts.sum()
        H[a] = -np.sum(p * np.log(p))
    return pd.Series(H, name='H_g')

def compute_cross_metrics(papers, citations, paper_comms, authors):
    # Merge comms
    pc = paper_comms.set_index('paper_id')['community_id']
    # Build author->paper list
    ap = authors.groupby('author_id')['paper_id'].apply(list).to_dict()
    # Precompute refs
    refs_by_paper = citations.groupby('citing_paper_id')['cited_paper_id'].apply(list).to_dict()

    acc = {}
    B = {}
    XCC = {}
    H = {}

    # years by author
    years_by_author = authors.merge(papers[['paper_id','year']], on='paper_id', how='left')                             .groupby('author_id')['year'].apply(list)

    # ACC
    for a, plist in ap.items():
        comms = set(pc.get(p, None) for p in plist if p in pc)
        comms.discard(None)
        acc[a] = len(comms)

    # B and XCC
    for a, plist in ap.items():
        total_edges = 0
        cross_edges = 0
        per_paper_cross = []
        for p in plist:
            cp = pc.get(p, None)
            refs = refs_by_paper.get(p, [])
            if not refs or cp is None:
                continue
            cross = 0
            valid = 0
            for q in refs:
                cq = pc.get(q, None)
                if cq is None:
                    continue
                valid += 1
                total_edges += 1
                if cq != cp:
                    cross += 1
                    cross_edges += 1
            if valid > 0:
                per_paper_cross.append(cross/valid)
        B[a] = (cross_edges/total_edges) if total_edges>0 else 0.0
        XCC[a] = (np.mean(per_paper_cross) if per_paper_cross else 0.0)

    # H_g
    H = compute_gap_entropy(years_by_author)

    df = pd.DataFrame({
        'author_id': list(acc.keys()),
        'ACC': list(acc.values()),
        'B': [B.get(a,0.0) for a in acc.keys()],
        'XCC': [XCC.get(a,0.0) for a in acc.keys()],
    }).merge(H.rename_axis('author_id').reset_index(), on='author_id', how='left')
    return df
