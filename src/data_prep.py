
import pandas as pd

def load_data(papers_path, citations_path, authors_path, labels_path):
    papers = pd.read_csv(papers_path)
    citations = pd.read_csv(citations_path)
    authors = pd.read_csv(authors_path)
    labels = pd.read_csv(labels_path)
    return papers, citations, authors, labels

def build_author_papers(authors_df, papers_df):
    df = authors_df.merge(papers_df[['paper_id','year']], on='paper_id', how='left')
    return df

def infer_observation_window(author_years, label, min_gap=3):
    years = sorted(set(author_years))
    if not years:
        return None
    # Simple heuristic: full span
    start, end = years[0], years[-1]
    return start, end-1 if label=='CB' else end
