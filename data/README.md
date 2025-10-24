
# Data folder

Place your CSVs here. Expected minimal schema:

- `papers.csv`:
  - `paper_id` (str/int)
  - `year` (int)
  - `title` (str)
  - `venue` (str, optional)

- `citations.csv`:
  - `citing_paper_id`
  - `cited_paper_id`

- `authors.csv`:
  - `author_id`
  - `paper_id`

- `author_labels.csv`:
  - `author_id`
  - `label` where label ∈ {CB, DO, AC}

Optional:
- `paper_communities.csv`:
  - `paper_id`, `community_id`

Notes:
- Years should be integers; filter to the observation window of interest.
- If you don’t have `paper_communities.csv`, the pipeline can infer communities via Louvain.
