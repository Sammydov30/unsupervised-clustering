# Unsupervised Learning Drill

K-Means, choosing k, cluster profiling, PCA, and a mini RFM segmentation —
no labels used for training.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python clustering_drill.py
```

## Covered

1. **Scaling proof** — K-Means (k=3) on raw vs scaled penguin features;
   crosstab vs species and ARI (0.32 raw → 0.80 scaled); `body_mass_g`
   dominates the unscaled run
2. **Choose k** — inertia + silhouette for k = 2..8, elbow/silhouette plot
3. **Profile** — `groupby("cluster").mean()`, name each cluster blind from the
   numbers, then check against species
4. **PCA** — cumulative explained variance; PC1 vs PC2 coloured by species and
   by cluster (do they agree? ARI 0.80)
5. **Mini RFM** — Titanic as fake "customers" (fare=monetary logged,
   family_size=frequency, age=recency stand-in); scale, k=4, profile, name
   the segments — practice for Cluster → Profile → Name

Loads data via seaborn (`SSL_CERT_FILE` pointed at `certifi`). Plots are
git-ignored — rerun to regenerate.
