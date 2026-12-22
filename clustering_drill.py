"""
Unsupervised-learning drill — K-Means scaling proof, choosing k, cluster
profiling, PCA, and a mini RFM segmentation.

Run with a venv that has pandas numpy scikit-learn seaborn matplotlib:
    python clustering_drill.py
"""

# --- make sns.load_dataset work on python.org builds that lack CA certs ---
import os
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

HERE = Path(__file__).parent
sns.set_theme(style="whitegrid")
p = sns.load_dataset("penguins").dropna().reset_index(drop=True)
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def banner(text):
    print("\n" + "=" * 68)
    print(text)
    print("=" * 68)


# ======================================================================
# 1. SCALING PROOF
# ======================================================================
banner("1. Scaling proof — K-Means (k=3) on raw vs scaled features")
Xraw = p[features].to_numpy()
Xscaled = StandardScaler().fit_transform(Xraw)

km_raw = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xraw)
km_scaled = KMeans(n_clusters=3, n_init=10, random_state=42).fit(Xscaled)

print("feature spread (why raw is dangerous) — std of each raw feature:")
print(p[features].std().round(1).to_string())
print("\ncrosstab RAW labels vs species:")
print(pd.crosstab(km_raw.labels_, p["species"]))
print("\ncrosstab SCALED labels vs species:")
print(pd.crosstab(km_scaled.labels_, p["species"]))

ari_raw = adjusted_rand_score(p["species"], km_raw.labels_)
ari_scaled = adjusted_rand_score(p["species"], km_scaled.labels_)
print(f"\nARI vs species:  raw = {ari_raw:.2f}   scaled = {ari_scaled:.2f}")
print("→ body_mass_g dominated the UNSCALED run: its std (~800) dwarfs the "
      "others\n  (bill/flipper in the teens-to-tens), so Euclidean distance is "
      "almost all\n  body mass — the clusters just slice the mass axis and "
      "ignore bill shape.\n  Scaling puts every feature on equal footing and "
      "the ARI jumps.")

# ======================================================================
# 2. CHOOSE k
# ======================================================================
banner("2. Choose k — inertia + silhouette for k = 2..8")
recs = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xscaled)
    recs.append({
        "k": k,
        "inertia": km.inertia_,
        "silhouette": silhouette_score(Xscaled, km.labels_),
    })
kdf = pd.DataFrame(recs).set_index("k")
print(kdf.round(3).to_string())
best_sil = kdf["silhouette"].idxmax()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(kdf.index, kdf["inertia"], "o-")
ax[0].set(xlabel="k", ylabel="inertia", title="Elbow (inertia vs k)")
ax[1].plot(kdf.index, kdf["silhouette"], "o-", color="darkorange")
ax[1].set(xlabel="k", ylabel="silhouette", title="Silhouette vs k")
fig.savefig(HERE / "01_choose_k.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print("  saved -> 01_choose_k.png")
print(f"→ Silhouette peaks at k={best_sil}; the inertia elbow bends around k=3. "
      "Classic\n  lesson: the metrics lean to k=2, but reality has 3 species — "
      "the business\n  (3 known species) breaks the tie, exactly the cheat-"
      "sheet point.")

# ======================================================================
# 3. PROFILE (k=3), name blind, then check
# ======================================================================
banner("3. Profile k=3 — name clusters WITHOUT looking at species")
p["cluster"] = km_scaled.labels_
profile = p.groupby("cluster")[features].mean()
print(profile.round(1).to_string())

# Name blindly from the numbers, assigning distinct names by priority.
names = {}
pool = list(profile.index)
heaviest = profile.loc[pool, "body_mass_g"].idxmax()
names[heaviest] = "Large & heavy, long shallow bill, big flippers"
pool.remove(heaviest)
shortest_bill = profile.loc[pool, "bill_length_mm"].idxmin()
names[shortest_bill] = "Small, short deep bill, short flippers"
pool.remove(shortest_bill)
names[pool[0]] = "Mid-size, long deep bill"
print("\nblind names from the profile:")
for c in sorted(names):
    print(f"  cluster {c}: {names[c]}")
print("\ncheck vs species:")
print(pd.crosstab(p["cluster"], p["species"]))
print("→ The heavy cluster = Gentoo; long-deep-bill mid-size = Chinstrap;\n"
      "  small-short-bill = Adelie. Naming from the numbers alone recovers the "
      "real species.")

# ======================================================================
# 4. PCA
# ======================================================================
banner("4. PCA on the scaled features")
pca = PCA().fit(Xscaled)
cum = np.cumsum(pca.explained_variance_ratio_)
for i, (r, c) in enumerate(zip(pca.explained_variance_ratio_, cum), 1):
    print(f"PC{i}: variance {r:.3f}, cumulative {c:.3f}")
coords = pca.transform(Xscaled)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for sp in p["species"].unique():
    m = p["species"] == sp
    ax[0].scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.7, label=sp)
ax[0].set(xlabel="PC1", ylabel="PC2", title="PCA coloured by species")
ax[0].legend()
for c in sorted(p["cluster"].unique()):
    m = p["cluster"].to_numpy() == c
    ax[1].scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.7,
                  label=f"cluster {c}")
ax[1].set(xlabel="PC1", ylabel="PC2", title="PCA coloured by K-Means cluster")
ax[1].legend()
fig.savefig(HERE / "02_pca.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print("  saved -> 02_pca.png")
ari_cluster_species = adjusted_rand_score(p["species"], p["cluster"])
print(f"\n2 PCs keep {cum[1]:.1%} of the variance. ARI(cluster, species) = "
      f"{ari_cluster_species:.2f}.")
print("→ The two colourings line up almost perfectly: the K-Means clusters "
      "sit on\n  the same three islands in PC space as the species. "
      "Unsupervised clustering\n  rediscovered the species with no labels.")

# ======================================================================
# 5. MINI RFM on Titanic (practice only)
# ======================================================================
banner("5. Mini RFM — Titanic passengers as fake 'customers'")
t = sns.load_dataset("titanic").dropna(subset=["age", "fare"]).copy()
t["family_size"] = t["sibsp"] + t["parch"] + 1
rfm = pd.DataFrame({
    "recency": t["age"].to_numpy(),          # stand-in for recency
    "frequency": t["family_size"].to_numpy(),
    "monetary": np.log1p(t["fare"].to_numpy()),   # log the skewed money
})
Xrfm = StandardScaler().fit_transform(rfm)
rfm["segment"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Xrfm)
prof = rfm.groupby("segment")[["recency", "frequency", "monetary"]].mean()
prof["monetary_fare"] = np.expm1(prof["monetary"])   # back to fare units
prof["n"] = rfm.groupby("segment").size()
print(prof.round(2).to_string())
print("\nSegment names (from the profile, Cluster -> Profile -> Name):")
seg_names = {}
pool = list(prof.index)
vip = prof.loc[pool, "monetary"].idxmax()
seg_names[vip] = "High spenders — premium fares (VIPs)"
pool.remove(vip)
fam = prof.loc[pool, "frequency"].idxmax()
seg_names[fam] = "Big families — travel in groups"
pool.remove(fam)
youngest = prof.loc[pool, "recency"].idxmin()
seg_names[youngest] = "Young solo — cheapest fares"
pool.remove(youngest)
seg_names[pool[0]] = "Older solo — modest fares"
for s in prof.index:
    print(f"  segment {s}: {seg_names[s]}")
print("\n→ Same Cluster -> Profile -> Name flow as real RFM: cluster on scaled\n"
      "  Recency/Frequency/Monetary, read the group means, give each a name.")

banner("Done")
