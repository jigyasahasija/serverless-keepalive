from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture


@dataclass
class ClusterModel:
    pca: PCA
    kmeans: KMeans
    gmm: GaussianMixture
    metrics: dict


def fit_clusters(profiles: np.ndarray, seed: int, n_components: int = 20, k_values=range(3, 9)) -> ClusterModel:
    active = profiles.sum(1) > 0
    x = np.log1p(profiles[active]).astype(np.float64)
    pca = PCA(n_components=n_components, random_state=seed).fit(x)
    z = pca.transform(x)
    rng = np.random.default_rng(seed)
    # Silhouette is quadratic in the number of points, so every score uses one fixed sample
    sample = rng.choice(len(z), size=min(len(z), 10_000), replace=False)

    by_k = {}
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(z)  # pyright: ignore[reportArgumentType]
        by_k[k] = float(silhouette_score(z[sample], labels[sample]))
    best_k = max(by_k, key=lambda k: by_k[k])
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(z)  # pyright: ignore[reportArgumentType]
    # Many functions fire on one identical schedule and collapse onto a point, so the covariance needs a floor
    gmm = GaussianMixture(n_components=best_k, covariance_type="full", reg_covar=1e-3, random_state=seed).fit(z)
    km_labels, gmm_labels = kmeans.predict(z), gmm.predict(z)
    metrics = {
        "n_functions_clustered": int(active.sum()),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette_by_k": by_k,
        "k": best_k,
        "kmeans": {
            "silhouette": float(silhouette_score(z[sample], km_labels[sample])),
            "davies_bouldin": float(davies_bouldin_score(z, km_labels)),
        },
        "gmm": {
            "silhouette": float(silhouette_score(z[sample], gmm_labels[sample])),
            "davies_bouldin": float(davies_bouldin_score(z, gmm_labels)),
        },
    }
    return ClusterModel(pca, kmeans, gmm, metrics)


def assign_clusters(model: ClusterModel, profiles: np.ndarray) -> np.ndarray:
    # Functions with no invocations in the training days get -1, which leaves every cluster column at 0
    labels = np.full(len(profiles), -1, np.int64)
    active = profiles.sum(1) > 0
    labels[active] = model.kmeans.predict(model.pca.transform(np.log1p(profiles[active])))
    return labels
