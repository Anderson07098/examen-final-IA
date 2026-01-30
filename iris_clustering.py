import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def save_iris_csv(path='Iris.csv'):
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df.to_csv(path, index=False)
    return df


def run_clustering(csv_path='Iris.csv', out_dir='results_iris'):
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(csv_path):
        df = save_iris_csv(csv_path)
    else:
        df = pd.read_csv(csv_path)

    X = df.drop(columns=[c for c in df.columns if 'species' in c.lower()])

    # KMeans with k=3
    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    # Silhouette
    sil = silhouette_score(X, labels)

    # PCA to 2D
    pca2 = PCA(n_components=2, random_state=42)
    X2 = pca2.fit_transform(X)

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=labels, palette='tab10', s=60)
    plt.title(f'KMeans k={k} sobre PCA-2 (silhouette={sil:.3f})')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend(title='cluster')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'kmeans_pca2.png'))
    plt.close()

    # PCA to 3D (save static 2D projections)
    pca3 = PCA(n_components=3, random_state=42)
    X3 = pca3.fit_transform(X)

    # 3D scatter saved as three 2D projections
    fig, axes = plt.subplots(1,3, figsize=(15,4))
    axes[0].scatter(X3[:,0], X3[:,1], c=labels, cmap='tab10', s=40)
    axes[0].set_title('PC1 vs PC2')
    axes[1].scatter(X3[:,0], X3[:,2], c=labels, cmap='tab10', s=40)
    axes[1].set_title('PC1 vs PC3')
    axes[2].scatter(X3[:,1], X3[:,2], c=labels, cmap='tab10', s=40)
    axes[2].set_title('PC2 vs PC3')
    for ax in axes:
        ax.set_xlabel('PCx')
        ax.set_ylabel('PCy')
    plt.suptitle(f'KMeans k={k} sobre PCA-3 (silhouette={sil:.3f})')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'kmeans_pca3_projections.png'))
    plt.close()

    # Save silhouette and cluster centers
    with open(os.path.join(out_dir, 'clustering_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f'k={k}\n')
        f.write(f'silhouette={sil:.6f}\n')
        f.write('cluster_centers:\n')
        np.savetxt(f, kmeans.cluster_centers_, fmt='%.6f')

    # Add labels to dataframe and save
    df_out = df.copy()
    df_out['kmeans_cluster'] = labels
    df_out.to_csv(os.path.join(out_dir, 'iris_with_clusters.csv'), index=False)

    print(f'Clustering completado. silhouette={sil:.3f}. Resultados en {out_dir}/')


def main():
    run_clustering()


if __name__ == '__main__':
    main()
