Ejercicio 3 — Clustering Iris

- Objetivo: aplicar K-Means (k=3) y PCA para visualizar agrupamientos. Evaluar con Silhouette.
- Interpretación: valores de silhouette cercanos a 1 indican clusters bien separados; cerca de 0 indican solapamiento; negativos indican asignaciones incorrectas.
- Elección de k: usar método del codo (inercia) y silhouette para elegir k óptimo; en Iris se espera k=3 (tres especies).
- PCA: reduce dimensionalidad preservando varianza; útil para visualización 2D/3D; no altera etiquetas de cluster, solo proyecta.

Archivos generados por el script:
- `results_iris/kmeans_pca2.png`: scatter en 2D sobre las dos primeras componentes.
- `results_iris/kmeans_pca3_projections.png`: tres proyecciones 2D de la PCA-3.
- `results_iris/clustering_summary.txt`: silhouette y centros de cluster.
- `results_iris/iris_with_clusters.csv`: datos originales con columna `kmeans_cluster`.
