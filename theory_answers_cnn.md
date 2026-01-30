Redes Neuronales Convolucionales — Respuestas teóricas

- Ventajas de capas convolucionales frente a redes densas:
  - Invariancia espacial local: las convoluciones comparten pesos, capturando patrones locales (bordes, texturas) independientemente de su posición.
  - Menor número de parámetros: al compartir kernels y usar conexiones locales, las CNNs son más eficientes que capas densas sobre imágenes completas.
  - Jerarquía de características: capas profundas construyen representaciones de alta complejidad a partir de características simples.

- Composición de una operación de convolución en una CNN:
  - Un kernel (filtro) desliza sobre la entrada; en cada posición se realiza un producto punto entre el kernel y la región receptiva de la entrada.
  - Se suman sesgos y se aplica una función de activación (por ejemplo ReLU).
  - Parámetros de la operación: tamaño del kernel, stride, padding, número de filtros.

- Estrategias de regularización/complejidad en CNNs:
  - Dropout en capas densas (y ocasionalmente en convolucionales): apaga unidades aleatoriamente.
  - Data augmentation: rotaciones, desplazamientos, zoom, flips para aumentar robustez y tamaño efectivo del dataset.
  - Early stopping y callbacks para evitar sobreentrenamiento.
  - L2 weight decay y Batch Normalization para estabilizar y regularizar el entrenamiento.

- ¿Cómo evitar el sobreajuste en redes profundas?
  - Recopilar más datos o usar augmentation.
  - Regularización (dropout, L2), reducción de capacidad del modelo, early stopping.
  - Transfer learning / fine-tuning desde un modelo preentrenado.
  - Validación cruzada o mantener un conjunto de validación para monitorizar generalización.
