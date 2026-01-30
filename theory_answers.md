Respuestas teóricas

1) ¿Qué supuestos básicos hace Naive Bayes sobre las características?

- Supone independencia condicional entre características dado la clase (cada característica es independiente de las demás una vez conocida la clase).
- Para Gaussian Naive Bayes además se asume que las características numéricas siguen una distribución normal (gaussiana) dentro de cada clase.

2) ¿Cómo se interpreta el parámetro de regularización (C) en la regresión logística?

- `C` es el inverso de la fuerza de regularización: valores pequeños de `C` implican regularización fuerte (más penalización), valores grandes reducen la penalización.
- La regularización evita sobreajuste; L1 tiende a producir soluciones dispersas (selección de variables), L2 distribuye la penalización entre pesos.

3) ¿En qué se diferencia un modelo de bosque aleatorio (bagging) de uno de boosting (por ejemplo, XGBoost)?

- Bagging (Random Forest): entrena múltiples modelos independientes (árboles) en subconjuntos de datos/feature bootstrap y promedia sus predicciones; reduce varianza.
- Boosting (XGBoost): entrena modelos secuencialmente, cada nuevo modelo corrige errores del anterior; combina modelos débiles en uno fuerte y reduce sesgo y/o varianza dependiendo de la configuración.

4) ¿Cómo ayuda la validación cruzada a estimar el desempeño real del modelo?

- Divide los datos en múltiples particiones y evalúa el modelo en pliegues no vistos, proveyendo una estimación más estable y menos sesgada del rendimiento que una sola partición train/test.
- Permite detectar variabilidad del modelo según la muestra y ayuda a elegir hiperparámetros más robustos.
