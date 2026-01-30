Ejercicio 2 - Respuestas teóricas

1) ¿Qué representa TF-IDF y por qué se usa en clasificación de texto?

- TF-IDF (Term Frequency - Inverse Document Frequency) es una ponderación que combina la frecuencia de un término en un documento (TF) con la rareza del término a lo largo del corpus (IDF). Un alto valor TF-IDF indica que el término es frecuente en ese documento y relativamente infrecuente en los demás.
- Se usa porque reduce la importancia de palabras muy comunes (stopwords) y destaca términos informativos que ayudan a discriminar clases.

2) ¿Qué limitación clave asume el modelo Naive Bayes al clasificar texto?

- Asume independencia condicional entre las características (palabras) dado la clase: que la presencia/contaje de una palabra es independiente de la de otra palabra, lo cual no es cierto en lenguaje natural.

3) ¿Cómo influye el suavizado (Laplace) en Naive Bayes de texto?

- El suavizado (p. ej. alpha=1 Laplace) evita probabilidades cero para palabras no vistas en el conjunto de entrenamiento de una clase, asignando una pequeña probabilidad no nula y mejorando la generalización.

4) ¿Por qué a menudo es conveniente normalizar las representaciones TF-IDF?

- La normalización (p. ej. L2) asegura que los vectores de documentos tengan la misma escala, evitando que documentos más largos dominen las similitudes o el aprendizaje; además mejora la estabilidad de clasificadores lineales y la comparación mediante coseno.
