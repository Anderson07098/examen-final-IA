Fine-tuning BERT — Respuestas teóricas

- ¿Qué es BERT y cómo aprovecha el aprendizaje previo?
  - BERT (Bidirectional Encoder Representations from Transformers) es un modelo de lenguaje basado en Transformers entrenado en tareas de lenguaje no supervisado (Masked Language Modeling y Next Sentence Prediction). Aprovecha el preentrenamiento proporcionando representaciones transferibles que capturan contexto bidireccional; el fine-tuning adapta estas representaciones a tareas específicas con pocas epocas y datos limitados.

- ¿En qué se diferencia BERT de modelos generativos como GPT?
  - BERT es un encoder bidireccional diseñado para tareas discriminativas y de comprensión; GPT es un decoder unidireccional autoregresivo orientado a generación de texto. BERT usa máscara y atención bidireccional; GPT genera token por token en orden.

- ¿Qué ventajas tiene usar un modelo preentrenado frente a entrenar desde cero?
  - Menor necesidad de datos y tiempo de entrenamiento, mejores representaciones iniciales, rendimiento superior en tareas con pocos datos, y posibilidad de transfer learning.

- ¿Para qué sirve la tokenización y máscara de atención en BERT?
  - Tokenización (WordPiece) segmenta texto en subpalabras para manejar vocabularios y OOV. La máscara de atención indica qué posiciones deben ser atendidas (p. ej. padding) y la máscara de tokens en preentrenamiento evita que el modelo vea las palabras objetivo.
