Instrucciones para ejecutar mnist_cnn.py

- Requisitos: Python 3.10 o 3.11 (TensorFlow no soporta versiones muy nuevas como 3.14). Crear un virtualenv con una versión compatible.

1) Crear y activar virtualenv (PowerShell):

```powershell
python -m venv .venv_tf
.\\.venv_tf\\Scripts\\Activate.ps1
```

2) Instalar dependencias:

```powershell
pip install --upgrade pip
pip install tensorflow numpy pandas matplotlib scikit-learn
```

3) Ejecutar el script (usa `mnist_test.csv` si está presente en el directorio):

```powershell
python mnist_cnn.py
```

Notas:
- Si no deseas cambiar la versión de Python local, puedes ejecutar el notebook/script en Google Colab (ya incluye TensorFlow compatible).
- El repositorio incluye un fallback `mnist_mlp_baseline.py` que usa `scikit-learn` y puede ejecutarse en el entorno actual sin TensorFlow.
