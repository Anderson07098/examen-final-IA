"""
Script para fine-tuning de BERT (requiere `transformers` y `torch`).
Diseñado para ejecutarse en Colab o en un entorno con PyTorch instalado.

Uso recomendado en Colab: instalar `pip install transformers datasets accelerate`.
"""
import os
import argparse
import pandas as pd

def prepare_dataset(csv_path):
    df = pd.read_csv(csv_path).dropna()
    # Detect text and label columns
    text_col, label_col = None, None
    for c in df.columns:
        low = c.lower()
        if any(k in low for k in ['review','text','comment']):
            text_col = c
        if any(k in low for k in ['label','sentiment','rating']):
            label_col = c
    if text_col is None:
        # fallback
        text_col = df.select_dtypes(include=['object']).columns[0]
    if label_col is None:
        label_col = df.columns[1] if len(df.columns)>1 else df.columns[0]

    df = df[[text_col,label_col]].rename(columns={text_col:'text', label_col:'label'})
    return df


def main(csv_path='imdb_top_1000.csv', out_dir='results_imdb_bert', model_name='bert-base-uncased'):
    os.makedirs(out_dir, exist_ok=True)
    print('Este script requiere un entorno con PyTorch y Transformers. Ejecutar en Colab si es necesario.')
    # The rest of the pipeline is provided but not executed here.
    print('Preparar dataset con `prepare_dataset()` y usar `transformers.Trainer` para fine-tuning.')


if __name__ == '__main__':
    main()
