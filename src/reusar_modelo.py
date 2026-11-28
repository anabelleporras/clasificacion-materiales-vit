"""Evalua modelos YA entrenados sobre un conjunto nuevo, sin reentrenar.

Requiere un CSV con columnas ruta,clase (mismo formato que datos/splits/test.csv)
guardado en datos/splits/<nombre>.csv, con las mismas clases que clases.txt.

Ejemplos:
    python evaluar_nuevo.py --modo ft --split difuminado --modelo vit_small_patch16_224 --semilla 0
    python evaluar_nuevo.py --modo lp --split difuminado --modelo vit_small_patch16_224 --semilla 0
"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from comun import (CARPETA_RESULTADOS, DatasetMateriales, crear_modelo, elegir_dispositivo,
                   guardar_predicciones, leer_clases, leer_split, transformaciones)
from finetune import predecir
from linear_probe import extraer_rasgos


def evaluar_ft(args, clases, muestras, dispositivo):
    modelo = crear_modelo(args.modelo, num_clases=len(clases), preentrenado=False)
    pesos = os.path.join(CARPETA_RESULTADOS, f"ft_{args.modelo}_semilla{args.semilla}_mejor.pt")
    modelo.load_state_dict(torch.load(pesos, map_location=dispositivo))
    modelo.to(dispositivo)
    t_eval = transformaciones(modelo, entrenamiento=False)
    cargador = DataLoader(DatasetMateriales(muestras, t_eval), batch_size=args.lote,
                          shuffle=False, num_workers=args.num_workers)
    reales, predicciones = predecir(modelo, cargador, dispositivo)
    return reales, predicciones


def evaluar_lp(args, clases, muestras, dispositivo):
    cache = np.load(os.path.join(CARPETA_RESULTADOS, f"rasgos_{args.modelo}.npz"))
    with open(os.path.join(CARPETA_RESULTADOS, f"lp_{args.modelo}_semilla{args.semilla}_resumen.json"),
              encoding="utf-8") as f:
        c = json.load(f)["C"]
    escala = StandardScaler().fit(cache["X_train"])
    clf = LogisticRegression(C=c, max_iter=2000, random_state=args.semilla)
    clf.fit(escala.transform(cache["X_train"]), cache["y_train"])

    modelo = crear_modelo(args.modelo, num_clases=0, preentrenado=True)  # ViT congelado, pesos originales
    modelo.eval().to(dispositivo)
    t_eval = transformaciones(modelo, entrenamiento=False)
    X, y = extraer_rasgos(modelo, muestras, t_eval, dispositivo, args.lote, args.num_workers)
    return y.tolist(), clf.predict(escala.transform(X)).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modo", choices=["ft", "lp"], required=True)
    p.add_argument("--split", required=True, help="Nombre del CSV en datos/splits (sin .csv)")
    p.add_argument("--modelo", default="vit_small_patch16_224")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    dispositivo = elegir_dispositivo()
    clases = leer_clases()
    muestras = leer_split(args.split)
    print(f"Dispositivo: {dispositivo} | {len(muestras)} imagenes de '{args.split}'")

    reales, preds = (evaluar_ft if args.modo == "ft" else evaluar_lp)(args, clases, muestras, dispositivo)
    print(f"Exactitud={accuracy_score(reales, preds):.4f}  F1 macro={f1_score(reales, preds, average='macro'):.4f}")

    salida = os.path.join(CARPETA_RESULTADOS, f"nuevo_{args.modo}_{args.modelo}_semilla{args.semilla}_{args.split}_predicciones.csv")
    guardar_predicciones(salida, muestras, preds, clases)
    print(f"Predicciones guardadas en {salida}")


if __name__ == "__main__":
    main()