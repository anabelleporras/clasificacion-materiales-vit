"""Diagnostico de overfitting para el modelo base (linear probing).
Genera:
  - lp_<modelo>_semilla<N>_diagnostico.png   (perdida y exactitud vs. C)
  - lp_<modelo>_semilla<N>_diagnostico.json  (valores numericos)
  - con --curva-aprendizaje, ademas:
    lp_<modelo>_semilla<N>_curva_aprendizaje.png

Ejemplos:
    python linear_probe_diagnostico.py --modelo vit_small_patch16_224
    python linear_probe_diagnostico.py --modelo vit_small_patch16_224 --curva-aprendizaje
"""

import argparse
import json
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # permite guardar PNG sin pantalla (servidores)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from comun import (CARPETA_RESULTADOS, DatasetMateriales, crear_modelo, elegir_dispositivo,  # noqa: E402
                   fijar_semilla, leer_clases, leer_split, transformaciones)

VALORES_C = (0.001, 0.01, 0.1, 1.0, 10.0)
FRACCIONES = (0.1, 0.25, 0.5, 0.75, 1.0)


@torch.no_grad()
def extraer_rasgos(modelo, muestras, transformacion, dispositivo, lote, num_workers):
    cargador = DataLoader(DatasetMateriales(muestras, transformacion), batch_size=lote,
                          shuffle=False, num_workers=num_workers)
    rasgos, etiquetas = [], []
    for imagenes, ys in tqdm(cargador, desc="  extrayendo", leave=False):
        rasgos.append(modelo(imagenes.to(dispositivo)).float().cpu().numpy())
        etiquetas.append(ys.numpy())
    return np.concatenate(rasgos), np.concatenate(etiquetas)


def cargar_rasgos(args, dispositivo):
    """Lee los rasgos del cache; si no existe, los extrae igual que linear_probe.py."""
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    cache = os.path.join(CARPETA_RESULTADOS, f"rasgos_{args.modelo}.npz")

    if os.path.exists(cache):
        print(f"Usando rasgos guardados en {cache}")
        return dict(np.load(cache))

    splits = {nombre: leer_split(nombre) for nombre in ("train", "val", "test")}
    modelo = crear_modelo(args.modelo, num_clases=0, preentrenado=not args.sin_preentrenar)
    modelo.eval().to(dispositivo)
    transformacion = transformaciones(modelo, entrenamiento=False)
    datos = {}
    inicio = time.time()
    for nombre, muestras in splits.items():
        print(f"Extrayendo rasgos de {nombre} ({len(muestras)} imagenes)...")
        datos[f"X_{nombre}"], datos[f"y_{nombre}"] = extraer_rasgos(
            modelo, muestras, transformacion, dispositivo, args.lote, args.num_workers)
    np.savez(cache, **datos)
    print(f"Rasgos guardados en {cache} ({time.time() - inicio:.0f} s)")
    return datos


def medir(clf, X_train, y_train, X_val, y_val):
    """Solo medicion: no altera el modelo ni la seleccion de C."""
    p_train, p_val = clf.predict_proba(X_train), clf.predict_proba(X_val)
    return {
        "perdida_train": log_loss(y_train, p_train, labels=clf.classes_),
        "perdida_val": log_loss(y_val, p_val, labels=clf.classes_),
        "exactitud_train": accuracy_score(y_train, clf.classes_[p_train.argmax(axis=1)]),
        "exactitud_val": accuracy_score(y_val, clf.classes_[p_val.argmax(axis=1)]),
    }


def barrido_c(X_train, y_train, X_val, y_val, semilla):
    historial = []
    mejor_c, mejor_acc = None, -1.0
    for c in VALORES_C:
        clf = LogisticRegression(C=c, max_iter=2000, random_state=semilla)
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            clf.fit(X_train, y_train)
        convergio = not any(issubclass(a.category, ConvergenceWarning) for a in avisos)

        m = medir(clf, X_train, y_train, X_val, y_val)
        m.update({"C": c, "convergio": convergio})
        historial.append(m)
        print(f"  C={c:<6} exactitud val={m['exactitud_val']:.4f} | "
              f"perdida train={m['perdida_train']:.4f} val={m['perdida_val']:.4f}"
              f"{'' if convergio else '  (no convergio)'}")
        if m["exactitud_val"] > mejor_acc:  # mismo criterio que linear_probe.py
            mejor_c, mejor_acc = c, m["exactitud_val"]
    return historial, mejor_c, mejor_acc


def submuestra_por_clase(y, fraccion, rng):
    """Indices de una fraccion del train conservando al menos 1 muestra por clase."""
    indices = []
    for clase in np.unique(y):
        idx = np.flatnonzero(y == clase)
        n = max(1, int(round(fraccion * len(idx))))
        indices.append(rng.choice(idx, size=n, replace=False))
    return np.sort(np.concatenate(indices))


def curva_aprendizaje(X_train, y_train, X_val, y_val, c, semilla):
    rng = np.random.default_rng(semilla)
    resultados = []
    for f in FRACCIONES:
        idx = np.arange(len(y_train)) if f == 1.0 else submuestra_por_clase(y_train, f, rng)
        clf = LogisticRegression(C=c, max_iter=2000, random_state=semilla)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_train[idx], y_train[idx])
        m = medir(clf, X_train[idx], y_train[idx], X_val, y_val)
        m.update({"fraccion": f, "n_train": int(len(idx))})
        resultados.append(m)
        print(f"  {f:>4.0%} (n={len(idx):<6}) perdida train={m['perdida_train']:.4f} "
              f"val={m['perdida_val']:.4f}")
    return resultados


def graficar_barrido(historial, mejor_c, titulo, ruta_png):
    cs = [h["C"] for h in historial]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    ax[0].plot(cs, [h["perdida_train"] for h in historial], "o-", label="train")
    ax[0].plot(cs, [h["perdida_val"] for h in historial], "s-", label="validación")
    ax[0].set_ylabel("Pérdida (entropía cruzada)")
    ax[0].set_title("Pérdida vs. C")

    ax[1].plot(cs, [h["exactitud_train"] for h in historial], "o-", label="train")
    ax[1].plot(cs, [h["exactitud_val"] for h in historial], "s-", label="validación")
    ax[1].set_ylabel("Exactitud")
    ax[1].set_title("Exactitud vs. C")

    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("C (mayor C = menos regularización)")
        a.axvline(mejor_c, color="gray", linestyle="--", alpha=0.7,
                  label=f"C elegido = {mejor_c}")
        a.grid(alpha=0.3)
        a.legend()

    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def graficar_curva(resultados, c, titulo, ruta_png):
    n = [r["n_train"] for r in resultados]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    ax[0].plot(n, [r["perdida_train"] for r in resultados], "o-", label="train")
    ax[0].plot(n, [r["perdida_val"] for r in resultados], "s-", label="validación")
    ax[0].set_ylabel("Pérdida (entropía cruzada)")
    ax[0].set_title("Pérdida vs. tamaño del entrenamiento")

    ax[1].plot(n, [r["exactitud_train"] for r in resultados], "o-", label="train")
    ax[1].plot(n, [r["exactitud_val"] for r in resultados], "s-", label="validación")
    ax[1].set_ylabel("Exactitud")
    ax[1].set_title("Exactitud vs. tamaño del entrenamiento")

    for a in ax:
        a.set_xlabel("Imágenes de entrenamiento")
        a.grid(alpha=0.3)
        a.legend()

    fig.suptitle(f"{titulo} (C = {c})")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="vit_small_patch16_224", help="Nombre del modelo en timm")
    p.add_argument("--lote", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--curva-aprendizaje", action="store_true",
                   help="Ademas, grafica la perdida vs. tamano del entrenamiento (con el C elegido)")
    p.add_argument("--sin-preentrenar", action="store_true",
                   help="Solo para probar el codigo sin descargar pesos")
    args = p.parse_args()

    fijar_semilla(args.semilla)
    dispositivo = elegir_dispositivo()
    clases = leer_clases()
    print(f"Dispositivo: {dispositivo} | modelo: {args.modelo} | clases: {len(clases)}")

    datos = cargar_rasgos(args, dispositivo)

    escala = StandardScaler().fit(datos["X_train"])
    X_train, X_val = (escala.transform(datos[f"X_{n}"]) for n in ("train", "val"))
    y_train, y_val = datos["y_train"], datos["y_val"]

    print("Barrido de C (medicion de perdida y exactitud):")
    historial, mejor_c, mejor_acc = barrido_c(X_train, y_train, X_val, y_val, args.semilla)
    print(f"C elegido (por exactitud en validacion): {mejor_c} ({mejor_acc:.4f})")

    base = os.path.join(CARPETA_RESULTADOS, f"lp_{args.modelo}_semilla{args.semilla}")
    titulo = f"Linear probing – {args.modelo} (semilla {args.semilla})"

    ruta_png = base + "_diagnostico.png"
    graficar_barrido(historial, mejor_c, titulo, ruta_png)

    resumen = {"modelo": args.modelo, "semilla": args.semilla, "C_elegido": mejor_c,
               "exactitud_val": mejor_acc, "barrido_c": historial}

    if args.curva_aprendizaje:
        print(f"Curva de aprendizaje con C={mejor_c}:")
        curva = curva_aprendizaje(X_train, y_train, X_val, y_val, mejor_c, args.semilla)
        resumen["curva_aprendizaje"] = curva
        ruta_curva = base + "_curva_aprendizaje.png"
        graficar_curva(curva, mejor_c, titulo, ruta_curva)
        print(f"Grafica guardada en {ruta_curva}")

    with open(base + "_diagnostico.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2)

    print(f"Grafica guardada en {ruta_png}")
    print(f"Valores guardados en {base}_diagnostico.json")


if __name__ == "__main__":
    main()
