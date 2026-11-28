"""
Grafica las curvas de aprendizaje de un experimento de fine-tuning.

Uso:
    python graficar_curvas.py resultados/resumen_experimento.json

El JSON debe contener una clave "historial" con registros que incluyan:
    epoca, perdida_train, perdida_val, exactitud_train, exactitud_val

Las métricas ausentes (por ejemplo, en historiales de experimentos antiguos)
se muestran como valores faltantes.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def cargar_historial(ruta_json):
    with open(ruta_json, "r", encoding="utf-8") as archivo:
        resumen = json.load(archivo)

    if "historial" not in resumen:
        raise KeyError("El archivo JSON no contiene la clave 'historial'.")

    historial = resumen["historial"]
    if not historial:
        raise ValueError("El historial está vacío.")

    return historial


def graficar_curvas(historial, ruta_salida):
    epocas = [registro["epoca"] for registro in historial]

    perdida_train = [registro.get("perdida_train") for registro in historial]
    perdida_val = [registro.get("perdida_val") for registro in historial]
    exactitud_train = [registro.get("exactitud_train") for registro in historial]
    exactitud_val = [registro.get("exactitud_val") for registro in historial]

    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))

    # Curvas de pérdida: la comparación principal para estudiar overfitting.
    ejes[0].plot(epocas, perdida_train, marker="o", label="Entrenamiento")
    if any(valor is not None for valor in perdida_val):
        ejes[0].plot(epocas, perdida_val, marker="o", label="Validación")
    ejes[0].set_title("Curvas de pérdida")
    ejes[0].set_xlabel("Época")
    ejes[0].set_ylabel("Pérdida (CrossEntropy)")
    ejes[0].set_xticks(epocas)
    ejes[0].grid(True, alpha=0.3)
    ejes[0].legend()

    # Curvas de exactitud: complementan la interpretación de las pérdidas.
    if any(valor is not None for valor in exactitud_train):
        ejes[1].plot(
            epocas, exactitud_train, marker="o", label="Entrenamiento"
        )
    if any(valor is not None for valor in exactitud_val):
        ejes[1].plot(
            epocas, exactitud_val, marker="o", label="Validación"
        )
    ejes[1].set_title("Curvas de exactitud")
    ejes[1].set_xlabel("Época")
    ejes[1].set_ylabel("Exactitud")
    ejes[1].set_ylim(0, 1.05)
    ejes[1].set_xticks(epocas)
    ejes[1].grid(True, alpha=0.3)
    ejes[1].legend()

    fig.suptitle("Curvas de aprendizaje", fontsize=14)
    fig.tight_layout()

    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_salida, dpi=160, bbox_inches="tight")
    print(f"Gráfico guardado en: {ruta_salida}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Grafica pérdida y exactitud de entrenamiento y validación."
    )
    parser.add_argument(
        "json",
        help="Ruta al JSON de resumen generado por finetune.py."
    )
    parser.add_argument(
        "--salida",
        default=None,
        help="Ruta de salida de la imagen PNG. Por defecto, junto al JSON."
    )
    args = parser.parse_args()

    ruta_json = Path(args.json)
    ruta_salida = (
        Path(args.salida)
        if args.salida
        else ruta_json.with_name(f"{ruta_json.stem}_curvas.png")
    )

    historial = cargar_historial(ruta_json)
    graficar_curvas(historial, ruta_salida)


if __name__ == "__main__":
    main()
