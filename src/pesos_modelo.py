"""Registra la informacion de los pesos preentrenados de un modelo timm.

Ejemplos:
    python pesos_info.py --modelo vit_small_patch16_224
    python pesos_info.py --modelo vit_small_patch16_224.augreg_in21k_ft_in1k
"""

import argparse
import json
import os

import timm

from comun import CARPETA_RESULTADOS


def obtener_info_pesos(nombre_modelo):
    # num_classes=0: no hace falta la cabeza para leer la configuracion
    modelo = timm.create_model(nombre_modelo, pretrained=True, num_classes=0)
    cfg = modelo.pretrained_cfg

    return {
        "modelo_solicitado": nombre_modelo,
        "arquitectura": cfg.get("architecture"),
        "etiqueta_pesos": cfg.get("tag"),
        "hf_hub_id": cfg.get("hf_hub_id"),
        "nombre_completo": cfg.get("name"),
        "tamano_entrada": list(cfg["input_size"]) if cfg.get("input_size") else None,
        "media": list(cfg["mean"]) if cfg.get("mean") else None,
        "desviacion": list(cfg["std"]) if cfg.get("std") else None,
        "interpolacion": cfg.get("interpolation"),
        "crop_pct": cfg.get("crop_pct"),
        "version_timm": timm.__version__,
        "pretrained_cfg_completo": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="vit_small_patch16_224",
                   help="Nombre del modelo en timm (puede incluir la etiqueta)")
    args = p.parse_args()

    info = obtener_info_pesos(args.modelo)

    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    nombre_archivo = args.modelo.replace("/", "_") + "_pesos.json"
    ruta = os.path.join(CARPETA_RESULTADOS, nombre_archivo)

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in info.items() if k != "pretrained_cfg_completo"},
                     indent=2, ensure_ascii=False))
    print(f"\nGuardado en {ruta}")


if __name__ == "__main__":
    main()