# Clasificación de materiales con ViT: sondeo lineal vs. ajuste fino completo

Código, resultados y documentos del proyecto de investigación del curso CI-0129 Inteligencia Artificial (II-2026), Universidad de Costa Rica.

**Pregunta de investigación:** ¿En qué medida el ajuste fino de un Vision Transformer preentrenado mejora el desempeño en la clasificación de roca, madera y metal a partir de imágenes, en comparación con el sondeo lineal de sus rasgos preentrenados?

Se compara un mismo ViT-Small (`vit_small_patch16_224` de `timm`, pesos `augreg_in21k_ft_in1k`) en dos estrategias:

- **Modelo base (sondeo lineal / *linear probing*):** el ViT queda congelado y solo se entrena una regresión logística sobre sus rasgos.
- **Modelo ajustado (ajuste fino completo):** se entrenan todas las capas del ViT.

## Resultados

Sobre las 750 imágenes de prueba:

| Métrica | Sondeo lineal | Ajuste fino (3 semillas) |
| --- | --- | --- |
| Exactitud | 86.13 % | 94.18 ± 0.50 % |
| F1 macro | 86.15 % | 94.19 ± 0.51 % |
| Imágenes mal clasificadas | 104 | 41 a 48 |

Detalle del ajuste fino por semilla:

| Semilla | Mejor época | Exactitud en validación | Exactitud en prueba | F1 macro en prueba |
| --- | --- | --- | --- | --- |
| 0 | 5 | 96.53 % | 94.40 % | 94.41 % |
| 1 | 3 | 96.53 % | 93.60 % | 93.60 % |
| 2 | 3 | 96.80 % | 94.53 % | 94.54 % |

Exhaustividad (*recall*) por material:

| Material | Sondeo lineal | Ajuste fino (semilla 0) |
| --- | --- | --- |
| Metal | 84.0 % | 92.8 % |
| Roca (`stone`) | 92.4 % | 96.0 % |
| Madera (`wood`) | 82.0 % | 94.4 % |

La diferencia entre el sondeo lineal y cada corrida del ajuste fino fue significativa según la prueba de McNemar (p < 0.001). La principal confusión en el sondeo lineal es entre metal y madera, y el ajuste fino la reduce. Estos resultados corresponden a tres materiales, una sola partición de MINC-2500 e imágenes de prueba con la misma distribución que las de entrenamiento; las limitaciones se discuten en el artículo.

## Estructura del repositorio

```
├── docs/
│   ├── Investigation_IA.pdf     Artículo
│   ├── Investigation_IA.zip     Fuentes LaTeX del artículo
│   └── Presentacion_IA.html     Presentación
├── src/
│   ├── *.py                     Código del experimento
│   ├── requirements.txt
│   ├── datos/splits/            Clases y listas de entrenamiento, validación y prueba
│   └── resultados/              Predicciones, resúmenes y gráficas
└── EQUIPO.txt                   Equipo y versiones usadas en los experimentos
```

| Archivo en `src/` | Qué hace |
| --- | --- |
| `preparar_datos.py` | Elige los materiales de MINC-2500 y crea las listas en `datos/splits/` |
| `linear_probe.py` | Modelo base: extrae los rasgos del ViT congelado una sola vez y entrena una regresión logística |
| `finetune.py` | Modelo ajustado: entrena todo el ViT con AdamW, parada temprana y *checkpoints* |
| `evaluar.py` | Exactitud, F1 macro, matrices de confusión y prueba de McNemar |
| `linear_probe_diagnostico.py` | Pérdida y exactitud según `C` para revisar el sobreajuste del sondeo lineal |
| `graficar_curvas.py` | Curvas de pérdida y exactitud por época del ajuste fino |
| `reusar_modelo.py` | Evalúa un modelo ya entrenado sobre otro conjunto de imágenes, sin reentrenar |
| `pesos_modelo.py` | Registra la información de los pesos preentrenados |
| `comun.py` | Funciones compartidas (dispositivo, semillas, datos, transformaciones, modelo) |

## Datos

Se usa [MINC-2500](http://minc.cs.cornell.edu/) con las clases `metal`, `stone` y `wood`, en su partición oficial 1:

| Conjunto | Por clase | Total |
| --- | --- | --- |
| Entrenamiento | 2125 | 6375 |
| Validación | 125 | 375 |
| Prueba | 250 | 750 |

Las imágenes no están incluidas en el repositorio.

> Los CSV de `datos/splits/` guardan rutas absolutas del equipo donde se hicieron los experimentos. Para correr el código en otra máquina hay que generarlos de nuevo con `preparar_datos.py`.

## Reproducir el experimento

El código elige solo el dispositivo: GPU NVIDIA (`cuda`), GPU de Apple (`mps`) o CPU.

> **Cuidado:** al volver a correr los scripts se sobrescriben los archivos de `src/resultados/` y `src/datos/splits/`. Si quieren conservar los resultados publicados, trabajen en una copia del repositorio.

**Todos los comandos se ejecutan desde la carpeta `src/`.**

### 1. Instalar (una sola vez)

Usen Python 3.10 o más reciente (los experimentos usaron 3.12.3).

```bash
cd src
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "from comun import elegir_dispositivo; print(elegir_dispositivo())"
```

El último comando muestra el dispositivo que se va a usar.

### 2. Preparar los datos

Descarguen `minc-2500.tar.gz` desde la página del dataset y descomprímanlo. Adentro deben estar las carpetas `images/` y `labels/`.

```bash
python preparar_datos.py --minc ~/Downloads/minc-2500
```

Debe reportar 6375, 375 y 750 imágenes.

### 3. Prueba rápida (opcional, ≈ 5 % de los datos)

Sirve para verificar que todo funciona y medir cuánto tarda una época. Háganla en una copia del repositorio.

```bash
python preparar_datos.py --minc ~/Downloads/minc-2500 --fraccion 0.05
python linear_probe.py
python finetune.py --epocas 1 --semilla 0
```

Antes de la corrida completa, vuelvan a ejecutar el paso 2 y borren `resultados/rasgos_*.npz`.

### 4. Modelo base (sondeo lineal)

```bash
python linear_probe.py
python linear_probe_diagnostico.py
```

Se prueban `C` = 0.001, 0.01, 0.1, 1 y 10 y se elige el de mayor exactitud en validación (en el experimento, 0.001).

> Los rasgos se guardan en `resultados/rasgos_<modelo>.npz`. Si cambian los datos, borren ese archivo para que se vuelvan a calcular.

### 5. Modelo ajustado (ajuste fino completo)

Los valores del experimento **no son los predeterminados** del script, así que hay que indicarlos:

```bash
for s in 0 1 2; do
  python finetune.py --semilla $s --lr 1e-5 --decaimiento 1.0
done
```

| Parámetro | Valor del experimento | Predeterminado del script |
| --- | --- | --- |
| Tasa de aprendizaje (`--lr`) | 1e-5 | 3e-5 |
| Decaimiento de pesos (`--decaimiento`) | 1.0 | 0.05 |
| Tamaño de lote (`--lote`) | 16 | 16 |
| Épocas máximas (`--epocas`) | 10 | 10 |
| Parada temprana (`--paciencia`) | 3 | 3 |

El calendario de la tasa de aprendizaje es de coseno. En el entrenamiento se aplican recortes aleatorios y volteo horizontal; no se altera el color ni el brillo porque son pistas del material.

Si se interrumpe un entrenamiento, repitan el mismo comando agregando `--reanudar`. Para que el equipo no se suspenda, antepongan `caffeinate -i` (macOS) o `systemd-inhibit --what=idle:sleep` (Linux) al comando de Python.

Las curvas de cada corrida se generan con:

```bash
python graficar_curvas.py resultados/ft_vit_small_patch16_224_semilla0_resumen.json
```

### 6. Evaluar

```bash
python evaluar.py --base resultados/lp_*_predicciones.csv \
                  --ajustado resultados/ft_*_predicciones.csv
```

Muestra la exactitud y el F1 macro de cada corrida, el promedio ± desviación estándar entre semillas, el reporte por material y la prueba de McNemar. Guarda `confusion_base.png` y `confusion_ajustado.png` (la del ajuste fino corresponde a la primera corrida, semilla 0).

## Evaluar otras imágenes (opcional)

`reusar_modelo.py` aplica un modelo ya entrenado a un CSV con columnas `ruta,clase` guardado en `datos/splits/<nombre>.csv`:

```bash
python reusar_modelo.py --modo ft --split <nombre> --semilla 0
python reusar_modelo.py --modo lp --split <nombre> --semilla 0
```

El modo `ft` necesita el archivo `_mejor.pt` de esa semilla; el modo `lp` necesita los rasgos `.npz` y el resumen del sondeo lineal. Ni los pesos entrenados ni los rasgos están en el repositorio.

Los archivos `nuevo_*_difuminado_predicciones.csv` son una prueba exploratoria con 12 imágenes difuminadas; no forman parte de los resultados reportados arriba, y esas imágenes y su CSV de entrada no están incluidos.

## Archivos de resultados

En `src/resultados/`, `lp` es sondeo lineal y `ft` es ajuste fino:

| Patrón | Contenido |
| --- | --- |
| `*_predicciones.csv` | Etiqueta real y predicción de cada imagen |
| `*_resumen.json` | Métricas (y el historial por época en `ft`) |
| `ft_*_resumen_curvas.png` | Curvas de entrenamiento y validación |
| `lp_*_diagnostico.{json,png}` | Barrido de `C` |
| `confusion_*.png` | Matrices de confusión |
| `vit_small_patch16_224_pesos.json` | Información de los pesos preentrenados |
| `terminal_outputs.txt` | Salida de terminal de corridas anteriores con `lr` = 3e-5; **no** corresponde a los resultados finales |

## Entorno de los experimentos

GPU NVIDIA T400 de 4 GB, Intel Xeon W-2235, 31 GiB de RAM; Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2), `timm` 1.0.31 y scikit-learn 1.9.1. La extracción de rasgos del sondeo lineal tardó unos 130 s y cada época del ajuste fino, alrededor de 400 s.

Las semillas se fijan, pero no se fuerzan operaciones deterministas, por lo que al repetir el ajuste fino los números pueden variar ligeramente.

## Opciones útiles

| Situación | Qué hacer |
| --- | --- |
| Error de memoria en la GPU | Bajen el lote: `--lote 8` |
| Una operación no está implementada en MPS | Corran con `PYTORCH_ENABLE_MPS_FALLBACK=1 python finetune.py ...` |
| Usar otro modelo | `--modelo <nombre de timm>`, el mismo en todos los scripts |
| Usar otros materiales | `python preparar_datos.py --minc ... --clases wood stone fabric ...` |

Para que la comparación sea justa, el modelo base y el ajustado deben usar el mismo `--modelo` y los mismos `datos/splits/`.

## Autores

Samir Caro, Anabelle Porras y Luis Valverde — ECCI, Universidad de Costa Rica.
