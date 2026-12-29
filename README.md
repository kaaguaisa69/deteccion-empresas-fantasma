# Detección de empresas fantasmas en redes de facturación electrónica

Código del trabajo de titulación de Ingeniería en Sistemas de Información (Universidad Central del
Ecuador). El repositorio implementa un análisis comparativo entre Machine Learning tradicional,
analítica de grafos y Redes Neuronales de Grafos (GNN) para detectar empresas fantasmas en una red
sintética de facturación electrónica.

## Objetivo

Comparar en igualdad de condiciones tres enfoques de detección de empresas fantasmas: modelos tabulares
con variables transaccionales, los mismos modelos enriquecidos con métricas estructurales de la red y
GNN que aprenden directamente de la estructura del grafo de facturación.

## Grupos experimentales

| Grupo | Modelos | Información usada |
|-------|---------|-------------------|
| G1 | Random Forest, XGBoost | Variables transaccionales por empresa |
| G2 | Random Forest, XGBoost | Variables transaccionales + 9 métricas estructurales (PageRank, clustering, triángulos, número de núcleo, tamaño y densidad de la comunidad, reciprocidad, componente fuertemente conexa, representante compartido) |
| G3 | GraphSAGE, GAT | Grafo heterogéneo de facturación y representación, con las variables de G1 como atributos de nodo |
| Control | MLP | Variables de G1, sin red |

Los grupos se entrenan y evalúan sobre exactamente las mismas particiones de empresas.

**Métrica principal:** AUC-PR (average precision).
**Métricas complementarias:** F1, precisión, exhaustividad (recall), tasa de falsos positivos (FPR),
precision@k y AUC-ROC.

## Estructura

```
configs/              parámetros de dataset, modelos y experimentos (YAML)
data/                 datos generados (excluido de git)
src/efd/
  data.py             ExperimentData: vista tabular y vista de grafo alineadas por nodo
  network.py          InvoiceNetwork: tablas de contribuyentes, facturas y representantes
  registry.py         registro genérico de componentes por nombre
  reproducibility.py  control de semillas
  generation/         generador de la red sintética de facturación
  graph/              construcción del grafo y métricas estructurales
  features/           variables tabulares (G1) y estructurales (G2)
  models/             interfaz BaseDetector, registro e implementaciones
  evaluation/         particiones, métricas y política de umbral
  explainability/     SHAP (G1/G2) y GNNExplainer (G3), y evaluación técnica de las explicaciones
  elliptic*.py        validación externa con el conjunto Elliptic
  experiments/        orquestador y registro de ejecuciones
results/runs/         una carpeta por ejecución (excluida de git)
scripts/              utilidades de apoyo (configuraciones de sensibilidad, mediciones)
tests/                pruebas con pytest
docs/architecture.md  decisiones de diseño y su justificación
docs/generator_design.md  diseño de la red sintética de facturación
docs/features_design.md   diseño de variables, grafo, modelos tabulares y orquestador
```

## Instalación

Requiere Python 3.11 o superior. Los resultados se obtienen con el entorno de referencia: Python 3.13.14 y las
versiones exactas de `requirements.txt`. El generador solo reproduce el mismo escenario con las mismas versiones
(ver [docs/generator_design.md](docs/generator_design.md#reproducibilidad)).

```bash
python -m venv .venv          # con Python 3.13.14
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
```

### Dos entornos: CPU y GPU

| Entorno | Archivo | Cuándo usarlo |
|---|---|---|
| `.venv` (CPU) | `requirements.txt` | Entorno de referencia: pruebas, generador, G1/G2 y todas las corridas de H1 (G3 y MLP en `device: cpu`, el valor por defecto). |
| `.venv-gpu` | `requirements-gpu.txt` | Solo corridas de las redes neuronales con `device: cuda` en `model.params` del YAML (requiere GPU NVIDIA). |

Las versiones son las mismas salvo `torch` (`2.15.0` frente a `2.15.0+cu132`). Dentro de una misma comparación,
todos los modelos se ejecutan en el mismo dispositivo y entorno: los resultados en CPU y en GPU no se mezclan, y
los de GPU pueden diferir de los de CPU. `metrics.json` guarda el `device` de la corrida. Los escenarios
sintéticos se generan siempre con `.venv` (el generador solo reproduce el mismo escenario con las versiones
de `requirements.txt`).

```bash
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements-gpu.txt
.venv-gpu\Scripts\pip install -e . --no-deps
```

## Uso

Ejecutar las pruebas:

```bash
pytest
```

Generar un escenario de la red sintética (por defecto, el escenario base: 40 000 contribuyentes,
prevalencia 1 %, camuflaje medio, semilla 42):

```bash
python -m efd.generation --config configs/generator.yaml
```

El escenario se escribe en `data/synthetic/<escenario>/` (`taxpayers.parquet`, `invoices.parquet`,
`representatives.parquet` y `metadata.json`). Antes de escribirlo, el generador ejecuta las validaciones
de realismo e integridad de [docs/generator_design.md](docs/generator_design.md) y se detiene si alguna
falla. Los valores de `configs/generator.yaml` que no provienen de una fuente están marcados como
"supuesto de diseño".

Ejecutar un experimento (requiere haber generado antes su escenario):

```bash
python -m efd.experiments --config configs/experiments/rf_g1_prev1_medio.yaml
```

Cada archivo de `configs/experiments/` define un escenario, un grupo de variables (`G1` o `G2`), un
modelo, el número de particiones y una lista de semillas. El comando imprime el resumen de métricas y
guarda la corrida en `results/runs/<AAAAMMDD-HHMMSS>_<experimento>/`: configuración, escenario,
particiones, métricas por pliegue y su resumen, predicciones de prueba y versiones de las librerías. Las
variables y la forma de evaluar están descritas en [docs/features_design.md](docs/features_design.md).

### Estado de la implementación

Todo está implementado y probado con `pytest`:

- los contratos (`ExperimentData`, `InvoiceNetwork`, `BaseDetector`, `BaseExplainer`) y los registros por nombre;
- el generador de la red sintética, las variables de G1 y G2 y la vista de grafo heterogénea para G3;
- los modelos Random Forest, XGBoost, MLP, GraphSAGE y GAT (`src/efd/models/`);
- las métricas, las particiones, la política de umbral, el ajuste de hiperparámetros y el orquestador;
- los explicadores SHAP y GNNExplainer, con la evaluación técnica de las explicaciones;
- la validación externa sobre Elliptic y los análisis estadísticos (Friedman, Wilcoxon con corrección de Holm).

## Reproducción

El entorno de referencia es Python 3.13.14 con numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.2.0,
PyTorch 2.15.0, PyTorch Geometric 2.8.1, NetworkX 3.7 y SHAP 0.51.0 (versiones exactas en `requirements.txt`).
Las corridas con GPU usan `requirements-gpu.txt`, que solo cambia la versión de PyTorch (`2.15.0+cu132`). Los
escenarios sintéticos solo se reproducen con estas versiones.

Cada corrida guarda en `run_info.json` el commit con que se ejecutó. Las siete corridas del escenario base
(`*_v2_ajuste`) se ejecutaron con el commit `188ce6e597e62a3a37354443d3b9ca63f86bf148`; las 63 del análisis de
sensibilidad, con `eb952b2df4a3e091e37100086662e091e398124e`; y las 21 de Elliptic, con
`77ca66e5258bdb56d650d03da52b1c981cf9d142`.

Desde la raíz del repositorio, con el entorno de referencia activado:

1. Instalar y comprobar el código:

   ```bash
   pip install -r requirements.txt
   pip install -e . --no-deps
   pytest
   ```

2. Generar el escenario base (`data/synthetic/prev1_medio_s42`) y los ocho escenarios del análisis de
   sensibilidad:

   ```bash
   python -m efd.generation --config configs/generator.yaml
   python -m efd.generation --config configs/generator_h4/<escenario>.yaml
   ```

3. Ejecutar las corridas. Cada modelo tiene su configuración en `configs/experiments/` (escenario base) y en
   `configs/experiments/h4/` (sensibilidad); las redes neuronales de la sensibilidad se ejecutan con el entorno de
   GPU:

   ```bash
   python -m efd.experiments --config configs/experiments/<experimento>.yaml
   ```

4. Ejecutar la validación externa (requiere los archivos del conjunto Elliptic en `data/elliptic/`), la
   explicabilidad y los análisis estadísticos, que escriben sus informes en `results/`:

   ```bash
   python -m efd.elliptic_experiment --model "<modelo>" --device cpu
   python -m efd.explainability.shap_run
   python -m efd.explainability.h3_technical
   python -m efd.experiments.analysis
   python -m efd.experiments.analysis_h
   python -m efd.experiments.analysis_h4
   python -m efd.elliptic_analysis
   ```

   Los valores de `--model` son `RF G1`, `XGBoost G1`, `MLP G1`, `RF G2`, `XGBoost G2`, `GraphSAGE G3` y
   `GAT G3`. Los datos y los informes de `results/` no se versionan.

## Arquitectura

- **Un único contenedor de datos.** `ExperimentData` reúne la vista tabular y la vista de grafo de la
  misma población de empresas, alineadas por posición de nodo.
- **Particiones compartidas.** `evaluation/splits.py` genera un k-fold estratificado sobre nodos, con
  validación interna, a partir solo de las etiquetas y la semilla. Todos los grupos usan esos índices.
- **Interfaz común de detectores.** `BaseDetector` define `fit(data, train_idx, val_idx)` y
  `predict_proba(data, idx)`; los tabulares leen la vista tabular y los de grafo la vista de grafo.
- **Umbral elegido en validación.** Por defecto, el que maximiza F1; se aplica sin cambios en prueba.
- **Registro por nombre.** Modelos, métricas, políticas de umbral, variables y explicadores se
  seleccionan desde el YAML; agregar uno no exige modificar el orquestador ni el evaluador.
- **Una carpeta por ejecución.** Configuración, semilla, particiones, métricas y versiones quedan
  guardadas junto a los resultados.

La justificación de cada decisión y la forma en que se cumplen los principios de diseño están en
[docs/architecture.md](docs/architecture.md).
