# Arquitectura

Este documento describe las decisiones de diseño del repositorio y su justificación. Las decisiones se
agrupan según el criterio que las motiva: comparación justa entre grupos, trazabilidad,
reproducibilidad, análisis de sensibilidad y simplicidad. Al final se detalla cómo se cumple cada
principio de diseño.

## Flujo de un experimento

```
configs/generator.yaml ──► python -m efd.generation ──► data/synthetic/<escenario>/
                                                                 │
configs/experiments/<experimento>.yaml ──► python -m efd.experiments
                                                                 │
        para cada semilla:                                       ▼
            InvoiceNetwork ─┬─► variables del grupo (G1 o G2) ──► vista tabular
                            └─► InvoiceGraphBuilder.to_pyg ─────► vista de grafo (si el detector la usa)
                                                   │
                                                   ▼
                                            ExperimentData
                                                   │
                            stratified_folds(y, n_splits, val_size, semilla)
                                                   │
            para cada pliegue:
                detector.fit(data, train_idx, val_idx)
                umbral = política.select(y[val_idx], detector.predict_proba(data, val_idx))
                compute_metrics(y[test_idx], detector.predict_proba(data, test_idx), umbral)
            precision@k sobre las predicciones de prueba de todos los pliegues
                                                   │
                                                   ▼
            results/runs/<AAAAMMDD-HHMMSS>_<experimento>/
```

## Comparación justa

La pregunta de investigación compara grupos que consumen la información de formas distintas (tablas
frente a grafos). Las diferencias en los resultados solo son atribuibles al enfoque si todo lo demás es
idéntico.

### Contenedor único `ExperimentData`

`src/efd/data.py` reúne la vista tabular (`features`, `labels`) y la vista de grafo (`graph`, objeto
`Data` de PyTorch Geometric). La posición `i` identifica a la misma empresa en ambas vistas: fila `i` de
la tabla y nodo `i` del grafo. Al construirse, el contenedor verifica que los identificadores sean
únicos, que las etiquetas estén alineadas con las variables, que el grafo tenga tantos nodos como filas
la tabla y que, si el grafo trae etiquetas, coincidan con las tabulares.

**Justificación:** si cada grupo cargara sus datos por separado, un reordenamiento o filtrado
accidental haría que G1, G2 y G3 se evaluaran sobre empresas distintas sin que ninguna prueba lo
detecte. Con un único contenedor la alineación se comprueba una sola vez y por construcción.

`select_features` deriva la vista de G1 a partir de la de G2 eliminando columnas, sin tocar etiquetas,
grafo ni orden de nodos.

### Particiones compartidas sobre nodos

`src/efd/evaluation/splits.py` genera un k-fold estratificado: cada pliegue actúa una vez como prueba y
el resto se divide, también de forma estratificada, en entrenamiento y validación. Las particiones son
posiciones de nodo y dependen únicamente de las etiquetas, de `n_splits`, de `val_size` y de la semilla.

**Justificación:**
- Al no depender de las variables ni del modelo, los mismos índices sirven a los tres grupos.
- La estratificación conserva la proporción de empresas fantasmas en cada partición; con clases
  desbalanceadas, una partición sin suficientes positivos haría inestable la AUC-PR.
- El k-fold permite reportar media y dispersión de cada métrica, en lugar de un único valor que podría
  depender de una partición favorable.
- La validación interna separa la selección del umbral y la parada temprana de la evaluación final.

Las GNN trabajan en modo transductivo: el grafo completo se propaga en el entrenamiento y solo las
etiquetas se restringen a los nodos de entrenamiento. Para mantener la igualdad de condiciones, las
métricas estructurales de G2 se calculan también sobre el grafo completo, que no contiene etiquetas.

#### Pendiente: partición temporal y entrenamiento inductivo estricto

Para evaluar con el conjunto de datos Elliptic se necesita además:

- **Partición temporal:** los nodos se asignan a entrenamiento, validación y prueba según el período al
  que pertenecen, en lugar de un k-fold estratificado.
- **Entrenamiento inductivo estricto:** el subgrafo de entrenamiento excluye los nodos y aristas del
  período de prueba, de modo que el modelo no ve la estructura que luego evalúa. Las métricas
  estructurales de G2 deben calcularse con la misma restricción.

Ninguna de las dos está implementada todavía.

### Interfaz común de detectores

`BaseDetector` (`src/efd/models/base.py`) define `fit(data, train_idx, val_idx)` y
`predict_proba(data, idx)`. Los métodos públicos validan que entrenamiento y validación no estén vacíos
ni se solapen y que la salida sea un arreglo 1-D en [0, 1] con un valor por nodo pedido; luego delegan
en `_fit` y `_predict_proba`, que implementa cada modelo.

**Justificación:** el orquestador trata igual a un Random Forest y a una GAT. Las validaciones en la
clase base impiden que un modelo concreto se salte las reglas comunes (por ejemplo, entrenar con nodos
de validación).

### Umbral elegido en validación

`src/efd/evaluation/threshold.py` elige el umbral sobre la partición de validación y lo aplica sin
cambios en prueba. La política por defecto (`max_f1`) toma el umbral que maximiza F1; ante empates
elige el más alto, que produce menos falsos positivos con el mismo F1. La regla de decisión
(`probabilidad >= umbral`) está en una única función, `binarize`.

**Justificación:** elegir el umbral en prueba inflaría F1, precisión y recall. Usar 0,5 para todos los
modelos penalizaría a los que producen probabilidades poco calibradas, algo frecuente con clases
desbalanceadas, y la diferencia reflejaría la calibración y no la capacidad de detección.

### Métricas

`src/efd/evaluation/metrics.py` es la única fuente de métricas. La principal es AUC-PR, estimada como
average precision. Se complementa con F1, precisión, recall y FPR (dependientes del umbral), precision@k
y AUC-ROC (independientes del umbral).

**Justificación:** con una proporción baja de empresas fantasmas, AUC-ROC y la exactitud se ven
dominadas por los verdaderos negativos; AUC-PR se centra en la clase positiva. Precision@k representa
una capacidad de fiscalización limitada a `k` empresas. Las métricas que no tienen sentido con una sola
clase (AUC-PR, AUC-ROC) lanzan un error en lugar de devolver un valor engañoso.

Las métricas se calculan por pliegue de prueba, salvo precision@k, que se calcula por semilla sobre las
predicciones de prueba de todos los pliegues juntas: por pliegue hay pocas fantasmas y precision@k
tendría un máximo artificialmente bajo para `k` grandes. La justificación detallada está en
[features_design.md](features_design.md).

## Explicabilidad y evaluación técnica de H3

`efd.explainability` tiene dos explicadores registrados: `ShapExplainer` (`TreeExplainer` sobre XGBoost G1 y G2,
resumen en `shap_run.py`) y `GNNExplainerAdapter` (`torch_geometric.explain` sobre un envoltorio de `HeteroGNN`
que devuelve el logit de los `taxpayer`; máscara de aristas por tipo, fijada a 0 fuera del grafo de cómputo del
nodo, de `num_layers` saltos). Ninguno entra en el flujo de `python -m efd.experiments`.

`h3_technical.py` evalúa la exactitud de GNNExplainer sobre las alertas del GAT G3 (combinación 0, pliegue 0,
semilla 42, umbral `max_f1` en validación). Para cada alerta verdadera de patrón `ring`, `chain` o
`shared_representative` (hasta 20 por patrón, `default_rng(42)`), `true_pattern_edges` marca las aristas del
subgrafo que pertenecen al patrón y `edge_auc` mide el AUC de la máscara contra ellas, promediado sobre las
semillas del explicador (42, 43, 44). Criterio técnico: media de AUC por alerta mayor o igual que 0,70 y Wilcoxon
contra 0,5 con p menor que 0,05 y media a favor. Se informan sin entrar en el criterio la fidelidad (`fidelity+`
y `fidelity-` con las 10 aristas principales, sobre la probabilidad de la clase predicha, quitando aristas con
`ClassProbability`), la estabilidad (Jaccard de las 10 aristas principales entre semillas del explicador sobre un
mismo modelo) y las alertas excluidas por no tener aristas verdaderas o negativas. Las partes puras se prueban con
un grafo sintético; la corrida real (`python -m efd.explainability.h3_technical`) escribe `results/h3/`.

## Trazabilidad

Cada ejecución crea `results/runs/<AAAAMMDD-HHMMSS>_<experimento>/` (`src/efd/experiments/run_record.py`)
con la configuración efectiva, la semilla, los índices de cada pliegue (`Fold.to_dict`), las métricas
por grupo, modelo y pliegue en JSON y las versiones de Python y de las librerías.

**Justificación:** cualquier cifra reportada en el documento de titulación debe poder vincularse con la
configuración y el código que la produjeron. Las carpetas no se sobrescriben, así que las ejecuciones
anteriores quedan disponibles para comparación.

## Reproducibilidad

- Hay dos semillas, cada una declarada una sola vez:
  - `seed` en `configs/generator.yaml` identifica el escenario de datos. El generador crea con ella un
    único `numpy.random.Generator` y lo pasa explícitamente a cada etapa; la semilla y la huella de la
    configuración quedan en `metadata.json`.
  - `experiment.seeds` en la configuración del experimento: cada semilla repite el k-fold completo y
    se propaga a las particiones, a los modelos, a los cálculos aleatorios de las variables, a los
    explicadores y, mediante `src/efd/reproducibility.py`, a `random`, NumPy y PyTorch.

  Separarlas permite repetir un experimento con otra semilla de particiones o de modelos sobre el mismo
  escenario de datos, y al revés.
- Las particiones dependen solo de etiquetas y semilla; misma semilla, mismos índices (lo verifican las
  pruebas).
- Las versiones de las librerías se guardan con cada ejecución, porque un mismo código puede producir
  resultados distintos con versiones distintas.
- `pyproject.toml` declara el stack y `pytest` verifica los contratos antes de aceptar un cambio.

## Análisis de sensibilidad

Todos los parámetros que pueden influir en los resultados viven en la configuración y no en el código:
parámetros del generador (por ejemplo, la proporción de empresas fantasmas), número de pliegues, tamaño
de validación, política de umbral, hiperparámetros y semilla.

**Justificación:** el análisis de sensibilidad consiste en repetir el experimento variando un
parámetro y manteniendo el resto. Si ese parámetro estuviera en el código, cada variante exigiría
modificarlo; con la configuración basta un archivo nuevo, y la trazabilidad de cada ejecución permite
comparar las variantes después. La política `fixed` permite además estudiar cómo cambian las métricas
dependientes del umbral sin reentrenar.

## Análisis estadístico

`python -m efd.experiments.analysis` lee las siete corridas `*_v2_ajuste` y compara el AUC-PR sin P1 de
cada pliegue (15 mediciones por modelo, pareadas por semilla y pliegue; se detiene si los modelos no
comparten particiones). Calcula la prueba de Friedman sobre los siete modelos y tres comparaciones de
Wilcoxon bilaterales con corrección de Holm: mejor G3 contra mejor G1 (H1), contra mejor G2 y contra MLP G1.
Si Friedman no es significativa, las comparaciones se reportan solo como descriptivas.

H1 se cumple solo si se dan las cuatro condiciones: Friedman significativa (p < 0.05), reducción del error
de al menos 0.15 (error = 1 − AUC-PR), p ajustado de la comparación (a) menor que 0.05 y diferencia media a
favor de G3.

**Limitación:** las 15 mediciones no son independientes porque las particiones comparten datos de
entrenamiento (Demšar, 2006); los valores p son orientativos. El informe se escribe en `results/analisis/`.

## Validación externa en Elliptic

`python -m efd.elliptic_experiment --model <etiqueta> --device cpu|cuda` corre un modelo por semilla (42, 43, 44) con
partición temporal inductiva estricta (93 variables locales; G2 añade 8 estructurales) y escribe
`results/elliptic/runs/<modelo>/seed_<semilla>.json`. `python -m efd.elliptic_analysis` lee las 21 corridas (se detiene
si falta alguna o si los modelos no comparten semillas y pasos válidos), arma la matriz de AUC-PR por paso de prueba
(solo pasos con ilícitos, promedio de semillas) y aplica `analyze` con `expected_best_g1=None`: Friedman y tres Wilcoxon
bilaterales con Holm (mejor G3 contra mejor G1, mejor G2 y MLP G1). Es descriptivo: sin hipótesis ni umbral; el informe
dice si la conclusión del escenario sintético se mantiene, da el F1 y el AUC-PR de los pasos 35–42 y 43–49, y declara la
limitación (15 pasos no independientes, Demšar 2006; posible caída tras el paso 43). Salida: `results/elliptic/analisis_elliptic.{md,json}`.

## Análisis de sensibilidad (H4)

`python -m efd.experiments.analysis_h4` lee las 63 corridas `h4_<escenario>_<clave>` (nueve escenarios de
prevalencia 0,5 / 1 / 2 % × camuflaje bajo / medio / alto, siete modelos con combinaciones fijas, sin
reajustar) y las siete `h4rep_prev1_medio_s42_<clave>`, repetición del escenario base. Se detiene si las siete
corridas de un escenario no comparten particiones. H4 se cumple solo si se cumplen tres condiciones:

- (a) reproducibilidad: el escenario base corrido dos veces da el mismo AUC-PR sin P1 en las 15 mediciones y
  las mismas puntuaciones (`predictions.parquet`) bit a bit; el informe nombra los modelos que difieren;
- (b) estabilidad: en los seis escenarios de prevalencia 1 % y 2 %, la desviación estándar muestral de las 15
  mediciones es de 0.05 o menos para los siete modelos (los de 0,5 % se reportan sin umbral);
- (c) consistencia: en al menos 8 de 9 escenarios, XGBoost G2 y GAT G3 superan a XGBoost G1 en media.

Se informa además, sin que sea criterio, GAT G3 contra XGBoost G1 por escenario (reducción del error y
Wilcoxon bilateral con Holm, m = 9). **Limitación:** los escenarios comparten generador y no son
independientes; la prueba de signos es orientativa. El informe se escribe en `results/analisis/analisis_h4.{md,json}`.

## Simplicidad

- Sin bases de datos ni servicios externos: los datos se generan y se guardan en `data/`; los resultados,
  en archivos JSON y YAML.
- Un único paquete de Python (`efd`) con una carpeta por responsabilidad.
- Solo dos políticas de umbral y las métricas que exige la pregunta de investigación; el registro por
  nombre permite agregar más si llegan a necesitarse.

**Justificación:** el objetivo es responder una pregunta de investigación, no construir un producto.
Cada componente adicional es código que hay que probar y explicar en el documento.

## Principios de diseño

### S — Responsabilidad única

Cada módulo hace una sola cosa: `generation` simula la red, `graph` construye grafos y calcula métricas
estructurales, `features` produce variables, `models` entrena y predice, `evaluation` particiona, mide
y elige umbrales, `explainability` explica y `experiments` coordina y registra. Dentro de `evaluation`,
particiones, métricas y umbral están en módulos separados.

### O — Abierto/cerrado

Modelos, métricas, políticas de umbral, constructores de variables y explicadores se registran por
nombre (`src/efd/registry.py`) y la configuración los referencia por ese nombre. Agregar un modelo es
crear una clase que extienda `BaseDetector` con el decorador `@register_detector`; agregar una métrica es
decorar una función con `@register_metric`. Ni el orquestador ni `compute_metrics` cambian.

### L — Sustitución de Liskov

Todos los detectores aceptan las mismas particiones y devuelven puntuaciones con la misma forma y rango,
y la clase base lo verifica en cada llamada. Lo mismo ocurre con los explicadores: `BaseExplainer.explain`
comprueba que las atribuciones correspondan, fila a fila, a las empresas pedidas. Las pruebas instancian
cada detector registrado por su nombre y lo usan a través de la interfaz común.

### I — Segregación de interfaces

Las interfaces son pequeñas y separadas: `BaseDetector` (entrenar y predecir), `BaseExplainer`
(explicar), `BaseFeatureBuilder` (construir variables) y `ThresholdPolicy` (elegir umbral). Un detector
no está obligado a explicarse ni un constructor de variables a conocer los modelos.

### D — Inversión de dependencias

El orquestador depende de las abstracciones y de los registros, no de clases concretas: obtiene cada
componente con `create_detector`, `create_explainer`, `create_feature_builder` o
`create_threshold_policy` a partir del nombre en la configuración. Los modelos concretos dependen de
`ExperimentData` y `BaseDetector`, nunca del orquestador.

### DRY — Una sola fuente de verdad

- Esquema de las tablas de la red sintética: `src/efd/network.py`.
- Métricas: `src/efd/evaluation/metrics.py`.
- Particiones: `src/efd/evaluation/splits.py`.
- Regla de decisión con umbral: `binarize` en `src/efd/evaluation/threshold.py`.
- Semillas: `seed` en `configs/generator.yaml` para los datos y `experiment.seeds` para particiones y
  modelos, aplicadas por `src/efd/reproducibility.py`.
- Mecánica de registro: la clase `Registry` en `src/efd/registry.py`, compartida por todos los registros.

### KISS — Lo mínimo necesario

Configuración en YAML, resultados en archivos, una clase base por tipo de componente y ninguna
infraestructura que no sea necesaria para responder la pregunta de investigación.
