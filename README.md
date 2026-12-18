# Recuperación de evidencia y generación de respuestas en PeerQA

Estudio de ablación de un sistema RAG en artículos científicos. Se evalúan por separado la recuperación de evidencia, la abstención y la calidad de las respuestas. El análisis estadístico se puede reproducir en CPU a partir de las medidas incluidas.

## Reproducir el análisis

Ejecute los siguientes comandos desde la raíz del repositorio en un entorno virtual de Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/analyze.py
```

Las pruebas recalculan los contrastes de recuperación a partir de las 3808 filas de `measurements/retrieval/per_query.csv` y comparan los resultados con las tablas guardadas. El último comando escribe en `results/check/` los 70 contrastes de respuestas y las cuatro comparaciones de concordancia. Comprueba la cobertura de las tres muestras y verifica las cifras con tolerancia numérica. No necesita descargar modelos.

## Diseño

La fuente es [PeerQA v1.0](https://github.com/UKPLab/PeerQA) de Baumgärtner, Briscoe y Gurevych ([NAACL 2025](https://aclanthology.org/2025.naacl-long.22/)). Se indexaron los 90 artículos con texto distribuido. Se seleccionaron 136 preguntas de 70 artículos con evidencia localizable y se añadieron 46 preguntas sin respuesta para estudiar la abstención.

| Código | Cambio acumulado |
| --- | --- |
| C0 | Fragmentos de 512 caracteres, solapamiento objetivo de 150, MPNet y BM25 con pesos 0,7 y 0,3 |
| C1 | Oraciones consecutivas con objetivo de 90 palabras |
| C2 | BGE-M3 como codificador denso |
| C3 | Pesos 0,6 y 0,4 |
| C4 | Reordenamiento de 20 candidatos con MiniLM |
| C5 | Inclusión de los vecinos inmediatos en el artículo |

Se compararon la búsqueda dentro de cada artículo y la búsqueda en el índice de 90 artículos. La medida principal es la proporción de evidencia anotada recuperada bajo un límite de 1500 palabras. La expansión por vecinos afecta al contenido de cada grupo, por lo que el indicador de los primeros cinco grupos debe interpretarse con cautela.

La generación utilizó únicamente C0 y C4 dentro del artículo. Los códigos G1 a G4 siguen el orden de los generadores en la sección 2.3 del manuscrito. Los identificadores de contenido de los modelos se conservan en `configs/`. El subconjunto de repetición se fija por las claves de los 100 casos originales para que la sustitución de etiquetas por códigos no cambie la muestra.

## Archivos de medidas

* `measurements/retrieval/` contiene las medidas por pregunta, el resumen y los contrastes de la serie progresiva y las retiradas de componentes. La variante de 400 palabras es exploratoria.
* `measurements/answers/per_answer.csv` contiene 1456 filas. Las claves son modelo, configuración y pregunta. El campo `abstain` recoge la coincidencia por prefijo y `exact` la coincidencia con la frase completa normalizada. ROUGE-L usa 87 referencias escritas por condición.
* `measurements/answers/scores.csv` contiene 881 evaluaciones principales, 294 del segundo evaluador y 100 repeticiones. Se excluyen las preguntas sin respuesta y las abstenciones por prefijo. Los registros de repetición son nuevas medidas de las mismas respuestas.
* En `paired_comparisons.csv` las diferencias siguen la dirección de la segunda condición menos la primera. Se usaron 10 000 remuestreos de artículos con semilla 20261215, Wilcoxon bilateral y ajuste de Holm por familia. Los pares disponibles varían con las abstenciones.

## Repetir los experimentos con los textos originales

Esta segunda ruta requiere cómputo adicional. Descargue PeerQA v1.0 desde el [repositorio de TU Darmstadt](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/4467) respetando las condiciones de uso de la fuente. Ubique `papers.jsonl`, `qa.jsonl` y `qa-augmented-answers.jsonl` en `data/raw/peerqa/v1.0/`. El último se lee al construir los contextos. ROUGE-L solo utiliza la referencia libre original.

```sh
python -m pip install -r requirements-inference.txt
python scripts/10_retrieval_ablation.py --source official --out results/primary/retrieval_official_v1
python scripts/11_retrieval_stats.py --run results/primary/retrieval_official_v1
python scripts/20_build_contexts.py --configs C0 C4
python scripts/21_generate.py --dry-run
```

Para la inferencia se emplearon dos T4 y Ollama 0.40.22 con servicio local en el puerto 11434, cuatro solicitudes paralelas y contexto de 8192 tokens. Descargue cada modelo con Ollama antes de su ejecución. El generador identifica los modelos instalados por su huella y acepta etiquetas explícitas mediante las variables `MODEL_G1`, `MODEL_G2`, `MODEL_G3` y `MODEL_G4`. El suplemento del artículo incluye las etiquetas exactas. Para ejecutar un modelo por turno, añada por ejemplo `--models G1` al primer comando y repítalo para cada código. Para los evaluadores use las etiquetas de `configs/judges_kaggle.json`.

```sh
python scripts/21_generate.py
python scripts/30_judge_ragas.py --judge mistral-small3.2-24b --scope all
python scripts/30_judge_ragas.py --judge phi4-14b --scope subset
python scripts/30_judge_ragas.py --judge mistral-small3.2-24b --scope repeat
python scripts/score_outputs.py
```

Los nuevos cálculos se guardan en `results/replication/`. La inferencia puede variar entre ejecuciones. Si no se cubren los 100 casos originales, se interrumpe la repetición para evitar sustituirlos por otros. Revise posibles fallos antes de comparar los resultados. El repositorio excluye textos fuente, respuestas libres, registros de razonamiento, credenciales y archivos de trabajo. Los identificadores de preguntas permiten vincular las medidas con la distribución de origen.
