# Sistema Inteligente para Evaluación de Calidad Ambiental del Agua

Proyecto universitario de Machine Learning sobre un dataset oficial del
OEFA (Organismo de Evaluación y Fiscalización Ambiental, Perú).

## Objetivo

Evaluar automáticamente la calidad ambiental del agua combinando:

- Un modelo `RandomForestRegressor` (comparado contra `ExtraTreesRegressor`)
  que aprende a estimar un **Índice de Calidad Ambiental** (0-100) a
  partir de mediciones ambientales.
- Un **Motor ECA** (`training/eca_rules.py`), independiente del modelo,
  que compara cada parámetro contra los Estándares de Calidad Ambiental
  oficiales del Perú y es quien decide si una muestra cumple o no la
  norma. El modelo nunca toma esa decisión — solo aprende a aproximar
  el índice que este motor construye.

## Estado: todas las fases implementadas

1. Arquitectura ✅
2. Preprocesamiento del dataset (`training/preprocessing.py`) ✅
3. Motor ECA — construcción del Índice de Calidad Ambiental (`training/eca_rules.py`) ✅
4. Entrenamiento del modelo — Random Forest / Extra Trees, RandomizedSearchCV, métricas, feature/permutation importance (`training/train_model.py`) ✅
5. Interfaz Streamlit — formulario, predicción, SHAP, recomendaciones dinámicas (`app.py`) ✅
6. Integración Supabase — persistencia en `predicciones_log` (`utils/supabase_client.py`) ✅
7. Pruebas y despliegue — ver sección "Despliegue" ⬇️

## Resultado del entrenamiento

El modelo seleccionado (mayor R² en el conjunto de prueba) fue
**Random Forest**, con:

- R² ≈ 0.98 (supera el mínimo exigido de 0.90)
- MAE ≈ 2.03 puntos de índice
- RMSE ≈ 4.34 puntos de índice
- Validación cruzada (5-fold): R² promedio ≈ 0.97

Todas las métricas completas quedan en `outputs/evaluation_metrics.json`,
`outputs/cross_validation.json`, `outputs/feature_importance.json`,
`outputs/permutation_importance.json` y `outputs/training_report.json`.

## Estructura del proyecto

```
proyecto_ml_oefa/
├── app.py                    # Única aplicación Streamlit
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── dataset/
│   └── monitoreo_oefa.xlsx   # Excel original del OEFA (no modificar a mano)
├── models/                   # modelo.pkl, random_forest_model.pkl, extra_trees_model.pkl,
│                              #   scaler.pkl, encoder.pkl, model_metadata.json
├── training/
│   ├── preprocessing.py      # Lectura y limpieza del dataset
│   ├── train_model.py        # Ingeniería de características, entrenamiento y métricas
│   └── eca_rules.py          # Reglas oficiales ECA (Motor ECA)
├── utils/
│   ├── helpers.py            # Utilidades de formato
│   └── supabase_client.py    # Comunicación con Supabase
├── outputs/                  # evaluation_metrics.json, feature_importance.json, etc.
└── assets/                   # Logo e íconos
```

## Instalación

```bash
python -m venv venv
source venv/bin/activate   # En Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Completar SUPABASE_URL y SUPABASE_KEY
```

## Configurar Supabase (una sola vez)

La librería cliente de Supabase no permite crear tablas por REST (por
seguridad, requiere privilegios DDL). Por eso, antes del primer uso hay
que ejecutar una vez, en el **SQL Editor** del proyecto de Supabase, el
script que está en `utils/supabase_client.py` (constante
`ASEGURAR_TABLA_SQL`). Crea la tabla `predicciones_log` con todas sus
columnas (incluyendo los campos JSONB `parametros`, `factores_shap`,
`feature_importance` y `contaminantes_principales`) y sus índices. Una
vez creada, la aplicación guarda cada evaluación automáticamente.

## Entrenamiento

Ya se ejecutó y los artefactos están incluidos en `models/` y
`outputs/`. Para reentrenar (por ejemplo con un dataset actualizado):

```bash
python -m training.train_model
```

Esto lee `dataset/monitoreo_oefa.xlsx`, construye el Índice de Calidad
Ambiental mediante el Motor ECA, entrena Random Forest y Extra Trees,
selecciona el mejor y sobreescribe los artefactos en `models/` y
`outputs/` (solo si el entrenamiento finaliza correctamente).

## Uso

```bash
streamlit run app.py
```

La interfaz permite ingresar los parámetros de una muestra, calcula el
Índice de Calidad Ambiental (Motor ECA) y la estimación del modelo,
explica la predicción con SHAP (los parámetros con mayor influencia),
genera recomendaciones y un resumen técnico dinámicos, y guarda la
evaluación en Supabase.

## Despliegue

1. Subir el repositorio a GitHub (el `.gitignore` ya excluye `.env`,
   los `.pkl` y los `.json` generados, que se reentrenan o se suben
   aparte según el caso).
2. Crear la app en [Streamlit Community Cloud](https://streamlit.io/cloud)
   apuntando a `app.py`.
3. Configurar `SUPABASE_URL` y `SUPABASE_KEY` como **Streamlit Secrets**
   (mismo formato que `.env.example`).
4. Verificar que `models/` y `outputs/` contengan los artefactos
   entrenados (o ejecutar `training.train_model` como paso de build).
