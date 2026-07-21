"""
training/train_model.py

Responsabilidad exclusiva de este archivo:
    Construir las variables derivadas y la variable objetivo (a partir
    del Motor ECA), entrenar el modelo (RandomForestRegressor y
    ExtraTreesRegressor), seleccionar el mejor, calcular métricas e
    importancia de variables, y guardar todos los artefactos.

Nada más. Las reglas ambientales viven en training/eca_rules.py; este
archivo únicamente las usa para construir la variable objetivo.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training import eca_rules
from training.preprocessing import COLUMNAS_ADMINISTRATIVAS, COLUMNAS_CATEGORICAS, preparar_dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "monitoreo_oefa.xlsx")

RANDOM_STATE = 42

# Grupos de parámetros usados en la ingeniería de características
# (Parte 3.2 del documento de especificación).
GRUPO_METALES_PESADOS = ["mercurio", "cadmio", "plomo", "arsenico", "niquel", "cromo", "antimonio"]
GRUPO_NUTRIENTES = ["fosforo", "nitratos", "nitritos", "amonio"]
GRUPO_SALES = ["sodio", "calcio", "magnesio", "cloruros", "conductividad"]
GRUPO_FISICO = ["temperatura", "ph", "sst", "conductividad"]


def _columna(nombre_canonico: str) -> str:
    return eca_rules.COLUMN_MAP[nombre_canonico]


def construir_variables_derivadas(df: pd.DataFrame) -> pd.DataFrame:
    """Genera variables derivadas a partir de los grupos de contaminantes.

    Nunca se entrena únicamente con los parámetros originales
    (Parte 3.2: "Ingeniería de Características").
    """
    df = df.copy()

    def promedio_grupo(grupo):
        columnas = [_columna(p) for p in grupo if _columna(p) in df.columns]
        return df[columnas].mean(axis=1) if columnas else 0.0

    df["Indice_Metales_Pesados"] = promedio_grupo(GRUPO_METALES_PESADOS)
    df["Indice_Nutrientes"] = promedio_grupo(GRUPO_NUTRIENTES)
    df["Indice_Sales"] = promedio_grupo(GRUPO_SALES)
    df["Indice_Fisico"] = promedio_grupo(GRUPO_FISICO)

    return df


def construir_variable_objetivo(df: pd.DataFrame) -> pd.DataFrame:
    """Construye indice_calidad (target) y contadores usando el Motor ECA.

    Nunca se usan etiquetas aleatorias, manuales, percentiles o medias
    del dataset (Parte 2.1/3.1): siempre el Motor ECA oficial.
    """
    indices = []
    num_excedidos = []
    num_metales_excedidos = []
    porcentaje_contaminados = []

    columnas_eca = {canon: col for canon, col in eca_rules.COLUMN_MAP.items() if col in df.columns}

    for _, fila in df.iterrows():
        muestra = {canon: fila[col] for canon, col in columnas_eca.items()}
        resultado = eca_rules.calcular_indice_calidad(muestra)
        excedidos = resultado["parametros_excedidos"]
        metales_excedidos = [p for p in excedidos if p in GRUPO_METALES_PESADOS]

        indices.append(resultado["indice_calidad"])
        num_excedidos.append(len(excedidos))
        num_metales_excedidos.append(len(metales_excedidos))
        porcentaje_contaminados.append(
            round(100 * len(excedidos) / len(columnas_eca), 2) if columnas_eca else 0.0
        )

    df = df.copy()
    df["indice_calidad"] = indices
    df["Numero_Parametros_Excedidos"] = num_excedidos
    df["Numero_Metales_Excedidos"] = num_metales_excedidos
    df["Porcentaje_Parametros_Contaminados"] = porcentaje_contaminados
    return df


def _preparar_matrices(df: pd.DataFrame):
    """Separa X/y, codifica categóricas (OneHotEncoder) y escala numéricas
    (StandardScaler). Excluye columnas administrativas y el target.
    """
    columnas_excluir = set(COLUMNAS_ADMINISTRATIVAS) | {"indice_calidad"}
    columnas_categoricas = [c for c in COLUMNAS_CATEGORICAS if c in df.columns]
    columnas_numericas = [
        c for c in df.columns
        if c not in columnas_excluir and c not in columnas_categoricas
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    y = df["indice_calidad"].values
    X_num = df[columnas_numericas].astype(float)
    X_cat = df[columnas_categoricas] if columnas_categoricas else pd.DataFrame(index=df.index)

    return X_num, X_cat, y, columnas_numericas, columnas_categoricas


def entrenar_modelo(df: pd.DataFrame) -> dict:
    """Entrena RandomForestRegressor y ExtraTreesRegressor sobre el índice
    de calidad ambiental, selecciona el mejor y calcula sus métricas.

    Retorna un diccionario con todo lo necesario para guardar
    artefactos (modelos, scaler, encoder, métricas, importancias).
    """
    X_num, X_cat, y, columnas_numericas, columnas_categoricas = _preparar_matrices(df)

    X_num_train, X_num_test, X_cat_train, X_cat_test, y_train, y_test = train_test_split(
        X_num, X_cat, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )

    scaler = StandardScaler()
    X_num_train_esc = scaler.fit_transform(X_num_train)
    X_num_test_esc = scaler.transform(X_num_test)

    if columnas_categoricas:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_cat_train_enc = encoder.fit_transform(X_cat_train)
        X_cat_test_enc = encoder.transform(X_cat_test)
        nombres_categoricas = list(encoder.get_feature_names_out(columnas_categoricas))
    else:
        encoder = None
        X_cat_train_enc = np.empty((len(X_num_train_esc), 0))
        X_cat_test_enc = np.empty((len(X_num_test_esc), 0))
        nombres_categoricas = []

    X_train = np.hstack([X_num_train_esc, X_cat_train_enc])
    X_test = np.hstack([X_num_test_esc, X_cat_test_enc])
    nombres_variables = columnas_numericas + nombres_categoricas

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    espacio_busqueda = {
        "n_estimators": [100, 150, 200],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
        "bootstrap": [True, False],
    }

    candidatos = {
        "random_forest": RandomForestRegressor(random_state=RANDOM_STATE, criterion="squared_error"),
        "extra_trees": ExtraTreesRegressor(random_state=RANDOM_STATE, criterion="squared_error"),
    }

    resultados = {}
    modelos_entrenados = {}

    for nombre, estimador in candidatos.items():
        busqueda = RandomizedSearchCV(
            estimador,
            param_distributions=espacio_busqueda,
            n_iter=5,
            cv=cv,
            scoring="r2",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        busqueda.fit(X_train, y_train)
        mejor_modelo = busqueda.best_estimator_
        modelos_entrenados[nombre] = mejor_modelo

        y_pred = mejor_modelo.predict(X_test)
        cv_scores = cross_val_score(mejor_modelo, X_train, y_train, cv=cv, scoring="r2")

        resultados[nombre] = {
            "mejores_hiperparametros": busqueda.best_params_,
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": float(r2_score(y_test, y_pred)),
            # El índice de calidad puede valer 0 (muestras críticas), lo
            # que distorsiona el MAPE clásico (división por casi cero).
            # Se acota el denominador a un mínimo de 1 punto de índice.
            "mape": float(
                np.mean(np.abs(y_test - y_pred) / np.maximum(np.abs(y_test), 1.0)) * 100
            ),
            "cv_r2_promedio": float(cv_scores.mean()),
            "cv_r2_desviacion": float(cv_scores.std()),
        }

    mejor_nombre = max(resultados, key=lambda n: resultados[n]["r2"])
    mejor_modelo = modelos_entrenados[mejor_nombre]

    feature_importance = dict(
        zip(nombres_variables, [float(v) for v in mejor_modelo.feature_importances_])
    )
    feature_importance = dict(
        sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    )

    permutacion = permutation_importance(
        mejor_modelo, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=1
    )
    permutation_importance_dict = dict(
        zip(nombres_variables, [float(v) for v in permutacion.importances_mean])
    )
    permutation_importance_dict = dict(
        sorted(permutation_importance_dict.items(), key=lambda x: x[1], reverse=True)
    )

    # Estadísticas (mediana) del set de entrenamiento por columna numérica.
    # Sirven para que la interfaz complete automáticamente los parámetros
    # que el usuario no ingresa manualmente (Parte 3.2: feature_stats.json).
    feature_stats = {
        columna: float(X_num_train[columna].median()) for columna in columnas_numericas
    }

    return {
        "modelos_entrenados": modelos_entrenados,
        "mejor_modelo_nombre": mejor_nombre,
        "mejor_modelo": mejor_modelo,
        "scaler": scaler,
        "encoder": encoder,
        "columnas_numericas": columnas_numericas,
        "columnas_categoricas": columnas_categoricas,
        "nombres_variables": nombres_variables,
        "metricas": resultados,
        "feature_importance": feature_importance,
        "permutation_importance": permutation_importance_dict,
        "feature_stats": feature_stats,
    }


def guardar_artefactos(resultado_entrenamiento: dict) -> None:
    """Guarda modelo(s), scaler, encoder y todos los JSON de métricas.

    Solo se guarda si el entrenamiento finalizó correctamente (esta
    función se llama al final de main(), después de entrenar todo).
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    modelos = resultado_entrenamiento["modelos_entrenados"]
    joblib.dump(modelos["random_forest"], os.path.join(MODELS_DIR, "random_forest_model.pkl"))
    joblib.dump(modelos["extra_trees"], os.path.join(MODELS_DIR, "extra_trees_model.pkl"))
    joblib.dump(resultado_entrenamiento["mejor_modelo"], os.path.join(MODELS_DIR, "modelo.pkl"))
    joblib.dump(resultado_entrenamiento["scaler"], os.path.join(MODELS_DIR, "scaler.pkl"))
    if resultado_entrenamiento["encoder"] is not None:
        joblib.dump(resultado_entrenamiento["encoder"], os.path.join(MODELS_DIR, "encoder.pkl"))

    # Metadatos necesarios para que app.py reconstruya las mismas
    # matrices de entrada al momento de predecir.
    metadatos = {
        "columnas_numericas": resultado_entrenamiento["columnas_numericas"],
        "columnas_categoricas": resultado_entrenamiento["columnas_categoricas"],
        "nombres_variables": resultado_entrenamiento["nombres_variables"],
        "mejor_modelo_nombre": resultado_entrenamiento["mejor_modelo_nombre"],
    }
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUTPUTS_DIR, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(resultado_entrenamiento["metricas"], f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUTPUTS_DIR, "feature_importance.json"), "w", encoding="utf-8") as f:
        json.dump(resultado_entrenamiento["feature_importance"], f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUTPUTS_DIR, "permutation_importance.json"), "w", encoding="utf-8") as f:
        json.dump(resultado_entrenamiento["permutation_importance"], f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUTPUTS_DIR, "feature_stats.json"), "w", encoding="utf-8") as f:
        json.dump(resultado_entrenamiento["feature_stats"], f, ensure_ascii=False, indent=2)

    cv_resumen = {
        nombre: {
            "cv_r2_promedio": metrica["cv_r2_promedio"],
            "cv_r2_desviacion": metrica["cv_r2_desviacion"],
        }
        for nombre, metrica in resultado_entrenamiento["metricas"].items()
    }
    with open(os.path.join(OUTPUTS_DIR, "cross_validation.json"), "w", encoding="utf-8") as f:
        json.dump(cv_resumen, f, ensure_ascii=False, indent=2)

    reporte = {
        "modelo_seleccionado": resultado_entrenamiento["mejor_modelo_nombre"],
        "criterio_seleccion": "mayor R² en conjunto de prueba",
        "metricas_todos_los_modelos": resultado_entrenamiento["metricas"],
        "cantidad_variables": len(resultado_entrenamiento["nombres_variables"]),
    }
    with open(os.path.join(OUTPUTS_DIR, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2)


def main() -> None:
    """Ejecuta el pipeline completo de entrenamiento (Fases 2, 3 y 4)."""
    print("Cargando y limpiando dataset...")
    df = preparar_dataset(DATASET_PATH)

    print("Construyendo variables derivadas...")
    df = construir_variables_derivadas(df)

    print("Construyendo variable objetivo mediante el Motor ECA...")
    df = construir_variable_objetivo(df)

    print("Entrenando modelos (RandomForest + ExtraTrees con RandomizedSearchCV)...")
    resultado = entrenar_modelo(df)

    print(f"Mejor modelo: {resultado['mejor_modelo_nombre']}")
    print(json.dumps(resultado["metricas"][resultado["mejor_modelo_nombre"]], indent=2))

    print("Guardando artefactos...")
    guardar_artefactos(resultado)
    print("Entrenamiento finalizado correctamente.")


if __name__ == "__main__":
    main()
