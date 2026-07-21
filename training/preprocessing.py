"""
training/preprocessing.py

Responsabilidad exclusiva de este archivo:
    Leer el Excel del OEFA.
    Limpiar datos.
    Corregir tipos.
    Eliminar columnas vacías.
    Eliminar duplicados.
    Preparar el dataset para el entrenamiento.

Nada más. Este archivo NO entrena modelos, NO contiene reglas ECA
y NO se comunica con Streamlit ni con Supabase.
"""

import pandas as pd

# Columnas administrativas / de texto que nunca se usan como variables
# de entrada del modelo (Parte 3.1: "Variables de entrada").
COLUMNAS_ADMINISTRATIVAS = ["Nombre del punto", "Fecha", "Hora"]

# Columnas categóricas reales del dataset (se codifican con OneHotEncoder
# en training/train_model.py, nunca con LabelEncoder).
COLUMNAS_CATEGORICAS = ["Procedencia de la Muestra", "Procedencia Especifica de la Muestra"]

# Umbral de valores faltantes a partir del cual una columna se elimina
# (Parte 3.1: "100% vacías o 95% valores faltantes").
UMBRAL_FALTANTES = 0.95


def cargar_dataset(ruta_excel: str) -> pd.DataFrame:
    """Lee el archivo Excel original del OEFA y lo retorna como DataFrame."""
    return pd.read_excel(ruta_excel)


def limpiar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia el dataset: corrige tipos, elimina columnas casi vacías,
    elimina duplicados e imputa valores faltantes (mediana en
    numéricas, moda en categóricas). Nunca elimina registros
    únicamente por tener valores faltantes.
    """
    df = df.copy()

    # Eliminar filas completamente duplicadas.
    df = df.drop_duplicates()

    # Eliminar columnas con >= 95% de valores faltantes.
    proporcion_faltantes = df.isna().mean()
    columnas_a_eliminar = proporcion_faltantes[proporcion_faltantes >= UMBRAL_FALTANTES].index
    df = df.drop(columns=columnas_a_eliminar)

    # Corregir tipos: forzar a numérico todo lo que no sea columna
    # administrativa ni categórica (los valores no convertibles se
    # marcan como NaN, nunca eliminan filas).
    columnas_no_numericas = set(COLUMNAS_ADMINISTRATIVAS) | set(COLUMNAS_CATEGORICAS)
    for columna in df.columns:
        if columna in columnas_no_numericas:
            continue
        df[columna] = pd.to_numeric(df[columna], errors="coerce")

    # Imputar faltantes: mediana en numéricas, moda en categóricas.
    columnas_numericas = df.select_dtypes(include="number").columns
    for columna in columnas_numericas:
        df[columna] = df[columna].fillna(df[columna].median())

    for columna in COLUMNAS_CATEGORICAS:
        if columna in df.columns:
            moda = df[columna].mode(dropna=True)
            valor_moda = moda.iloc[0] if not moda.empty else "Desconocido"
            df[columna] = df[columna].fillna(valor_moda)

    return df


def preparar_dataset(ruta_excel: str) -> pd.DataFrame:
    """Carga y limpia el dataset en un solo paso."""
    df = cargar_dataset(ruta_excel)
    return limpiar_dataset(df)
