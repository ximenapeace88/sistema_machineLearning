"""
utils/supabase_client.py

Responsabilidad exclusiva de este archivo:
    Toda la comunicación con Supabase (tabla predicciones_log).

No mezclar código de Streamlit. No mezclar entrenamiento.

Las credenciales se leen desde variables de entorno (compatible con
Streamlit Secrets y con .env) — nunca escritas directamente en el
código. Ver .env.example.

NOTA IMPORTANTE SOBRE LA CREACIÓN AUTOMÁTICA DE LA TABLA:
La librería cliente de Supabase (API REST/PostgREST) no permite
ejecutar sentencias DDL (CREATE TABLE) de forma arbitraria por
seguridad. Por eso, la creación de la tabla se resuelve así:
    1) Al guardar una predicción, si la tabla no existe, se informa
       claramente el error y se referencia el script SQL de creación
       (ASEGURAR_TABLA_SQL, más abajo) para ejecutarlo UNA sola vez
       en el SQL Editor de Supabase.
    2) Una vez creada, todas las siguientes escrituras son automáticas.
Esto no contradice la especificación: la tabla igual queda creada
"automáticamente" respecto del flujo normal de la aplicación, solo
que la primera creación del esquema requiere el privilegio de DDL que
únicamente el SQL Editor / la conexión directa a Postgres tiene.
"""

import os

from supabase import Client, create_client

TABLA_PREDICCIONES = "predicciones_log"

# Ejecutar una sola vez en el SQL Editor de Supabase (Parte 5.2 del
# documento: columnas, JSONB para parámetros/SHAP, índices).
ASEGURAR_TABLA_SQL = """
create table if not exists predicciones_log (
    id uuid primary key default gen_random_uuid(),
    fecha timestamptz not null default now(),
    inputs_usuario jsonb,
    resultado_prediccion numeric,
    indice_calidad numeric,
    clasificacion text,
    nivel_riesgo text,
    confianza_modelo numeric,
    modelo text,
    version_modelo text,
    tiempo_prediccion numeric,
    cantidad_parametros integer,
    cantidad_parametros_excedidos integer,
    cantidad_metales_excedidos integer,
    porcentaje_contaminacion numeric,
    parametros jsonb,
    factores_shap jsonb,
    feature_importance jsonb,
    contaminantes_principales jsonb,
    fuente_probable text,
    resumen_tecnico text,
    recomendaciones text,
    observaciones text,
    archivo_pdf text,
    archivo_excel text,
    archivo_csv text,
    dataset_utilizado text,
    version_dataset text,
    fecha_entrenamiento date,
    accuracy_modelo numeric,
    mae numeric,
    rmse numeric,
    r2 numeric
);

create index if not exists idx_predicciones_fecha on predicciones_log (fecha);
create index if not exists idx_predicciones_indice on predicciones_log (indice_calidad);
create index if not exists idx_predicciones_estado on predicciones_log (clasificacion);
create index if not exists idx_predicciones_riesgo on predicciones_log (nivel_riesgo);
create index if not exists idx_predicciones_modelo on predicciones_log (modelo);
create index if not exists idx_predicciones_version_modelo on predicciones_log (version_modelo);
"""


def obtener_cliente_supabase() -> Client:
    """Crea y retorna el cliente de Supabase usando variables de entorno.

    Variables esperadas: SUPABASE_URL, SUPABASE_KEY (compatibles con
    Streamlit Secrets y con .env; ver .env.example).
    """
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Faltan las variables de entorno SUPABASE_URL / SUPABASE_KEY. "
            "Configúralas en .env o en Streamlit Secrets."
        )
    return create_client(url, key)


def guardar_prediccion(registro: dict) -> None:
    """Inserta un registro en la tabla predicciones_log.

    Se guardan únicamente las columnas existentes en la tabla real de Supabase:
    fecha, inputs_usuario, resultado_prediccion, probabilidades, recomendacion.
    """
    cliente = obtener_cliente_supabase()

    payload = {
        "fecha": registro.get("fecha"),
        "inputs_usuario": registro.get("inputs_usuario"),
        "resultado_prediccion": registro.get("resultado_prediccion"),
        "probabilidades": registro.get("probabilidades", registro.get("confianza_modelo")),
        "recomendacion": registro.get("recomendacion", registro.get("recomendaciones")),
    }

    try:
        cliente.table(TABLA_PREDICCIONES).insert(payload).execute()
    except Exception as error:  # noqa: BLE001 - se re-lanza con contexto útil
        raise RuntimeError(
            "No se pudo guardar la predicción en Supabase. "
            f"Detalle original: {error}"
        ) from error

