"""
app.py

Única aplicación Streamlit del sistema.

Responsabilidad exclusiva de este archivo:
    Servir como interfaz de usuario: formulario de entrada, predicción,
    interpretación del resultado (Motor ECA + SHAP) y guardado en
    Supabase. Una sola pantalla. Sin páginas múltiples ni navegación
    lateral.

Flujo (Parte 1 / 2.1 del documento):
    Usuario -> Streamlit -> Validaciones -> Modelo ML ->
    Índice de Calidad Ambiental -> Motor ECA -> Interpretación ->
    Recomendaciones -> Supabase
"""

import json
import math
import os
import time

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from dotenv import load_dotenv

from training import eca_rules
from utils import helpers
from utils.supabase_client import guardar_prediccion

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

st.set_page_config(
    page_title="Sistema Inteligente de Calidad Ambiental del Agua - OEFA",
    page_icon="💧",
    layout="centered",
)


def es_campo_vacio(valor) -> bool:
    """Retorna True si un valor se considera no ingresado o vacío."""
    if valor is None:
        return True
    if isinstance(valor, str) and valor.strip() == "":
        return True
    if isinstance(valor, float) and math.isnan(valor):
        return True
    if isinstance(valor, (int, float)) and valor == 0:
        return True
    return False


@st.cache_resource
def cargar_artefactos():
    """Carga el modelo, el scaler, el encoder y los metadatos guardados
    en la Fase 4 (Entrenamiento). Se cachea para no releerlos en cada
    interacción del usuario.
    """
    modelo = joblib.load(os.path.join(MODELS_DIR, "modelo.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))

    ruta_encoder = os.path.join(MODELS_DIR, "encoder.pkl")
    encoder = joblib.load(ruta_encoder) if os.path.exists(ruta_encoder) else None

    with open(os.path.join(MODELS_DIR, "model_metadata.json"), encoding="utf-8") as f:
        metadatos = json.load(f)

    with open(os.path.join(OUTPUTS_DIR, "feature_stats.json"), encoding="utf-8") as f:
        feature_stats = json.load(f)

    with open(os.path.join(OUTPUTS_DIR, "evaluation_metrics.json"), encoding="utf-8") as f:
        metricas = json.load(f)

    explainer = shap.TreeExplainer(modelo)

    return {
        "modelo": modelo,
        "scaler": scaler,
        "encoder": encoder,
        "metadatos": metadatos,
        "feature_stats": feature_stats,
        "metricas": metricas,
        "explainer": explainer,
    }


def construir_formulario() -> dict:
    """Muestra el formulario de parámetros ambientales y retorna los
    valores ingresados por el usuario (clave canónica -> valor).
    """
    st.subheader("Ingrese los parámetros de la muestra")

    valores = {}
    columnas = st.columns(2)
    parametros_con_limite = list(eca_rules.ECA_LIMITS.keys())

    for i, nombre in enumerate(parametros_con_limite):
        limite = eca_rules.ECA_LIMITS[nombre]
        unidad = limite.get("unidad", "")
        with columnas[i % 2]:
            valores[nombre] = st.number_input(
                f"{nombre.capitalize()} ({unidad})",
                min_value=0.0,
                value=None,
                format="%.5f",
                key=f"input_{nombre}",
                placeholder="Opcional",
            )

    with st.expander("Parámetros adicionales (informativos / características derivadas)"):
        extra_columnas = st.columns(2)
        parametros_extra = [
            "temperatura", "turbidez", "carbonatos", "bicarbonatos", "calcio",
            "magnesio", "potasio", "sulfatos", "nitratos", "nitritos", "amonio",
            "fosfatos", "silicio",
        ]
        for i, nombre in enumerate(parametros_extra):
            with extra_columnas[i % 2]:
                valores[nombre] = st.number_input(
                    f"{nombre.capitalize()}",
                    min_value=0.0,
                    value=None,
                    format="%.5f",
                    key=f"input_extra_{nombre}",
                    placeholder="Opcional",
                )

        procedencia = st.text_input("Procedencia de la Muestra", value="")
        procedencia_especifica = st.text_input("Procedencia Específica de la Muestra", value="")

    valores["_procedencia"] = procedencia
    valores["_procedencia_especifica"] = procedencia_especifica
    return valores


def construir_fila_modelo(valores_usuario: dict, artefactos: dict) -> pd.DataFrame:
    """Construye la fila completa que el modelo necesita: las columnas
    numéricas no ingresadas por el usuario se completan con la mediana
    del set de entrenamiento (feature_stats.json); las ingresadas se
    sobreescriben con el valor real del usuario.
    """
    metadatos = artefactos["metadatos"]
    feature_stats = artefactos["feature_stats"]

    fila = {columna: feature_stats.get(columna, 0.0) for columna in metadatos["columnas_numericas"]}

    for clave_canonica, valor in valores_usuario.items():
        if clave_canonica.startswith("_") or es_campo_vacio(valor):
            continue
        columna = eca_rules.COLUMN_MAP.get(clave_canonica)
        if columna in fila:
            fila[columna] = float(valor)

    # Variables derivadas (deben calcularse igual que en el entrenamiento).
    def promedio(nombres):
        cols = [eca_rules.COLUMN_MAP[n] for n in nombres if eca_rules.COLUMN_MAP.get(n) in fila]
        return float(np.mean([fila[c] for c in cols])) if cols else 0.0

    from training.train_model import GRUPO_FISICO, GRUPO_METALES_PESADOS, GRUPO_NUTRIENTES, GRUPO_SALES

    if "Indice_Metales_Pesados" in fila:
        fila["Indice_Metales_Pesados"] = promedio(GRUPO_METALES_PESADOS)
    if "Indice_Nutrientes" in fila:
        fila["Indice_Nutrientes"] = promedio(GRUPO_NUTRIENTES)
    if "Indice_Sales" in fila:
        fila["Indice_Sales"] = promedio(GRUPO_SALES)
    if "Indice_Fisico" in fila:
        fila["Indice_Fisico"] = promedio(GRUPO_FISICO)

    df_fila = pd.DataFrame([fila])[metadatos["columnas_numericas"]]
    return df_fila


def preparar_entrada_modelo(df_fila: pd.DataFrame, valores_usuario: dict, artefactos: dict) -> np.ndarray:
    """Escala las columnas numéricas y codifica las categóricas para
    obtener el vector de entrada final del modelo.
    """
    scaler = artefactos["scaler"]
    encoder = artefactos["encoder"]
    metadatos = artefactos["metadatos"]

    X_num = scaler.transform(df_fila)

    if encoder is not None and metadatos["columnas_categoricas"]:
        df_cat = pd.DataFrame(
            [[valores_usuario.get("_procedencia", ""), valores_usuario.get("_procedencia_especifica", "")]],
            columns=metadatos["columnas_categoricas"],
        )
        X_cat = encoder.transform(df_cat)
    else:
        X_cat = np.empty((1, 0))

    return np.hstack([X_num, X_cat])


def calcular_confianza(modelo, X: np.ndarray, prediccion: float) -> float:
    """Aproxima la confianza de la predicción usando la dispersión entre
    los árboles del bosque: menor dispersión relativa => mayor confianza.
    """
    predicciones_arboles = np.array([arbol.predict(X)[0] for arbol in modelo.estimators_])
    dispersion = predicciones_arboles.std()
    referencia = max(abs(prediccion), 1.0)
    confianza = max(0.0, min(100.0, 100 - (dispersion / referencia) * 100))
    return round(float(confianza), 2)


def mostrar_resultado(valores_usuario: dict, artefactos: dict) -> dict:
    """Ejecuta el flujo completo: modelo -> Motor ECA -> SHAP ->
    interpretación -> recomendaciones. Retorna el registro final para
    guardar en Supabase.
    """
    inicio = time.time()

    df_fila = construir_fila_modelo(valores_usuario, artefactos)
    X = preparar_entrada_modelo(df_fila, valores_usuario, artefactos)

    modelo = artefactos["modelo"]
    prediccion_modelo = float(modelo.predict(X)[0])

    # Motor ECA: Solo evalúa parámetros realmente ingresados por el usuario
    muestra_evaluada = {
        n: valores_usuario[n]
        for n in eca_rules.ECA_LIMITS
        if n in valores_usuario and not es_campo_vacio(valores_usuario[n])
    }

    cantidad_evaluados = len(muestra_evaluada)
    detalle_parametros = {}

    if cantidad_evaluados == 0:
        indice_calidad = None
        indice_texto = "--"
        clasificacion = "Sin evaluación"
        nivel_riesgo = "No determinado"
        excedidos = []
        fuente_probable = "No determinado"
        recomendaciones = "Sin evaluación: ingrese al menos un parámetro para evaluar."
        resumen_tecnico = "Datos insuficientes para calcular Índice Ambiental"

        for nombre in eca_rules.ECA_LIMITS:
            limite = eca_rules.ECA_LIMITS[nombre]
            limite_eca = f"{limite['min']} - {limite['max']}" if "min" in limite and "max" in limite else limite.get("max")
            detalle_parametros[nombre] = {
                "nombre": nombre,
                "valor": None,
                "unidad": limite.get("unidad"),
                "limite_eca": limite_eca,
                "estado": "Sin evaluación",
                "porcentaje_exceso": 0.0,
                "veces_supera": 1.0,
                "criticidad": "Sin evaluación",
                "peso": 0,
            }
    else:
        resultado_eca = eca_rules.calcular_indice_calidad(muestra_evaluada)
        indice_calidad = resultado_eca["indice_calidad"]
        indice_texto = f"{indice_calidad:.1f} / 100"
        excedidos = resultado_eca["parametros_excedidos"]
        clasificacion, nivel_riesgo = eca_rules.clasificar_indice(indice_calidad)
        fuente_probable = eca_rules.detectar_fuente_probable(excedidos)
        recomendaciones = eca_rules.generar_recomendaciones(excedidos)
        resumen_tecnico = eca_rules.generar_resumen_tecnico(indice_calidad, clasificacion, excedidos)

        for nombre in eca_rules.ECA_LIMITS:
            if nombre in resultado_eca["detalle_parametros"]:
                detalle_parametros[nombre] = resultado_eca["detalle_parametros"][nombre]
            else:
                limite = eca_rules.ECA_LIMITS[nombre]
                limite_eca = f"{limite['min']} - {limite['max']}" if "min" in limite and "max" in limite else limite.get("max")
                detalle_parametros[nombre] = {
                    "nombre": nombre,
                    "valor": None,
                    "unidad": limite.get("unidad"),
                    "limite_eca": limite_eca,
                    "estado": "Sin evaluación",
                    "porcentaje_exceso": 0.0,
                    "veces_supera": 1.0,
                    "criticidad": "Sin evaluación",
                    "peso": 0,
                }

    confianza = calcular_confianza(modelo, X, prediccion_modelo)
    tiempo_prediccion_ms = round((time.time() - inicio) * 1000, 2)

    # --- SHAP: solo se calcula al evaluar una muestra
    explainer = artefactos["explainer"]
    shap_values = explainer.shap_values(X)
    nombres_variables = artefactos["metadatos"]["nombres_variables"]
    contribuciones = dict(zip(nombres_variables, [float(v) for v in shap_values[0]]))
    top_shap = dict(sorted(contribuciones.items(), key=lambda x: abs(x[1]), reverse=True)[:10])

    # --- Interfaz ---
    st.divider()

    if cantidad_evaluados == 0:
        st.warning("Datos insuficientes para calcular Índice Ambiental")

    col1, col2, col3 = st.columns(3)
    col1.metric("Índice de Calidad Ambiental (Motor ECA)", indice_texto)
    col2.metric("Clasificación", clasificacion)
    col3.metric("Nivel de riesgo", nivel_riesgo)
    st.caption(
        f"Estimación del modelo ({artefactos['metadatos']['mejor_modelo_nombre']}): "
        f"{prediccion_modelo:.1f} — confianza aproximada: {confianza:.1f}%"
    )

    st.markdown("### Parámetros evaluados contra el ECA")
    filas_tabla = []
    for nombre, evaluacion in detalle_parametros.items():
        if evaluacion["estado"] == "Sin evaluación":
            val_display = "-"
            estado_fmt = "⚪ Sin evaluación"
            exceso_fmt = "-"
        else:
            val_display = f"{evaluacion['valor']:.5f}" if isinstance(evaluacion["valor"], float) else str(evaluacion["valor"])
            estado_fmt = f"{helpers.color_por_criticidad(evaluacion['criticidad'])} {evaluacion['estado']}"
            exceso_fmt = f"{evaluacion['porcentaje_exceso']:.2f}%" if isinstance(evaluacion["porcentaje_exceso"], (int, float)) else str(evaluacion["porcentaje_exceso"])

        filas_tabla.append({
            "Parámetro": nombre.capitalize(),
            "Valor": val_display,
            "Límite ECA": str(evaluacion["limite_eca"]),
            "Estado": estado_fmt,
            "% Exceso": exceso_fmt,
            "Criticidad": str(evaluacion["criticidad"]),
        })
    st.dataframe(pd.DataFrame(filas_tabla), use_container_width=True, hide_index=True)

    st.markdown("### Parámetros con mayor influencia en la predicción (SHAP)")
    df_shap = pd.DataFrame(
        [{"Variable": k, "Contribución SHAP": v} for k, v in top_shap.items()]
    )
    st.bar_chart(df_shap.set_index("Variable"))

    st.markdown("### Resumen técnico")
    st.info(resumen_tecnico)

    st.markdown("### Recomendaciones")
    st.write(recomendaciones)

    st.caption(f"Fuente probable de contaminación: {fuente_probable}")

    registro = {
        "fecha": helpers.marca_temporal_iso(),
        "inputs_usuario": {
            k: v for k, v in valores_usuario.items() if not k.startswith("_") and not es_campo_vacio(v)
        },
        "resultado_prediccion": round(prediccion_modelo, 2),
        "probabilidades": confianza,
        "recomendacion": recomendaciones,
        "indice_calidad": indice_calidad,
        "clasificacion": clasificacion,
        "nivel_riesgo": nivel_riesgo,
        "confianza_modelo": confianza,
        "modelo": artefactos["metadatos"]["mejor_modelo_nombre"],
        "version_modelo": "v1.0.0",
        "tiempo_prediccion": tiempo_prediccion_ms,
        "cantidad_parametros": cantidad_evaluados,
        "cantidad_parametros_excedidos": len(excedidos),
        "cantidad_metales_excedidos": len(
            [p for p in excedidos if p in eca_rules.CATEGORIAS_PARAMETROS["metales_pesados"]]
        ),
        "porcentaje_contaminacion": round(100 * len(excedidos) / max(cantidad_evaluados, 1), 2) if cantidad_evaluados > 0 else 0.0,
        "parametros": {
            nombre: {
                "valor": ev["valor"],
                "unidad": ev["unidad"],
                "limite_eca": ev["limite_eca"],
                "estado": ev["estado"],
                "criticidad": ev["criticidad"],
            }
            for nombre, ev in detalle_parametros.items()
        },
        "factores_shap": top_shap,
        "contaminantes_principales": excedidos[:5],
        "fuente_probable": fuente_probable,
        "resumen_tecnico": resumen_tecnico,
        "recomendaciones": recomendaciones,
        "dataset_utilizado": "OEFA",
        "accuracy_modelo": artefactos["metricas"][artefactos["metadatos"]["mejor_modelo_nombre"]]["r2"],
        "mae": artefactos["metricas"][artefactos["metadatos"]["mejor_modelo_nombre"]]["mae"],
        "rmse": artefactos["metricas"][artefactos["metadatos"]["mejor_modelo_nombre"]]["rmse"],
        "r2": artefactos["metricas"][artefactos["metadatos"]["mejor_modelo_nombre"]]["r2"],
    }
    return registro


def main() -> None:
    """Punto de entrada único de la interfaz Streamlit."""
    st.title("Sistema Inteligente para Evaluación de Calidad Ambiental del Agua")
    st.caption("Proyecto universitario basado en datos abiertos del OEFA (Perú)")

    if not os.path.exists(os.path.join(MODELS_DIR, "modelo.pkl")):
        st.warning(
            "Aún no existe un modelo entrenado. Ejecuta primero: "
            "`python -m training.train_model`."
        )
        return

    artefactos = cargar_artefactos()
    valores_usuario = construir_formulario()

    if st.button("Evaluar muestra", type="primary"):
        registro = mostrar_resultado(valores_usuario, artefactos)

        if st.checkbox("Guardar esta evaluación en Supabase", value=True):
            supabase_url = os.getenv("SUPABASE_URL")
            supabase_key = os.getenv("SUPABASE_KEY")
            if not supabase_url or not supabase_key:
                st.warning(
                    "Advertencia: No se encontraron SUPABASE_URL o SUPABASE_KEY en .env. "
                    "La evaluación finalizó correctamente pero no se guardó en Supabase."
                )
            else:
                try:
                    guardar_prediccion(registro)
                    st.success("Evaluación guardada en Supabase (tabla predicciones_log).")
                except Exception as error:  # noqa: BLE001
                    st.error(f"No se pudo guardar la evaluación en Supabase: {error}")


if __name__ == "__main__":
    main()
