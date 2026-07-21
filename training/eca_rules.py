"""
training/eca_rules.py

Responsabilidad exclusiva de este archivo:
    Contener TODAS las reglas oficiales ECA (Estándares de Calidad
    Ambiental del Perú) y el Motor ECA que las aplica.

Este archivo NO entrena modelos, NO usa Streamlit y NO se conecta a
Supabase. Solamente reglas ambientales.

El Motor ECA es quien decide si una muestra cumple o no la norma y
construye el Índice de Calidad Ambiental (variable objetivo del
modelo). El modelo de Machine Learning nunca decide esto; solo
aprende a aproximar el índice que este motor calcula.
"""

import math

# --------------------------------------------------------------------
# Mapeo entre el nombre canónico (normativa ECA) y el nombre real de la
# columna en el dataset OEFA (dataset/monitoreo_oefa.xlsx).
# --------------------------------------------------------------------
COLUMN_MAP = {
    "ph": "Potencial de hidrógeno",
    "conductividad": "Conductividad",
    "sodio": "Sodio",
    "cloruros": "Cloruros",
    "fosforo": "Fósforo",
    "hierro": "Hierro",
    "manganeso": "Manganeso",
    "selenio": "Selenio",
    "bario": "Bario",
    "aluminio": "Aluminio",
    "arsenico": "Arsénico",
    "cadmio": "Cadmio",
    "plomo": "Plomo",
    "mercurio": "Mercurio",
    "cobre": "Cobre",
    "zinc": "Zinc",
    "cromo": "Cromo Total",
    "niquel": "Níquel",
    "antimonio": "Antimonio",
    "sst": "Sólidos Suspendidos Totales (SST)",
    # Parámetros sin límite ECA pero usados en ingeniería de características.
    "temperatura": "Temperatura",
    "turbidez": "Turbidez",
    "carbonatos": "Carbonatos",
    "bicarbonatos": "Bicarbonatos",
    "calcio": "Calcio",
    "magnesio": "Magnesio",
    "potasio": "Potasio",
    "sulfatos": "Sulfatos",
    "nitratos": "Nitratos (como N)",
    "nitritos": "Nitritos (como N)",
    "amonio": "Nitrógeno Amoniacal",
    "fosfatos": "Fosfatos",
    "silicio": "Silicio",
}

# Límites oficiales ECA (Parte 2.2 del documento de especificación).
# NUNCA se calculan a partir del dataset (nunca percentiles, medias,
# desviaciones estándar ni máximos observados).
ECA_LIMITS = {
    "ph": {"min": 6.5, "max": 8.5, "unidad": "pH"},
    "conductividad": {"max": 1500, "unidad": "uS/cm"},
    "sodio": {"max": 200, "unidad": "mg/L"},
    "cloruros": {"max": 250, "unidad": "mg/L"},
    "fosforo": {"max": 0.05, "unidad": "mg/L"},
    "hierro": {"max": 0.30, "unidad": "mg/L"},
    "manganeso": {"max": 0.40, "unidad": "mg/L"},
    "selenio": {"max": 0.01, "unidad": "mg/L"},
    "bario": {"max": 0.70, "unidad": "mg/L"},
    "aluminio": {"max": 0.90, "unidad": "mg/L"},
    "arsenico": {"max": 0.01, "unidad": "mg/L"},
    "cadmio": {"max": 0.003, "unidad": "mg/L"},
    "plomo": {"max": 0.01, "unidad": "mg/L"},
    "mercurio": {"max": 0.001, "unidad": "mg/L"},
    "cobre": {"max": 2.0, "unidad": "mg/L"},
    "zinc": {"max": 3.0, "unidad": "mg/L"},
    "cromo": {"max": 0.05, "unidad": "mg/L"},
    "niquel": {"max": 0.02, "unidad": "mg/L"},
    "antimonio": {"max": 0.02, "unidad": "mg/L"},
    "sst": {"max": 100, "unidad": "mg/L"},
}

# Parámetros únicamente informativos: nunca penalizan el índice.
PARAMETROS_SIN_ECA = ["silicio", "potasio", "calcio", "magnesio"]

# Categorías de parámetros (Parte 2.2).
CATEGORIAS_PARAMETROS = {
    "fisicos": ["temperatura", "conductividad", "sst", "turbidez"],
    "acido_base": ["ph", "carbonatos", "bicarbonatos"],
    "sales": ["calcio", "magnesio", "sodio", "potasio", "cloruros", "sulfatos"],
    "nutrientes": ["nitratos", "nitritos", "amonio", "fosforo", "fosfatos"],
    "metales_pesados": [
        "arsenico", "cadmio", "mercurio", "plomo", "cromo", "niquel",
        "antimonio", "selenio", "cobre", "zinc", "hierro", "manganeso",
        "aluminio", "bario",
    ],
    "otros": ["silicio"],
}

# Peso ambiental (puntos) por categoría — Matriz de Pesos, Parte 2.2.
PESOS_CATEGORIA = {
    "metales_pesados": 15,
    "nutrientes": 8,
    "sales": 4,
    "acido_base": 4,
    "fisicos": 2,
    "otros": 0,
}

# Interpretación / posible origen por contaminante (Partes 2.2 y 3.3).
INTERPRETACION_PARAMETRO = {
    "mercurio": "posible contaminación por actividad minera",
    "arsenico": "posible actividad minera o geología natural",
    "cadmio": "posible origen en descargas industriales",
    "plomo": "riesgo para la salud, especialmente en niños",
    "cromo": "posible origen en descargas industriales",
    "niquel": "posible origen industrial o geológico",
    "antimonio": "posible origen industrial o minero",
    "hierro": "corrosión de tuberías o actividad minera",
    "manganeso": "corrosión natural o actividad minera",
    "fosforo": "posible eutrofización de origen agrícola",
    "fosfatos": "posible eutrofización de origen agrícola",
    "nitratos": "posible actividad agrícola",
    "nitritos": "posible actividad agrícola o aguas residuales",
    "amonio": "posible presencia de aguas residuales",
    "conductividad": "exceso de sales disueltas o descargas industriales",
    "sodio": "posible salinización o descargas industriales",
    "cloruros": "posible salinización o descargas industriales",
    "sst": "presencia de sólidos en suspensión, posible erosión o vertidos",
    "ph": "alteración del equilibrio ácido-base del agua",
    "aluminio": "posible origen geológico o tratamiento de agua",
    "bario": "posible origen industrial o geológico",
    "selenio": "posible origen minero o industrial",
    "cobre": "posible origen minero o de tuberías",
    "zinc": "posible origen minero o industrial",
}

RECOMENDACION_PARAMETRO = {
    "mercurio": "revisar actividad minera cercana, monitorear sedimentos y evaluar bioacumulación",
    "arsenico": "investigar fuentes minero-industriales y geología local",
    "cadmio": "inspeccionar descargas industriales cercanas",
    "plomo": "investigar fuentes industriales y emitir alerta sanitaria",
    "cromo": "identificar y controlar descargas industriales",
    "niquel": "evaluar procesos industriales cercanos",
    "antimonio": "evaluar procesos industriales y mineros cercanos",
    "hierro": "evaluar corrosión de tuberías y actividad minera",
    "manganeso": "evaluar corrosión natural y actividad minera",
    "fosforo": "evaluar uso de fertilizantes e inspeccionar descargas agrícolas",
    "fosfatos": "evaluar uso de fertilizantes e inspeccionar descargas agrícolas",
    "nitratos": "inspeccionar descargas agrícolas y revisar fertilización",
    "nitritos": "inspeccionar descargas agrícolas y aguas residuales",
    "amonio": "revisar posibles descargas de aguas residuales domésticas",
    "conductividad": "evaluar salinidad y revisar descargas industriales",
    "sodio": "evaluar procesos de salinización de la fuente",
    "cloruros": "evaluar procesos de salinización y descargas industriales",
    "sst": "identificar fuentes de erosión o vertidos de sólidos",
    "ph": "identificar descargas ácidas o alcalinas en la cuenca",
    "aluminio": "monitorear procesos geológicos o de tratamiento",
    "bario": "monitorear procesos industriales cercanos",
    "selenio": "monitorear procesos mineros cercanos",
    "cobre": "monitorear procesos mineros o corrosión de tuberías",
    "zinc": "monitorear procesos mineros o industriales",
}

# Combinaciones de parámetros excedidos -> fuente probable (Parte 3.3).
FUENTES_PROBABLES = [
    ({"mercurio", "arsenico", "cadmio"}, "Actividad minera"),
    ({"fosforo", "nitratos", "fosfatos", "nitritos"}, "Actividad agrícola"),
    ({"conductividad", "cloruros", "sodio"}, "Descargas industriales"),
    ({"amonio", "sst"}, "Aguas residuales"),
    ({"hierro", "manganeso"}, "Corrosión natural o actividad minera"),
]

CLASIFICACION_RANGOS = [
    (95, 100, "Excelente", "Muy Bajo"),
    (90, 95, "Muy Buena", "Bajo"),
    (80, 90, "Buena", "Bajo"),
    (65, 80, "Aceptable", "Moderado"),
    (50, 65, "Regular", "Alto"),
    (30, 50, "Mala", "Muy Alto"),
    (10, 30, "Muy Mala", "Crítico"),
    (0, 10, "Crítica", "Emergencia Ambiental"),
]


def _categoria_de(nombre: str) -> str:
    """Retorna la categoría ambiental de un parámetro canónico."""
    for categoria, parametros in CATEGORIAS_PARAMETROS.items():
        if nombre in parametros:
            return categoria
    return "otros"


def _peso_de(nombre: str) -> float:
    """Retorna el peso ambiental (puntos) de un parámetro."""
    if nombre in PARAMETROS_SIN_ECA:
        return 0
    return PESOS_CATEGORIA.get(_categoria_de(nombre), 0)


def _nivel_criticidad(porcentaje_exceso: float) -> str:
    """Nivel de criticidad según el porcentaje de exceso (Parte 2.2)."""
    if porcentaje_exceso <= 0:
        return "Conforme"
    if porcentaje_exceso <= 20:
        return "Leve"
    if porcentaje_exceso <= 100:
        return "Moderado"
    if porcentaje_exceso <= 500:
        return "Alto"
    return "Crítico"


def evaluar_parametro(nombre: str, valor) -> dict:
    """Evalúa un parámetro contra su límite ECA.

    `nombre` es la clave canónica (ej. "mercurio", "ph").
    Retorna un diccionario con estado, límite, exceso, veces que supera
    el límite, criticidad, peso ambiental e interpretación/recomendación.
    """
    resultado = {
        "nombre": nombre,
        "valor": valor,
        "unidad": None,
        "limite_eca": None,
        "estado": "Sin límite ECA",
        "porcentaje_exceso": 0.0,
        "veces_supera": 1.0,
        "criticidad": "Informativo",
        "peso": 0,
        "interpretacion": None,
        "recomendacion": None,
    }

    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        resultado["estado"] = "Sin dato"
        return resultado

    if nombre in PARAMETROS_SIN_ECA or nombre not in ECA_LIMITS:
        return resultado

    limite = ECA_LIMITS[nombre]
    resultado["unidad"] = limite.get("unidad")
    resultado["peso"] = _peso_de(nombre)
    resultado["interpretacion"] = INTERPRETACION_PARAMETRO.get(nombre)
    resultado["recomendacion"] = RECOMENDACION_PARAMETRO.get(nombre)

    if "min" in limite and "max" in limite:
        # Parámetro con rango (ej. pH).
        resultado["limite_eca"] = f'{limite["min"]} - {limite["max"]}'
        if limite["min"] <= valor <= limite["max"]:
            resultado["estado"] = "Conforme"
            resultado["criticidad"] = "Conforme"
            return resultado
        limite_cercano = limite["min"] if valor < limite["min"] else limite["max"]
        exceso_abs = abs(valor - limite_cercano)
        porcentaje = (exceso_abs / limite_cercano) * 100 if limite_cercano else 0.0
        veces = valor / limite_cercano if limite_cercano else 1.0
    else:
        # Parámetro solo con máximo.
        limite_max = limite["max"]
        resultado["limite_eca"] = limite_max
        if valor <= limite_max:
            resultado["estado"] = "Conforme"
            resultado["criticidad"] = "Conforme"
            return resultado
        porcentaje = ((valor - limite_max) / limite_max) * 100 if limite_max else 0.0
        veces = valor / limite_max if limite_max else 1.0

    resultado["estado"] = "No Conforme"
    resultado["porcentaje_exceso"] = round(porcentaje, 2)
    resultado["veces_supera"] = round(veces, 2)
    resultado["criticidad"] = _nivel_criticidad(porcentaje)
    return resultado


def calcular_indice_calidad(muestra: dict) -> dict:
    """Calcula el Índice de Calidad Ambiental (0-100) de una muestra.

    `muestra` es un diccionario {clave_canonica: valor}. El índice
    comienza en 100 y cada parámetro no conforme resta:
        penalizacion = peso * log(veces_supera + 1)
    Retorna el índice, el detalle por parámetro y la lista de
    parámetros excedidos.
    """
    indice = 100.0
    detalle = {}
    excedidos = []

    for nombre, valor in muestra.items():
        evaluacion = evaluar_parametro(nombre, valor)
        detalle[nombre] = evaluacion
        if evaluacion["estado"] == "No Conforme":
            penalizacion = evaluacion["peso"] * math.log(evaluacion["veces_supera"] + 1)
            indice -= penalizacion
            evaluacion["penalizacion"] = round(penalizacion, 4)
            excedidos.append(nombre)

    indice = max(0.0, min(100.0, indice))

    return {
        "indice_calidad": round(indice, 2),
        "detalle_parametros": detalle,
        "parametros_excedidos": excedidos,
    }


def clasificar_indice(indice: float) -> tuple:
    """Retorna (clasificación, nivel_de_riesgo) para un índice 0-100."""
    for minimo, maximo, clasificacion, riesgo in CLASIFICACION_RANGOS:
        if (minimo <= indice < maximo) or (maximo == 100 and indice == 100):
            return clasificacion, riesgo
    return "Crítica", "Emergencia Ambiental"


def detectar_fuente_probable(parametros_excedidos: list) -> str:
    """Infiere la fuente probable de contaminación (Parte 3.3)."""
    excedidos_set = set(parametros_excedidos)
    fuentes = [
        fuente for combinacion, fuente in FUENTES_PROBABLES
        if combinacion & excedidos_set
    ]
    if not fuentes:
        return "No determinado"
    if len(fuentes) == 1:
        return fuentes[0]
    return "Origen mixto (" + ", ".join(dict.fromkeys(fuentes)) + ")"


def generar_recomendaciones(parametros_excedidos: list) -> str:
    """Construye dinámicamente el texto de recomendaciones."""
    if not parametros_excedidos:
        return (
            "No se identificaron parámetros fuera del ECA. "
            "Se recomienda mantener el monitoreo periódico habitual."
        )

    lineas = []
    for nombre in parametros_excedidos:
        recomendacion = RECOMENDACION_PARAMETRO.get(nombre)
        if recomendacion:
            lineas.append(f"{nombre.capitalize()}: {recomendacion}.")
    return " ".join(lineas)


def generar_resumen_tecnico(indice: float, clasificacion: str, parametros_excedidos: list) -> str:
    """Construye dinámicamente el informe técnico resumido (Parte 3.2/3.3)."""
    cantidad = len(parametros_excedidos)
    if cantidad == 0:
        return (
            f"La muestra presenta un Índice de Calidad Ambiental de {indice} puntos, "
            f"clasificándose como '{clasificacion}'. No se identificaron parámetros "
            f"fuera del Estándar de Calidad Ambiental (ECA)."
        )

    nombres = ", ".join(p.capitalize() for p in parametros_excedidos[:4])
    fuente = detectar_fuente_probable(parametros_excedidos)
    return (
        f"La muestra presenta un Índice de Calidad Ambiental de {indice} puntos, "
        f"clasificándose como '{clasificacion}'. Se identificaron {cantidad} "
        f"parámetro(s) fuera del ECA. Los contaminantes con mayor impacto fueron "
        f"{nombres}. La fuente probable asociada es: {fuente}. "
        f"Se recomienda una evaluación técnica y ampliar el monitoreo ambiental."
    )
