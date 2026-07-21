"""
utils/helpers.py

Responsabilidad exclusiva de este archivo:
    Funciones auxiliares de conversión, formato y utilidades varias
    usadas por app.py.

Nada relacionado con entrenamiento, Motor ECA o Supabase.
"""

from datetime import datetime, timezone


def formatear_porcentaje(valor: float) -> str:
    """Formatea un número como porcentaje con signo (+/-) y 1 decimal."""
    signo = "+" if valor >= 0 else ""
    return f"{signo}{valor:.1f}%"


def color_por_criticidad(criticidad: str) -> str:
    """Retorna el color asociado a un nivel de criticidad (Parte 2.2)."""
    colores = {
        "Conforme": "🟢",
        "Leve": "🟡",
        "Moderado": "🟠",
        "Alto": "🔴",
        "Crítico": "🟤",
        "Informativo": "⚪",
        "Sin dato": "⚪",
    }
    return colores.get(criticidad, "⚪")


def marca_temporal_iso() -> str:
    """Retorna la marca de tiempo actual en formato ISO 8601 (UTC)."""
    return datetime.now(timezone.utc).isoformat()
