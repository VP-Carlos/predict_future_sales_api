"""Traducción al español de los errores de validación de Pydantic."""

from typing import Any

from app.config import MAX_FILAS_LOTE

TIPOS_ESPERADOS = {
    "int_type": "un número entero",
    "int_from_float": "un número entero",
    "float_type": "un número",
    "string_type": "un texto",
    "bool_type": "un booleano",
}


def _nombre_columna(loc: tuple[Any, ...]) -> str | None:
    """Obtiene el nombre de la columna a partir de la ubicación del error.

    Args:
        loc: Ubicación del error según Pydantic, por ejemplo
            ("body", "shop_id") o ("shop_id",).

    Returns:
        Nombre de la columna, o None si el error es del cuerpo completo.
    """
    textos = [p for p in loc if isinstance(p, str) and p != "body"]
    return textos[-1] if textos else None


def traducir_error(error: dict[str, Any]) -> str:
    """Convierte un error de Pydantic en un mensaje claro en español.

    Args:
        error: Diccionario de error con las llaves type, loc, msg e input.

    Returns:
        Mensaje en español que explica la causa del error.
    """
    tipo = error.get("type", "")
    columna = _nombre_columna(tuple(error.get("loc", ())))
    valor = error.get("input")
    ctx = error.get("ctx") or {}

    if tipo == "missing":
        if columna is None:
            return "El cuerpo de la solicitud está vacío."
        return f"Falta la columna obligatoria '{columna}'."
    if tipo in TIPOS_ESPERADOS:
        if valor is None:
            return f"La columna '{columna}' no acepta null."
        return (
            f"La columna '{columna}' debe ser "
            f"{TIPOS_ESPERADOS[tipo]}; se recibió {valor!r}."
        )
    if tipo == "finite_number":
        return f"La columna '{columna}' debe ser un número finito."
    if tipo == "greater_than":
        return (
            f"La columna '{columna}' debe ser mayor que {ctx.get('gt')}; "
            f"se recibió {valor!r}."
        )
    if tipo == "greater_than_equal":
        return (
            f"La columna '{columna}' debe ser mayor o igual que "
            f"{ctx.get('ge')}; se recibió {valor!r}."
        )
    if tipo in ("model_type", "model_attributes_type", "dict_type"):
        return "Cada par debe ser un objeto JSON con las columnas."
    if tipo == "list_type":
        return "El cuerpo debe ser un arreglo JSON de pares tienda-producto."
    if tipo == "too_short":
        return "El arreglo está vacío: debe tener al menos 1 par."
    if tipo == "too_long":
        return (
            f"El arreglo tiene {ctx.get('actual_length')} pares; el máximo "
            f"es {MAX_FILAS_LOTE:,}."
        )
    if tipo == "json_invalid":
        return "El cuerpo de la solicitud no es un JSON válido."
    return error.get("msg", "Error de validación.")


def traducir_errores(errores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Traduce una lista de errores conservando el formato de FastAPI.

    Args:
        errores: Errores de validación de Pydantic o FastAPI.

    Returns:
        Lista de diccionarios con loc, msg (en español) y type.
    """
    return [
        {
            "loc": list(e.get("loc", ())),
            "msg": traducir_error(e),
            "type": e.get("type", ""),
        }
        for e in errores
    ]
