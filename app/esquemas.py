"""Esquemas de Pydantic para las solicitudes y respuestas del API.

Todas las columnas son obligatorias: deben venir en el JSON. Las que el
pipeline sabe imputar aceptan null; las demás exigen un valor. El modo
estricto rechaza texto en las columnas numéricas (por ejemplo "25") en
lugar de convertirlo. Las columnas adicionales se ignoran.
"""

from pydantic import BaseModel, ConfigDict, Field

EJEMPLO_FILA = {
    "date_block_num": 34,
    "shop_id": 31,
    "item_id": 21830,
    "month": 11,
    "item_category_id": 41,
    "shop_city": "Москва",
    "item_cat_type": "Кино",
    "item_cat_subtype": "Коллекционное",
    "item_cnt_month_lag_1": 1.0,
    "item_cnt_month_lag_2": 0.0,
    "item_cnt_month_lag_3": 1.0,
    "item_cnt_month_lag_6": 0.0,
    "item_cnt_month_lag_12": 1.0,
    "item_avg_cnt_lag_1": 0.0909,
    "shop_avg_cnt_lag_1": 0.9871,
    "shop_cat_avg_cnt_lag_1": 0.6111,
    "item_price_last": 1199.0,
    "item_age": 16,
    "item_is_new": 0,
    "shop_item_is_new": 0,
}

DESCRIPCION_LAG = (
    "Ventas del par tienda-producto {n} mes(es) antes, recortadas a "
    "[0, 20]. null si no hubo ventas (se imputa con 0)."
)


class FilaEntrada(BaseModel):
    """Variables de un par tienda-producto, tal como las espera el pipeline.

    Son las columnas que genera build_feature_matrix en el repositorio de
    investigación (sin el objetivo item_cnt_month).
    """

    model_config = ConfigDict(
        strict=True,
        extra="ignore",
        allow_inf_nan=False,
        json_schema_extra={"examples": [EJEMPLO_FILA]},
    )

    date_block_num: int = Field(
        description="Mes consecutivo a predecir (0 = enero 2013, "
        "34 = noviembre 2015)."
    )
    shop_id: int = Field(description="ID de la tienda.")
    item_id: int = Field(description="ID del producto.")
    month: int = Field(description="Mes del año (1 a 12).")
    item_category_id: int = Field(description="ID de la categoría.")
    shop_city: str | None = Field(
        description="Ciudad de la tienda. null en tiendas sin ubicación "
        "física (se imputa con la moda)."
    )
    item_cat_type: str = Field(
        description="Tipo de categoría (texto antes de ' - ')."
    )
    item_cat_subtype: str | None = Field(
        description="Subtipo de categoría (texto después de ' - '). null "
        "si la categoría no tiene subtipo (se imputa con la moda)."
    )
    item_cnt_month_lag_1: float | None = Field(
        ge=0, description=DESCRIPCION_LAG.format(n=1)
    )
    item_cnt_month_lag_2: float | None = Field(
        ge=0, description=DESCRIPCION_LAG.format(n=2)
    )
    item_cnt_month_lag_3: float | None = Field(
        ge=0, description=DESCRIPCION_LAG.format(n=3)
    )
    item_cnt_month_lag_6: float | None = Field(
        ge=0, description=DESCRIPCION_LAG.format(n=6)
    )
    item_cnt_month_lag_12: float | None = Field(
        ge=0, description=DESCRIPCION_LAG.format(n=12)
    )
    item_avg_cnt_lag_1: float | None = Field(
        ge=0,
        description="Venta media del producto por tienda el mes anterior. "
        "null si no se vendió (se imputa con 0).",
    )
    shop_avg_cnt_lag_1: float | None = Field(
        ge=0,
        description="Venta media por producto de la tienda el mes "
        "anterior. null se imputa con 0.",
    )
    shop_cat_avg_cnt_lag_1: float | None = Field(
        ge=0,
        description="Venta media por producto de la categoría en la "
        "tienda el mes anterior. null se imputa con 0.",
    )
    item_price_last: float | None = Field(
        gt=0,
        description="Último precio promedio conocido del producto antes "
        "del mes. null si nunca se vendió (se imputa con la mediana).",
    )
    item_age: int = Field(
        description="Meses desde la primera venta del producto."
    )
    item_is_new: int = Field(
        description="1 si el producto no tiene ventas previas, 0 si sí."
    )
    shop_item_is_new: int = Field(
        description="1 si el producto nunca se vendió en la tienda, 0 si sí."
    )


class RespuestaPrediccion(BaseModel):
    """Respuesta de /predict_one_row."""

    uuid: str = Field(description="Identificador único de la solicitud.")
    item_cnt_month: float = Field(
        description="Ventas mensuales estimadas (unidades)."
    )
    timestamp: str = Field(
        description="Fecha y hora de la solicitud (YYYY-MM-DD HH:MM:SS)."
    )


class ResultadoFila(BaseModel):
    """Resultado de un par dentro de /predict_multiple_rows."""

    uuid: str = Field(description="Identificador único del par.")
    item_cnt_month: float | None = Field(
        description="Ventas mensuales estimadas; null si la fila falló."
    )
    timestamp: str = Field(
        description="Fecha y hora del lote (YYYY-MM-DD HH:MM:SS)."
    )
    error: str | None = Field(
        description="Motivo del fallo de la fila; null si se predijo."
    )


class RespuestaSalud(BaseModel):
    """Respuesta de /health."""

    status: str = Field(description="'ok' si el API puede predecir.")
    modelo_cargado: bool = Field(
        description="Indica si el pipeline se cargó correctamente."
    )
