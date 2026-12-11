"""Configuración del API: rutas de archivos y constantes del modelo."""

from pathlib import Path

DIRECTORIO_BASE = Path(__file__).resolve().parents[1]
RUTA_MODELO = DIRECTORIO_BASE / "models" / "full_pipeline.pkl"
RUTA_REFERENCIA = DIRECTORIO_BASE / "models" / "valores_referencia.json"
RUTA_LOG = DIRECTORIO_BASE / "logs" / "api.log"

# Columnas de entrada del pipeline, en el orden de entrenamiento
# (salida de build_feature_matrix sin el objetivo, notebooks 03 a 05).
COLUMNAS_ENTRADA = [
    "date_block_num",
    "shop_id",
    "item_id",
    "month",
    "item_category_id",
    "shop_city",
    "item_cat_type",
    "item_cat_subtype",
    "item_cnt_month_lag_1",
    "item_cnt_month_lag_2",
    "item_cnt_month_lag_3",
    "item_cnt_month_lag_6",
    "item_cnt_month_lag_12",
    "item_avg_cnt_lag_1",
    "shop_avg_cnt_lag_1",
    "shop_cat_avg_cnt_lag_1",
    "item_price_last",
    "item_age",
    "item_is_new",
    "shop_item_is_new",
]

# Columnas continuas: se convierten a float32, el mismo tipo que tenían en
# la tabla de entrenamiento, para reproducir exactamente las predicciones.
COLUMNAS_FLOAT32 = [
    "item_cnt_month_lag_1",
    "item_cnt_month_lag_2",
    "item_cnt_month_lag_3",
    "item_cnt_month_lag_6",
    "item_cnt_month_lag_12",
    "item_avg_cnt_lag_1",
    "shop_avg_cnt_lag_1",
    "shop_cat_avg_cnt_lag_1",
    "item_price_last",
]

# Columnas con ID o categoría que se comparan con las vistas en el
# entrenamiento para advertir en el log.
COLUMNAS_CON_VOCABULARIO = [
    "shop_id",
    "item_id",
    "item_category_id",
    "shop_city",
    "item_cat_type",
    "item_cat_subtype",
]

# date_block_num no se compara con su rango de entrenamiento (12 a 33):
# predecir meses posteriores es justamente el uso esperado del modelo.
COLUMNAS_SIN_REVISION_RANGO = ["date_block_num"]

# Rango del objetivo en el entrenamiento: item_cnt_month se recortó a
# [0, 20], igual que en la competencia de Kaggle. Las predicciones se
# recortan al mismo rango, como en el notebook 05.
RANGO_PREDICCION = (0.0, 20.0)
DECIMALES_PREDICCION = 4

MAX_FILAS_LOTE = 1_000
FORMATO_TIMESTAMP = "%Y-%m-%d %H:%M:%S"
