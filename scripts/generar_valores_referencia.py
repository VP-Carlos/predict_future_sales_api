"""Genera models/valores_referencia.json a partir de la tabla de entrenamiento.

El API usa este archivo para advertir en el log cuando una fila trae IDs o
categorías que no aparecieron en el entrenamiento, o valores numéricos fuera
del rango observado. Solo se necesita volver a ejecutarlo si se reentrena el
modelo.

Requiere el repositorio de investigación (proyectos #1 y #2) con los CSV de
Kaggle en data/raw y un entorno con sus dependencias. Uso:

    python scripts/generar_valores_referencia.py ../predict-future-sales
"""

import argparse
import json
import sys
from pathlib import Path

RUTA_SALIDA = (
    Path(__file__).resolve().parents[1] / "models" / "valores_referencia.json"
)

# Meses con los que se reentrenó el pipeline completo (notebook 04)
PRIMER_MES_ENTRENAMIENTO = 12
ULTIMO_MES_ENTRENAMIENTO = 33

COLUMNAS_ID = ["shop_id", "item_id", "item_category_id"]
COLUMNAS_CATEGORICAS = ["shop_city", "item_cat_type", "item_cat_subtype"]
COLUMNAS_NUMERICAS = [
    "date_block_num",
    "month",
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


def generar(repo_investigacion: Path) -> dict:
    """Construye la tabla de modelado y resume los valores de entrenamiento.

    Args:
        repo_investigacion: Ruta al repositorio de los proyectos #1 y #2.

    Returns:
        Diccionario con los IDs y categorías vistos y el rango
        (mínimo y máximo) de cada columna numérica.
    """
    # El repositorio de investigación va primero para importar su paquete
    # completo (features.py y dataset.py) y no la copia mínima del API.
    sys.path.insert(0, str(repo_investigacion.resolve()))
    from predict_future_sales import dataset, features

    raw = dataset.load_raw(repo_investigacion / "data" / "raw")
    matriz = features.build_feature_matrix(raw)
    meses = range(PRIMER_MES_ENTRENAMIENTO, ULTIMO_MES_ENTRENAMIENTO + 1)
    entrenamiento = matriz[matriz["date_block_num"].isin(meses)]

    vistos = {
        col: sorted(int(v) for v in entrenamiento[col].unique())
        for col in COLUMNAS_ID
    }
    vistos.update(
        {
            col: sorted(str(v) for v in entrenamiento[col].dropna().unique())
            for col in COLUMNAS_CATEGORICAS
        }
    )
    rangos = {
        col: [
            float(entrenamiento[col].min()),
            float(entrenamiento[col].max()),
        ]
        for col in COLUMNAS_NUMERICAS
    }
    return {
        "meses_entrenamiento": [
            PRIMER_MES_ENTRENAMIENTO,
            ULTIMO_MES_ENTRENAMIENTO,
        ],
        "valores_vistos": vistos,
        "rangos_numericos": rangos,
    }


def main() -> None:
    """Lee los argumentos, genera el resumen y lo guarda en JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "repo_investigacion",
        type=Path,
        help="Ruta al repositorio de los proyectos #1 y #2",
    )
    args = parser.parse_args()
    resumen = generar(args.repo_investigacion)
    RUTA_SALIDA.write_text(
        json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Archivo guardado en {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
