# API de predicción de ventas - Predict Future Sales

API construido con **FastAPI**, **Uvicorn** y **Pydantic** que expone el
pipeline completo del Proyecto #2 (preprocesamiento con `feature-engine` +
`RandomForestRegressor`) para estimar las ventas mensuales
(`item_cnt_month`) de un producto en una tienda.

El pipeline se carga **una sola vez** al iniciar el API y se reutiliza en
todas las solicitudes.

## Estructura

```
predict_future_sales_api/
├── app/
│   ├── main.py          # Aplicación FastAPI y endpoints
│   ├── config.py        # Rutas y constantes (columnas, rangos, límites)
│   ├── esquemas.py      # Esquemas de Pydantic de entrada y respuesta
│   ├── modelo.py        # Carga del pipeline, predicción y advertencias
│   ├── errores.py       # Mensajes de error de validación en español
│   └── registro.py      # Configuración de logs/api.log
├── models/
│   ├── full_pipeline.pkl        # Pipeline completo (30 MB)
│   └── valores_referencia.json  # IDs, categorías y rangos del entrenamiento
├── predict_future_sales/
│   ├── __init__.py
│   └── transformers.py  # Mapper y DowncastFloat32 (necesarios para el .pkl)
├── scripts/
│   └── generar_valores_referencia.py
├── logs/                # Se crea al iniciar el API (no se versiona)
└── requirements.txt
```

## Instalación y ejecución

Requiere **Python 3.12** (el modelo se entrenó con Python 3.12.10).

```bash
cd predict_future_sales_api
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload        # http://127.0.0.1:8000
```

- Documentación interactiva (Swagger): <http://127.0.0.1:8000/docs>
- Las versiones de `scikit-learn`, `feature-engine`, `pandas`, `numpy`,
  `scipy` y `joblib` en `requirements.txt` son las mismas del entorno de
  entrenamiento. Cambiarlas puede impedir cargar el `.pkl` o alterar las
  predicciones.

### Archivo del modelo

El archivo `models/full_pipeline.pkl` **está incluido en el repositorio**
(30 MB, dentro del límite de GitHub). Se genera en el notebook
`04_model_training_n_tunning.ipynb` del repositorio de los proyectos #1 y #2
(`predict-future-sales`), en su carpeta `models/`. Si se reentrena el modelo,
basta con copiar el nuevo archivo en `models/` y regenerar los valores de
referencia:

```bash
python scripts/generar_valores_referencia.py ../predict-future-sales
```

El `.pkl` contiene las clases propias `Mapper` y `DowncastFloat32`. Para que
`joblib.load` las encuentre, el API incluye una copia de
`predict_future_sales/transformers.py` con la misma ruta de módulo que en el
repositorio de investigación.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| POST | `/predict_one_row` | Predice las ventas mensuales de **un** par tienda-producto |
| POST | `/predict_multiple_rows` | Predice las ventas mensuales de **1 a 1,000** pares tienda-producto |
| GET | `/health` | Indica que el API está activo y que el modelo fue cargado correctamente |

### Ejemplo con curl

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{
    "date_block_num": 34, "shop_id": 31, "item_id": 21830, "month": 11,
    "item_category_id": 41, "shop_city": "Москва", "item_cat_type": "Кино",
    "item_cat_subtype": "Коллекционное",
    "item_cnt_month_lag_1": 1.0, "item_cnt_month_lag_2": 0.0,
    "item_cnt_month_lag_3": 1.0, "item_cnt_month_lag_6": 0.0,
    "item_cnt_month_lag_12": 1.0, "item_avg_cnt_lag_1": 0.0909,
    "shop_avg_cnt_lag_1": 0.9871, "shop_cat_avg_cnt_lag_1": 0.6111,
    "item_price_last": 1199.0, "item_age": 16,
    "item_is_new": 0, "shop_item_is_new": 0
  }'
```

Respuesta (200):

```json
{
  "uuid": "eaecc38d-2675-4690-b005-f8c44d79e4a1",
  "item_cnt_month": 0.5147,
  "timestamp": "2026-12-10 22:35:05"
}
```

En la terminal de Windows (cmd o PowerShell) es más simple guardar el JSON
en un archivo y enviarlo con `curl -d @fila.json ...`.

### `/predict_multiple_rows`

Recibe un **arreglo JSON** (sin llave contenedora) de 1 a 1,000 objetos con
las mismas columnas que `/predict_one_row`, y devuelve una lista con un
resultado por par, **en el mismo orden de la entrada**:

```json
[
  {"uuid": "d27712db-...", "item_cnt_month": 0.4824,
   "timestamp": "2026-12-10 22:33:34", "error": null},
  {"uuid": "a1458f78-...", "item_cnt_month": null,
   "timestamp": "2026-12-10 22:33:34",
   "error": "La columna 'item_price_last' debe ser un número; se recibió 'caro'."}
]
```

- Cada par tiene su propio `uuid`; el `timestamp` es el mismo para todo el
  lote.
- Una fila inválida **no detiene el lote**: trae `item_cnt_month: null` y el
  motivo en `error`; las demás se predicen igual.
- Responde **422 para todo el lote** si el cuerpo no es un arreglo, está
  vacío o tiene más de 1,000 pares.

### `/health`

```json
{"status": "ok", "modelo_cargado": true}
```

Si el pipeline no se pudo cargar al iniciar, responde 503 con
`{"status": "error", "modelo_cargado": false}` y los endpoints de predicción
responden 503.

## Formato de entrada

Un objeto JSON plano con las **20 columnas que recibe el pipeline**: son las
que genera `build_feature_matrix` (`predict_future_sales/features.py` del
repositorio de investigación). Los lags no se calculan dentro del pipeline
porque requieren el historial de ventas; quien llama al API (la web app) debe
enviarlos ya calculados.

- **Todas las columnas son obligatorias**: deben venir en el JSON. Las que
  el pipeline imputa aceptan `null`; las demás exigen un valor.
- Las columnas adicionales se ignoran.
- Las columnas numéricas no aceptan texto, ni siquiera un número escrito
  como texto (`"3"`).
- El API **no rechaza valores raros** (IDs no vistos, valores fuera de
  rango): los advierte en el log y responde igual. Tampoco valida la
  coherencia entre columnas (por ejemplo, que `month` corresponda a
  `date_block_num`); eso le corresponde a la web app.

| Columna | Descripción | Tipo | Valores válidos |
|---|---|---|---|
| `date_block_num` | Mes consecutivo a predecir | entero | 0 = enero 2013, ..., 33 = octubre 2015, 34 = noviembre 2015. El modelo se entrenó con los meses 12 a 33 |
| `shop_id` | ID de la tienda | entero | 0 a 59. Las tiendas 0, 1 y 11 se unifican con 57, 58 y 10 |
| `item_id` | ID del producto (el pipeline lo descarta, pero debe venir) | entero | 0 a 22,169 (catálogo `items.csv`) |
| `month` | Mes del año del mes a predecir | entero | 1 a 12 (`date_block_num % 12 + 1`) |
| `item_category_id` | ID de la categoría del producto | entero | 0 a 83 |
| `shop_city` | Ciudad de la tienda (primera palabra del nombre, en ruso) | texto o `null` | Una de las 28 ciudades, por ejemplo `"Москва"`, `"СПб"`, `"Казань"`. `null` para tiendas sin ubicación física (se imputa con `"Москва"`) |
| `item_cat_type` | Tipo de categoría (texto antes de `" - "`) | texto | Uno de los 17 tipos, por ejemplo `"Игры"`, `"Кино"`, `"Музыка"`, `"Книги"`, `"Подарки"`, `"Игры PC"` |
| `item_cat_subtype` | Subtipo de categoría (texto después de `" - "`) | texto o `null` | Por ejemplo `"PS4"`, `"DVD"`, `"Blu-Ray"`. `null` si la categoría no tiene subtipo (se imputa con `"DVD"`) |
| `item_cnt_month_lag_1` | Ventas del par tienda-producto 1 mes antes | número o `null` | 0 a 20 (recortado como el objetivo). `null` = sin ventas, se imputa con 0 |
| `item_cnt_month_lag_2` | Ventas del par 2 meses antes | número o `null` | 0 a 20; `null` se imputa con 0 |
| `item_cnt_month_lag_3` | Ventas del par 3 meses antes | número o `null` | 0 a 20; `null` se imputa con 0 |
| `item_cnt_month_lag_6` | Ventas del par 6 meses antes | número o `null` | 0 a 20; `null` se imputa con 0 |
| `item_cnt_month_lag_12` | Ventas del par 12 meses antes | número o `null` | 0 a 20; `null` se imputa con 0 |
| `item_avg_cnt_lag_1` | Venta media del producto por tienda el mes anterior | número o `null` | 0 a 20; `null` se imputa con 0 |
| `shop_avg_cnt_lag_1` | Venta media por producto de la tienda el mes anterior | número o `null` | >= 0 (0 a 1.8 en el entrenamiento); `null` se imputa con 0 |
| `shop_cat_avg_cnt_lag_1` | Venta media por producto de la categoría en la tienda el mes anterior | número o `null` | 0 a 20; `null` se imputa con 0 |
| `item_price_last` | Último precio promedio conocido del producto antes del mes (rublos) | número o `null` | > 0 (0.1 a 36,990 en el entrenamiento). `null` si nunca se vendió (se imputa con la mediana, 323.5) |
| `item_age` | Meses desde la primera venta del producto | entero | >= 0 (0 a 33 en el entrenamiento) |
| `item_is_new` | El producto no tiene ventas previas | entero | 0 o 1 |
| `shop_item_is_new` | El producto nunca se vendió en esa tienda | entero | 0 o 1 |

Los conteos deben ser >= 0 y el precio > 0: el pipeline aplica logaritmos a
esas columnas y no puede procesar otros valores, por lo que se responden con
422.

## Respuesta y errores

- `item_cnt_month` se recorta al rango del objetivo de entrenamiento
  [0, 20] y se redondea a 4 decimales, igual que en el notebook 05.
- **422**: falta una columna obligatoria, una columna numérica trae texto,
  una columna que no admite nulos trae `null`, el cuerpo está vacío o no es
  JSON válido, o el lote no es un arreglo, está vacío o supera 1,000 pares.
  El cuerpo trae `detail` con la causa en español:

  ```json
  {"detail": [{"loc": ["body", "item_cat_type"],
               "msg": "Falta la columna obligatoria 'item_cat_type'.",
               "type": "missing"}]}
  ```

- **500**: el modelo generó un valor no numérico o infinito
  (`{"detail": "El modelo generó un valor no numérico o infinito."}`). En
  `/predict_multiple_rows` ese caso se informa en el campo `error` de la fila
  afectada, para no perder el resto del lote.

## Registro (logs)

Cada solicitud se guarda en `logs/api.log` con su `uuid`, junto con las
advertencias:

- IDs o categorías no vistos en el entrenamiento (`shop_id`, `item_id`,
  `item_category_id`, `shop_city`, `item_cat_type`, `item_cat_subtype`).
- Valores nulos que el pipeline imputa, con el valor de imputación.
- Valores numéricos fuera del rango observado en el entrenamiento (salvo
  `date_block_num`, porque predecir meses futuros es el uso esperado).
- Predicciones fuera del rango esperado [0, 20].
- Solicitudes rechazadas con 422 y errores 500.

```
2026-12-10 22:33:35 | INFO | uuid=09e6a152-... | /predict_one_row | shop_id=99 item_id=99999 date_block_num=34
2026-12-10 22:33:35 | WARNING | uuid=09e6a152-... | advertencia: shop_id=99 no se vio en el entrenamiento
2026-12-10 22:33:35 | WARNING | uuid=09e6a152-... | advertencia: item_price_last es null; se imputa con 323.5
2026-12-10 22:33:35 | INFO | uuid=09e6a152-... | item_cnt_month=0.6591
```

Los valores de referencia (IDs, categorías y rangos vistos en los meses 12 a
33) están en `models/valores_referencia.json` y se generan con
`scripts/generar_valores_referencia.py`.
