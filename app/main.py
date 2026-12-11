"""API de predicción de ventas mensuales (Predict Future Sales).

Se levanta con:

    uvicorn app.main:app --reload

El pipeline completo (preprocesamiento + RandomForestRegressor) se carga una
sola vez al iniciar el API y se reutiliza en todas las solicitudes.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import (
    FORMATO_TIMESTAMP,
    MAX_FILAS_LOTE,
    RUTA_MODELO,
    RUTA_REFERENCIA,
)
from app.errores import traducir_error, traducir_errores
from app.esquemas import (
    EJEMPLO_FILA,
    FilaEntrada,
    RespuestaPrediccion,
    RespuestaSalud,
    ResultadoFila,
)
from app.modelo import (
    ModeloVentas,
    PrediccionNoFinitaError,
    ajustar_prediccion,
)
from app.registro import obtener_logger

logger = obtener_logger()

MENSAJE_ERROR_INTERNO = "Error interno al generar la predicción."
RESPUESTAS_ERROR: dict[int | str, dict[str, Any]] = {
    422: {"description": "Columna faltante, tipo inválido o cuerpo vacío."},
    500: {"description": "El modelo generó un valor no numérico o infinito."},
    503: {"description": "El modelo no está cargado."},
}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline al iniciar el API.

    Si la carga falla, el API arranca igual para que /health informe el
    problema, y los endpoints de predicción responden 503.

    Args:
        app: Aplicación de FastAPI.

    Yields:
        Control a FastAPI mientras el API está activo.
    """
    try:
        app.state.modelo = ModeloVentas(RUTA_MODELO, RUTA_REFERENCIA)
        logger.info("Pipeline cargado desde %s", RUTA_MODELO)
    except Exception:
        app.state.modelo = None
        logger.exception("No se pudo cargar el pipeline desde %s", RUTA_MODELO)
    yield


app = FastAPI(
    title="API de predicción de ventas - Predict Future Sales",
    description=(
        "Estima las ventas mensuales (item_cnt_month) de un producto en una "
        "tienda con el pipeline completo del Proyecto #2 "
        "(preprocesamiento + RandomForestRegressor)."
    ),
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


def _ahora() -> str:
    """Devuelve la fecha y hora actual en formato YYYY-MM-DD HH:MM:SS."""
    return datetime.now().strftime(FORMATO_TIMESTAMP)


def _obtener_modelo(request: Request) -> ModeloVentas:
    """Obtiene el modelo cargado al iniciar el API.

    Args:
        request: Solicitud actual.

    Returns:
        Instancia de ModeloVentas.

    Raises:
        HTTPException: 503 si el pipeline no se pudo cargar.
    """
    modelo = getattr(request.app.state, "modelo", None)
    if modelo is None:
        raise HTTPException(
            status_code=503, detail="El modelo no está cargado."
        )
    return modelo


def _registrar_advertencias(id_solicitud: str, avisos: list[str]) -> None:
    """Escribe en el log cada advertencia asociada a una solicitud.

    Args:
        id_solicitud: UUID de la solicitud o del par.
        avisos: Mensajes de advertencia.
    """
    for aviso in avisos:
        logger.warning("uuid=%s | advertencia: %s", id_solicitud, aviso)


@app.exception_handler(RequestValidationError)
async def manejar_error_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa del error en español y lo registra.

    Args:
        request: Solicitud rechazada.
        exc: Error de validación generado por FastAPI.

    Returns:
        Respuesta 422 con el campo detail.
    """
    detalle = traducir_errores(list(exc.errors()))
    logger.warning(
        "uuid=%s | %s | solicitud rechazada (422): %s",
        uuid4(),
        request.url.path,
        " ".join(d["msg"] for d in detalle),
    )
    return JSONResponse(status_code=422, content={"detail": detalle})


@app.get("/health", response_model=RespuestaSalud, responses=RESPUESTAS_ERROR)
def health(request: Request) -> RespuestaSalud | JSONResponse:
    """Indica si el API está activo y si el modelo se cargó correctamente."""
    if getattr(request.app.state, "modelo", None) is None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "modelo_cargado": False},
        )
    return RespuestaSalud(status="ok", modelo_cargado=True)


@app.post(
    "/predict_one_row",
    response_model=RespuestaPrediccion,
    responses=RESPUESTAS_ERROR,
)
def predict_one_row(
    fila: FilaEntrada, request: Request
) -> RespuestaPrediccion:
    """Predice las ventas mensuales de un par tienda-producto."""
    modelo = _obtener_modelo(request)
    id_solicitud = str(uuid4())
    timestamp = _ahora()
    datos = fila.model_dump()
    logger.info(
        "uuid=%s | /predict_one_row | shop_id=%s item_id=%s date_block_num=%s",
        id_solicitud,
        datos["shop_id"],
        datos["item_id"],
        datos["date_block_num"],
    )
    _registrar_advertencias(id_solicitud, modelo.advertencias(datos))

    try:
        valor, aviso = ajustar_prediccion(modelo.predecir([datos])[0])
    except PrediccionNoFinitaError as error:
        logger.error("uuid=%s | error 500: %s", id_solicitud, error)
        raise HTTPException(status_code=500, detail=str(error)) from error
    except Exception as error:
        logger.exception("uuid=%s | error 500 en el pipeline", id_solicitud)
        raise HTTPException(
            status_code=500, detail=MENSAJE_ERROR_INTERNO
        ) from error

    if aviso:
        _registrar_advertencias(id_solicitud, [aviso])
    logger.info("uuid=%s | item_cnt_month=%s", id_solicitud, valor)
    return RespuestaPrediccion(
        uuid=id_solicitud, item_cnt_month=valor, timestamp=timestamp
    )


# El cuerpo se recibe como lista genérica para validar cada par por
# separado: una fila inválida no debe rechazar todo el lote. La
# documentación de Swagger sí muestra el esquema de cada par.
ESQUEMA_LOTE = {
    "requestBody": {
        "content": {
            "application/json": {
                "schema": {
                    "items": {"$ref": "#/components/schemas/FilaEntrada"}
                }
            }
        }
    }
}


@app.post(
    "/predict_multiple_rows",
    response_model=list[ResultadoFila],
    responses=RESPUESTAS_ERROR,
    openapi_extra=ESQUEMA_LOTE,
)
def predict_multiple_rows(
    request: Request,
    filas: Annotated[
        list[Any],
        Body(
            min_length=1,
            max_length=MAX_FILAS_LOTE,
            openapi_examples={
                "dos_pares": {
                    "summary": "Lote de dos pares",
                    "value": [
                        EJEMPLO_FILA,
                        {**EJEMPLO_FILA, "item_id": 5037, "shop_id": 5},
                    ],
                }
            },
        ),
    ],
) -> list[ResultadoFila]:
    """Predice las ventas mensuales de 1 a 1,000 pares tienda-producto.

    Devuelve un resultado por par, en el mismo orden de la entrada. Una
    fila inválida trae item_cnt_month en null y el motivo en error; las
    demás se predicen igual.
    """
    modelo = _obtener_modelo(request)
    timestamp = _ahora()
    # Cada par recibe su propio uuid; el del lote solo se usa en el log
    id_lote = str(uuid4())
    ids = [str(uuid4()) for _ in filas]
    errores: dict[int, str] = {}
    validas: dict[int, dict[str, Any]] = {}

    logger.info(
        "uuid=%s | /predict_multiple_rows | lote de %d pares",
        id_lote,
        len(filas),
    )
    for i, item in enumerate(filas):
        try:
            datos = FilaEntrada.model_validate(item).model_dump()
        except ValidationError as error:
            errores[i] = " ".join(traducir_error(e) for e in error.errors())
            logger.warning(
                "uuid=%s | lote=%s fila %d inválida: %s",
                ids[i],
                id_lote,
                i,
                errores[i],
            )
            continue
        validas[i] = datos
        logger.info(
            "uuid=%s | lote=%s fila %d | shop_id=%s item_id=%s",
            ids[i],
            id_lote,
            i,
            datos["shop_id"],
            datos["item_id"],
        )
        _registrar_advertencias(ids[i], modelo.advertencias(datos))

    predicciones: dict[int, float] = {}
    if validas:
        crudas = modelo.predecir_lote(list(validas.values()))
        for i, cruda in zip(validas, crudas):
            try:
                if isinstance(cruda, Exception):
                    raise cruda
                valor, aviso = ajustar_prediccion(cruda)
            except PrediccionNoFinitaError as error:
                errores[i] = str(error)
                logger.error("uuid=%s | fila %d: %s", ids[i], i, error)
                continue
            except Exception:
                errores[i] = MENSAJE_ERROR_INTERNO
                logger.exception("uuid=%s | fila %d: error", ids[i], i)
                continue
            if aviso:
                _registrar_advertencias(ids[i], [aviso])
            predicciones[i] = valor
            logger.info("uuid=%s | item_cnt_month=%s", ids[i], valor)

    logger.info(
        "uuid=%s | lote terminado: %d predichos, %d con error",
        id_lote,
        len(predicciones),
        len(errores),
    )
    return [
        ResultadoFila(
            uuid=ids[i],
            item_cnt_month=predicciones.get(i),
            timestamp=timestamp,
            error=errores.get(i),
        )
        for i in range(len(filas))
    ]
