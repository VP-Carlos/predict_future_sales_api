"""Configuración del registro de solicitudes y advertencias en logs/api.log."""

import logging

from app.config import RUTA_LOG

NOMBRE_LOGGER = "predict_future_sales_api"
FORMATO = "%(asctime)s | %(levelname)s | %(message)s"


def obtener_logger() -> logging.Logger:
    """Devuelve el logger del API, escribiendo en logs/api.log.

    El manejador se agrega una sola vez, aunque el módulo se importe varias
    veces (por ejemplo, con uvicorn --reload).

    Returns:
        Logger configurado con salida a archivo en UTF-8.
    """
    logger = logging.getLogger(NOMBRE_LOGGER)
    if not logger.handlers:
        RUTA_LOG.parent.mkdir(parents=True, exist_ok=True)
        manejador = logging.FileHandler(RUTA_LOG, encoding="utf-8")
        manejador.setFormatter(
            logging.Formatter(FORMATO, datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(manejador)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
