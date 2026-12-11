"""Carga del pipeline completo, predicción y advertencias para el log."""

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.config import (
    COLUMNAS_CON_VOCABULARIO,
    COLUMNAS_ENTRADA,
    COLUMNAS_FLOAT32,
    COLUMNAS_SIN_REVISION_RANGO,
    DECIMALES_PREDICCION,
    RANGO_PREDICCION,
)


class PrediccionNoFinitaError(ValueError):
    """El modelo generó un valor no numérico (NaN) o infinito."""


class ModeloVentas:
    """Envuelve el pipeline completo y los valores vistos en el entrenamiento.

    Attributes:
        pipeline: Pipeline de sklearn (preprocesamiento + RandomForest).
        valores_vistos: IDs y categorías de cada columna en el entrenamiento.
        rangos: Mínimo y máximo de cada columna numérica en el entrenamiento.
        mapeo_tiendas: Tiendas duplicadas que el pipeline unifica.
        imputaciones: Valor con el que el pipeline imputa cada columna nula.
    """

    def __init__(self, ruta_modelo: Path, ruta_referencia: Path) -> None:
        """Carga el pipeline y los valores de referencia.

        Args:
            ruta_modelo: Ruta del archivo full_pipeline.pkl.
            ruta_referencia: Ruta del archivo valores_referencia.json.
        """
        self.pipeline: Pipeline = joblib.load(ruta_modelo)
        referencia = json.loads(ruta_referencia.read_text(encoding="utf-8"))
        self.valores_vistos: dict[str, set[Any]] = {
            col: set(valores)
            for col, valores in referencia["valores_vistos"].items()
        }
        self.rangos: dict[str, tuple[float, float]] = {
            col: (minimo, maximo)
            for col, (minimo, maximo) in referencia["rangos_numericos"].items()
            if col not in COLUMNAS_SIN_REVISION_RANGO
        }

        # Parámetros aprendidos por el propio pipeline
        pasos = self.pipeline.named_steps
        self.mapeo_tiendas: dict[int, int] = pasos["unificar_tiendas"].mappings
        self.imputaciones: dict[str, Any] = {
            **pasos["imputar_lags"].imputer_dict_,
            **pasos["imputar_precio"].imputer_dict_,
            **pasos["imputar_categoricas"].imputer_dict_,
        }

    def advertencias(self, fila: dict[str, Any]) -> list[str]:
        """Revisa una fila y describe lo que el log debe advertir.

        El API no rechaza estos casos: solo los registra y predice igual.

        Args:
            fila: Valores de las columnas de entrada de un par.

        Returns:
            Mensajes de advertencia: IDs o categorías no vistos en el
            entrenamiento, valores nulos que el pipeline imputa y valores
            numéricos fuera del rango de entrenamiento.
        """
        avisos = []
        for col in COLUMNAS_CON_VOCABULARIO:
            valor = fila[col]
            if col == "shop_id":
                # El pipeline unifica las tiendas duplicadas (0, 1 y 11)
                valor = self.mapeo_tiendas.get(valor, valor)
            if valor is not None and valor not in self.valores_vistos[col]:
                avisos.append(
                    f"{col}={fila[col]!r} no se vio en el entrenamiento"
                )
        for col, imputado in self.imputaciones.items():
            if fila[col] is None:
                avisos.append(f"{col} es null; se imputa con {imputado!r}")
        for col, (minimo, maximo) in self.rangos.items():
            valor = fila[col]
            if valor is not None and not minimo <= valor <= maximo:
                avisos.append(
                    f"{col}={valor} fuera del rango de entrenamiento "
                    f"[{minimo:g}, {maximo:g}]"
                )
        return avisos

    def predecir(self, filas: list[dict[str, Any]]) -> list[float]:
        """Aplica el pipeline completo a una o varias filas.

        Args:
            filas: Lista de filas ya validadas con las columnas de entrada.

        Returns:
            Predicción cruda del modelo para cada fila, en el mismo orden.
        """
        datos = pd.DataFrame(filas, columns=COLUMNAS_ENTRADA)
        datos[COLUMNAS_FLOAT32] = datos[COLUMNAS_FLOAT32].astype("float32")
        return [float(v) for v in self.pipeline.predict(datos)]

    def predecir_lote(
        self, filas: list[dict[str, Any]]
    ) -> list[float | Exception]:
        """Predice un lote; si falla en conjunto, aísla las filas con error.

        Primero intenta predecir todas las filas juntas (lo más rápido). Si
        el pipeline lanza una excepción, predice fila por fila para que una
        fila problemática no detenga el resto del lote.

        Args:
            filas: Lista de filas ya validadas con las columnas de entrada.

        Returns:
            Para cada fila, su predicción cruda o la excepción que generó.
        """
        try:
            return list(self.predecir(filas))
        except Exception:
            resultados: list[float | Exception] = []
            for fila in filas:
                try:
                    resultados.append(self.predecir([fila])[0])
                except Exception as error:
                    resultados.append(error)
            return resultados


def ajustar_prediccion(valor: float) -> tuple[float, str | None]:
    """Recorta la predicción al rango del objetivo y la redondea.

    Args:
        valor: Predicción cruda del modelo.

    Returns:
        La predicción recortada a [0, 20] y redondeada, y un mensaje de
        advertencia si estaba fuera de ese rango (None si no).

    Raises:
        PrediccionNoFinitaError: Si la predicción es NaN o infinita.
    """
    if not math.isfinite(valor):
        raise PrediccionNoFinitaError(
            "El modelo generó un valor no numérico o infinito."
        )
    minimo, maximo = RANGO_PREDICCION
    aviso = None
    if not minimo <= valor <= maximo:
        aviso = (
            f"predicción {valor:g} fuera del rango esperado "
            f"[{minimo:g}, {maximo:g}]; se recorta"
        )
    recortado = min(max(valor, minimo), maximo)
    return round(recortado, DECIMALES_PREDICCION), aviso
