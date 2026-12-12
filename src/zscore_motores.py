"""
zscore_motores.py
=================
Estagio 1, primeira tecnica: Z-score robusto entre os motores do mesmo eixo.

Os quatro motores de um eixo da antena fazem o mesmo movimento, e por isso cada
um serve de referencia para os outros desde a primeira sessao, sem historico.
"""

import numpy as np
import pandas as pd

ZSCORE_ALERTA = 2.0
ZSCORE_CRITICO = 3.0


def _zscore_para_status(z: float) -> str:
    if abs(z) >= ZSCORE_CRITICO:
        return "critico"
    return "alerta" if abs(z) >= ZSCORE_ALERTA else "normal"


def aplicar_zscore_intermotores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compara cada motor com os OUTROS motores do grupo, na mesma janela
    de tempo e no mesmo estado operacional.

    Para cada (grupo, estado, timestamp_iso) e cada motor i:
        d_i   = rms_i - mediana(rms dos outros motores do grupo)
        sigma = 1,4826 x MAD de todos os d do grupo x estado na sessao
        Z_i   = d_i / sigma

    |Z| >= 3 -> "critico"; |Z| >= 2 -> "alerta"; senao "normal".

    O motor avaliado fica fora da propria referencia. Com ele dentro da media e
    do desvio, |Z| nunca passaria de raiz(n - 1) (desigualdade de Samuelson):
    com os 4 motores de um eixo, o maximo seria 1,73, abaixo do limite de
    alerta. O MAD tolera ate metade dos desvios anomalos, e a tecnica nao
    precisa de treino.

    Parâmetros
    ----------
    df : DataFrame com colunas timestamp_iso, motor_id, grupo, estado, rms

    Retorna
    -------
    DataFrame com duas novas colunas: zscore_rms, status_z
    """
    df = df.copy()
    df["zscore_rms"] = 0.0

    # Garante que timestamp_iso seja datetime
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp_iso"]):
        df["timestamp_iso"] = pd.to_datetime(df["timestamp_iso"])

    for (_grupo, _estado), sub in df.groupby(["grupo", "estado"], sort=False):
        tab = sub.pivot_table(index="timestamp_iso", columns="motor_id", values="rms", aggfunc="mean")
        if tab.shape[1] < 2:
            continue  # grupo com um unico motor: sem outros para comparar
        vals = tab.to_numpy(float)
        desvios = np.full_like(vals, np.nan)
        for j in range(vals.shape[1]):
            outros = np.delete(vals, j, axis=1)
            com_ref = np.sum(~np.isnan(outros), axis=1) > 0
            desvios[com_ref, j] = vals[com_ref, j] - np.nanmedian(outros[com_ref], axis=1)
        d = desvios[~np.isnan(desvios)]
        if d.size == 0:
            continue
        sigma = 1.4826 * float(np.median(np.abs(d - np.median(d))))
        # Piso: evita Z enorme quando os motores sao praticamente identicos
        sigma = max(sigma, 0.02 * float(np.nanmedian(vals)), 1e-9)
        z_long = pd.DataFrame(desvios / sigma, index=tab.index, columns=tab.columns).stack()
        chaves = pd.MultiIndex.from_frame(sub[["timestamp_iso", "motor_id"]])
        df.loc[sub.index, "zscore_rms"] = np.round(z_long.reindex(chaves).fillna(0.0).to_numpy(), 4)

    df["status_z"] = df["zscore_rms"].map(_zscore_para_status)
    return df
