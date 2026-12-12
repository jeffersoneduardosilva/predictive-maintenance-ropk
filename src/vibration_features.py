"""
vibration_features.py
=====================
Extracao de atributos de vibracao e operacoes basicas de sinal, usadas por todo
o repositorio: rastreio da rotacao real (1X), reducao da taxa de amostragem com
filtro anti-aliasing, corte em janelas e os 22 atributos de cada janela.

As bandas de SPECTRAL_BANDS estao escritas para o motor a 50 Hz (3.000 rpm). O
diagnostico (diagnose_faults.py) nao as usa: ele posiciona as suas bandas pela
rotacao de cada janela, a partir do perfil da maquina (machine_profile.py).
"""

import numpy as np
from scipy.signal import decimate
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew

# ---------------------------------------------------------------------------
# Bandas espectrais — Omron R88M-1 @ 3000 rpm (f_rot = 50 Hz)
#
# Cada banda cobre uma região fisicamente relevante para diagnóstico de
# falhas em motores servo com rolamentos de esferas.
#
# Referência: Randall, R.B. (2011). Vibration-based Condition Monitoring.
#             Cambridge University Press.
# ---------------------------------------------------------------------------
SPECTRAL_BANDS = {
    "band_sub":  (2,   42),   # Sub-sincrônico: folga estrutural, desalinhamento de baixa freq.
    "band_1x":   (44,  56),   # 1x rotacional (50 Hz): desbalanceamento, excentricidade
    "band_2x":   (94, 106),   # 2x harmônico (100 Hz): desalinhamento, excentricidade severa
    "band_3x":  (144, 156),   # 3x harmônico (150 Hz): folga mecânica
    "band_bpfo":(160, 215),   # BPFO estimado (3.2x–4.3x): pista externa do rolamento
    "band_bpfi":(235, 315),   # BPFI estimado (4.7x–6.3x): pista interna do rolamento
    "band_high":(315, 500),   # Alta frequência: desgaste avançado, impactos de rolamento
}

# Nomes das features de banda na ordem padrão (para DataFrames e modelos)
BAND_FEATURE_COLS = [f"{k}_rms" for k in SPECTRAL_BANDS] + ["spectral_centroid"]

# Features de tempo (domínio temporal)
TIME_FEATURE_COLS = ["rms", "kurtosis", "skewness", "crest_factor", "peak", "fft_peak"]

# Conjunto de um sinal so (tempo + frequencia)
ALL_FEATURE_COLS = TIME_FEATURE_COLS + BAND_FEATURE_COLS

# ---------------------------------------------------------------------------
# Atributos direcionais (sensor de 3 eixos)
#   - eixos X, Y = RADIAL (perpendicular ao eixo do motor): desbalanceamento, folga
#   - eixo  Z    = AXIAL  (ao longo do eixo do motor):      desalinhamento
# A razao axial/radial separa o desalinhamento (axial alto) do
# desbalanceamento e da folga (radial alto).
# ---------------------------------------------------------------------------
AXIS_FEATURE_COLS = [
    "rms_x", "rms_y", "rms_z",                   # RMS por eixo (sem o nivel medio)
    "band_1x_radial_rms", "band_1x_axial_rms",   # 1X: desbalanceamento (radial)
    "band_2x_radial_rms", "band_2x_axial_rms",   # 2X: desalinhamento (axial)
    "axial_radial_ratio",                        # separa axial de radial
]

# Os 22 atributos de cada janela
ALL_FEATURE_COLS_3AXIS = ALL_FEATURE_COLS + AXIS_FEATURE_COLS


def _band_rms_single(signal: np.ndarray, fs: int, f_low: float, f_high: float) -> float:
    """
    RMS da magnitude espectral de UM eixo dentro de uma banda [f_low, f_high).

    Remove a média antes do janelamento, porque a gravidade pode dominar os
    eixos radiais.
    """
    n = len(signal)
    if n == 0:
        return 0.0
    sig = np.asarray(signal, dtype=float)
    sig = sig - np.mean(sig)                       # remove DC (gravidade/offset)
    windowed = sig * np.hamming(n)
    mag = (2.0 / n) * np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= f_low) & (freqs < f_high)
    if not mask.any():
        return 0.0
    return float(np.sqrt(np.mean(mag[mask] ** 2)))


# ---------------------------------------------------------------------------
# Operacoes de sinal, iguais para qualquer maquina. O que muda entre as bases
# sao os parametros fisicos (taxa, rotacao nominal), passados como argumento.
# ---------------------------------------------------------------------------
def rastrear_1x(signal: np.ndarray, fs: int, f_nominal: float, tol: float = 0.15) -> float:
    """
    Encontra a frequencia REAL do 1X mecanico (pico dominante numa faixa de
    +-tol em torno da nominal), em vez de assumir que ela coincide com a
    frequencia nominal do acionamento.

    Toda maquina real gira ligeiramente fora da rotacao nominal
    (escorregamento no motor de inducao, carga, temperatura, erro do servo).
    Medir energia e fase na frequencia nominal pegaria o vazamento espectral em
    vez do pico, e a fase do vazamento e instavel entre janelas. Exemplo na base
    de Ottawa: a 60 Hz nominais, o 1X real fica em 59,8 Hz no motor saudavel e
    em 59,1 Hz no desalinhado.
    """
    n = len(signal)
    if n == 0:
        return float(f_nominal)
    s = np.asarray(signal, dtype=float)
    s = s - np.mean(s)
    mag = np.abs(np.fft.rfft(s * np.hamming(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = (freqs >= f_nominal * (1 - tol)) & (freqs <= f_nominal * (1 + tol))
    if not mask.any():
        return float(f_nominal)
    idx = int(np.where(mask)[0][int(np.argmax(mag[mask]))])
    return float(freqs[idx])


def decimate_cascade(signal: np.ndarray, fs_original: int, fs_alvo: int) -> np.ndarray:
    """
    Reduz a taxa de amostragem de fs_original para fs_alvo COM filtro
    anti-aliasing (scipy.signal.decimate), em cascata de fatores <= 13 por
    chamada (recomendacao do scipy para estabilidade do filtro IIR).

    Pegar uma amostra a cada N, sem filtro, dobraria a energia de alta
    frequencia de volta para dentro da banda (aliasing) e embaralharia a
    informacao de que o envelope e a curtose espectral precisam.

    fs_original precisa ser multiplo inteiro de fs_alvo.
    """
    sig = np.asarray(signal, dtype=float)
    if fs_original == fs_alvo:
        return sig
    if fs_original % fs_alvo != 0:
        raise ValueError(
            f"fs_original ({fs_original}) precisa ser multiplo inteiro de "
            f"fs_alvo ({fs_alvo}) para decimacao por fator inteiro.")
    fator_total = fs_original // fs_alvo
    if fator_total <= 1:
        return sig

    fatores = []
    restante = fator_total
    for cand in (7, 6, 5, 4, 3, 2):
        while restante % cand == 0:
            fatores.append(cand)
            restante //= cand
    if restante != 1:
        raise ValueError(
            f"fator de decimacao {fator_total} nao decompoe em fatores <= 13 "
            f"(sobrou {restante}).")

    for f in fatores:
        sig = decimate(sig, f, ftype="iir", zero_phase=True)
    return sig


def janelar(signal: np.ndarray, fs: int, janela_s: float) -> list:
    """Fatia o sinal em janelas nao sobrepostas de janela_s segundos."""
    n_janela = int(fs * janela_s)
    if n_janela <= 0:
        return []
    n_janelas = len(signal) // n_janela
    return [signal[i * n_janela:(i + 1) * n_janela] for i in range(n_janelas)]


def extract_features(ax: np.ndarray, ay: np.ndarray, az: np.ndarray,
                     fs: int = 1000) -> dict:
    """
    Extrai o conjunto completo de features de um segmento de vibração triaxial.

    Calcula, em três blocos:
      - domínio do tempo (RMS, kurtosis, skewness, crest factor, peak) sobre a
        magnitude vetorial dos três eixos;
      - domínio da frequência mono-sinal (pico FFT, energia por banda espectral,
        centróide) sobre o eixo az;
      - features direcionais (3 eixos): RMS por eixo, energia radial vs axial nas
        bandas 1x e 2x, e razão axial/radial (ver AXIS_FEATURE_COLS).

    Parâmetros
    ----------
    ax, ay, az : arrays NumPy com as 3 componentes de aceleração (em g)
                 Convenção: ax, ay = radial; az = axial.
    fs         : taxa de amostragem em Hz (padrão: 1000)

    Retorna
    -------
    dict com as chaves de ALL_FEATURE_COLS_3AXIS
    """
    # --- Domínio do tempo — magnitude vetorial (energia total dos 3 eixos) ---
    magnitude = np.sqrt(ax**2 + ay**2 + az**2)
    n = len(magnitude)

    rms   = float(np.sqrt(np.mean(magnitude**2)))
    peak  = float(np.max(np.abs(magnitude)))
    crest = float(peak / rms) if rms > 1e-12 else 0.0
    kurt  = float(scipy_kurtosis(magnitude, fisher=False))   # kurtosis absoluta (>=3 = Gaussiana)
    skew  = float(scipy_skew(magnitude))

    # --- Domínio da frequência — eixo az ---
    # Usar a magnitude na FFT retificaria o sinal e dobraria as frequências.
    # Por isso o espectro usa um eixo só (az).
    az_signal = np.asarray(az, dtype=float)
    windowed = az_signal * np.hamming(n)
    mag = (2.0 / n) * np.abs(np.fft.rfft(windowed))      # magnitude normalizada
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)               # vetor de frequências (Hz)

    fft_peak = float(np.max(mag))

    # --- Energia por banda espectral (RMS dentro de cada banda) ---
    band_feats = {}
    for band_name, (f_low, f_high) in SPECTRAL_BANDS.items():
        mask = (freqs >= f_low) & (freqs < f_high)
        if mask.any():
            # RMS da magnitude espectral na banda
            band_rms = float(np.sqrt(np.mean(mag[mask] ** 2)))
        else:
            band_rms = 0.0
        band_feats[f"{band_name}_rms"] = round(band_rms, 6)

    # --- Centróide espectral (Hz) — centro de massa da energia ---
    # Sobe quando harmonics de alta frequência crescem (desgaste avançado)
    mask_valid = (freqs >= 2) & (freqs <= 500)
    total_energy = mag[mask_valid].sum()
    if total_energy > 1e-12:
        centroid = float(
            np.sum(freqs[mask_valid] * mag[mask_valid]) / total_energy
        )
    else:
        centroid = 0.0
    band_feats["spectral_centroid"] = round(centroid, 2)

    # --- Features direcionais (3 eixos) -------------------------------
    # RMS por eixo com DC removido (o RMS puro incluiria a gravidade estática).
    ax_arr = np.asarray(ax, dtype=float)
    ay_arr = np.asarray(ay, dtype=float)
    az_arr = np.asarray(az, dtype=float)
    rms_x = float(np.std(ax_arr))
    rms_y = float(np.std(ay_arr))
    rms_z = float(np.std(az_arr))

    # Energia nas bandas diagnósticas por direção.
    # Radial (X,Y) combinado por raiz da soma dos quadrados (energia total radial).
    f1x_lo, f1x_hi = SPECTRAL_BANDS["band_1x"]
    f2x_lo, f2x_hi = SPECTRAL_BANDS["band_2x"]

    b1x_x = _band_rms_single(ax_arr, fs, f1x_lo, f1x_hi)
    b1x_y = _band_rms_single(ay_arr, fs, f1x_lo, f1x_hi)
    b1x_z = _band_rms_single(az_arr, fs, f1x_lo, f1x_hi)
    b2x_x = _band_rms_single(ax_arr, fs, f2x_lo, f2x_hi)
    b2x_y = _band_rms_single(ay_arr, fs, f2x_lo, f2x_hi)
    b2x_z = _band_rms_single(az_arr, fs, f2x_lo, f2x_hi)

    band_1x_radial = float(np.sqrt(b1x_x ** 2 + b1x_y ** 2))   # desbalanceamento
    band_1x_axial  = b1x_z
    band_2x_radial = float(np.sqrt(b2x_x ** 2 + b2x_y ** 2))
    band_2x_axial  = b2x_z                                     # desalinhamento

    # Razão energia axial / radial (RMS total). Alta -> desalinhamento;
    # baixa -> desbalanceamento/folga. Limitada para evitar explosão numérica.
    radial_energy = float(np.sqrt(rms_x ** 2 + rms_y ** 2))
    axial_radial_ratio = float(rms_z / radial_energy) if radial_energy > 1e-12 else 0.0
    axial_radial_ratio = min(axial_radial_ratio, 100.0)

    axis_feats = {
        "rms_x": round(rms_x, 6),
        "rms_y": round(rms_y, 6),
        "rms_z": round(rms_z, 6),
        "band_1x_radial_rms": round(band_1x_radial, 6),
        "band_1x_axial_rms":  round(band_1x_axial, 6),
        "band_2x_radial_rms": round(band_2x_radial, 6),
        "band_2x_axial_rms":  round(band_2x_axial, 6),
        "axial_radial_ratio": round(axial_radial_ratio, 4),
    }

    return {
        # Tempo
        "rms":          round(rms,  6),
        "kurtosis":     round(kurt, 4),
        "skewness":     round(skew, 4),
        "crest_factor": round(crest, 4),
        "peak":         round(peak, 6),
        "fft_peak":     round(fft_peak, 6),
        # Frequência (eixo az)
        **band_feats,
        # Direcionais (3 eixos)
        **axis_feats,
    }
