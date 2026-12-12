"""
diagnose_faults.py
==================
Estagio 2: indica o tipo provavel de falha de uma janela que o Estagio 1 ja
sinalizou como anomala.

O metodo nao tem treino. Cada falha deixa uma assinatura conhecida no espectro
(Randall, 2011; Randall e Antoni, 2011), e as regras comparam a janela com o
normal da propria maquina. Sao sempre razoes sobre o normal, e nao limiares
absolutos em g, que nao valem de uma maquina para outra: a rotacao (1X) domina
o espectro de qualquer motor, inclusive do saudavel, e so faz sentido dizer que
ela esta alta em relacao ao que era.

Regras, da assinatura mais especifica para a menos especifica:
    1. Rolamento         energia na frequencia de defeito, no espectro ou no
                         envelope, >= 3x o normal
    2. Folga mecanica    energia abaixo de 1X, ou 1X elevado com serie 2X a 6X
    3. Desalinhamento    2X/1X >= 3x o normal, ou vibracao axial forte
    4. Desbalanceamento  1X radial >= 1,5x o normal, sem 2X elevado
Nenhuma regra satisfeita -> "indeterminado" (o alarme do Estagio 1 permanece).

Os limiares sao os mesmos em todas as bases; nenhum foi ajustado por base. Os
resultados estao em ../validacao e ../RESULTADOS.md.
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis as scipy_kurtosis

from vibration_features import _band_rms_single, rastrear_1x
from machine_profile import PerfilMaquina, PERFIL_ROPK  # noqa: F401

# Limiares das regras: razoes sobre o normal e poucos pisos absolutos. Valem
# para qualquer maquina; o que muda entre elas e o perfil (machine_profile).
THRESHOLDS = {
    "razao_2x1x_relativa":         3.0,    # (2X/1X da janela) / (2X/1X do baseline) >= 3 -> desalinhamento
    "razao_2x_1x_desalinhamento":  1.0,    # fallback SEM baseline: 2X/1X absoluto >= 1.0
    "razao_2x_1x_severo":          1.5,    # 2X/1X absoluto >= 1.5 -> alta confianca (fallback sem baseline)
    "axial_radial_desalinhamento": 0.6,    # axial/radial elevado -> componente angular (so triaxial)
    "razao_sub_1x_folga":          0.5,    # sub-harmonico >= 50% 1X -> folga mecanica
    "razao_harmonicos_folga":      0.9,    # (2X..6X)/1X >= 0.9 com 1X elevado -> folga (serie harmonica)
    "sub_rms_piso_g":              0.001,  # piso absoluto p/ banda sub (evita ruido/ruido no estado 'zero')
    "rms_1x_piso_g":               0.005,  # piso minimo (exclui estado 'zero'/ruido puro)
    "kurtosis_impulsiva":          4.0,    # curtose de Fisher do envelope > 4 -> impulsividade (rolamento)
    "energia_envelope_bpfo":       0.005,  # energia (g, RMS espectral) do envelope perto do defeito
    "razao_bpfo_elevado":          3.0,    # banda de defeito >= 3x o normal -> rolamento
    "razao_1x_elevado":            1.5,    # 1X radial >= 1.5x o normal -> desbalanceamento
    "rms_motor_girando_g":         0.03,   # abaixo disso, motor esta parado (estado 'zero')
}


def _rss(*valores) -> float:
    """Raiz da soma dos quadrados (energia combinada de eixos independentes)."""
    return float(np.sqrt(sum(float(v) ** 2 for v in valores)))


def agregar_baseline(lista_indicadores: list) -> dict:
    """
    Media de uma lista de indicadores (de extrair_indicadores_diagnostico) sobre
    janelas confirmadamente saudaveis, no schema consumido por diagnosticar_janela.

    E o "normal da maquina" com que as regras comparam cada janela.
    """
    n = len(lista_indicadores)
    if n == 0:
        return {}
    media = {
        "rms":             float(np.mean([d["rms"] for d in lista_indicadores])),
        "kurtosis":        float(np.mean([d["kurtosis"] for d in lista_indicadores])),
        "banda_1x_radial": float(np.mean([d["banda_1x_radial"] for d in lista_indicadores])),
        "banda_2x_radial": float(np.mean([d["banda_2x_radial"] for d in lista_indicadores])),
        "bearing": {},
        "n_amostras": n,
    }
    # fase (circular) -- so se todos os indicadores a tiverem (Ottawa).
    if all(d.get("fase_diff_1x") is not None for d in lista_indicadores):
        rad = np.radians([d["fase_diff_1x"] for d in lista_indicadores])
        media["fase_diff_1x"] = float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))
    # bearing por classe (media de banda bruta e envelope).
    classes = set()
    for d in lista_indicadores:
        classes.update(d.get("bearing", {}).keys())
    for classe in classes:
        media["bearing"][classe] = {
            "banda":    float(np.mean([d["bearing"][classe]["banda"] for d in lista_indicadores])),
            "envelope": float(np.mean([d["bearing"][classe]["envelope"] for d in lista_indicadores])),
        }
    return media


def kurtogram_best_band(signal, fs, band_width=40.0, f_min=60.0, f_max=490.0):
    """
    Kurtogram simplificado (Antoni, 2006/2007): varre bandas com 50% de
    sobreposicao e retorna a banda com maior curtose do sinal filtrado --
    a regiao de ressonancia mais impulsiva, usada para demodular o envelope.
    """
    sig = np.asarray(signal, dtype=float)
    sig = sig - np.mean(sig)
    best_band, best_kurt = (f_min, f_min + band_width), -np.inf
    f = f_min
    while f + band_width <= f_max:
        b, a = butter(4, [f, f + band_width], btype="bandpass", fs=fs)
        filtered = filtfilt(b, a, sig)
        k = float(scipy_kurtosis(filtered, fisher=True))
        if k > best_kurt:
            best_kurt, best_band = k, (f, f + band_width)
        f += band_width / 2
    return best_band, best_kurt


def envelope_spectrum(signal, fs, band):
    """Demodulacao de envelope: filtro passa-banda -> Hilbert -> FFT do envelope."""
    sig = np.asarray(signal, dtype=float)
    sig = sig - np.mean(sig)
    b, a = butter(4, list(band), btype="bandpass", fs=fs)
    filtered = filtfilt(b, a, sig)
    envelope = np.abs(hilbert(filtered))
    envelope = envelope - np.mean(envelope)
    n = len(envelope)
    mag = (2.0 / n) * np.abs(np.fft.rfft(envelope * np.hamming(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, mag


def energia_em_frequencia(freqs, spectrum, freq_alvo, tolerancia_hz=3.0):
    """RMS da magnitude espectral numa janela em torno de uma frequencia alvo."""
    mask = (freqs >= freq_alvo - tolerancia_hz) & (freqs <= freq_alvo + tolerancia_hz)
    if not mask.any():
        return 0.0
    return float(np.sqrt(np.mean(spectrum[mask] ** 2)))


# Mapa classe-de-rolamento (chave do perfil) -> nome da falha diagnosticada.
_BEARING_FALHA = {
    "pista_externa": "rolamento_pista_externa",
    "pista_interna": "rolamento_pista_interna",
    "esfera":        "rolamento_esfera",
}


def extrair_indicadores_diagnostico(sinais, perfil=PERFIL_ROPK, f_rot=None, sig_ref_fase=None):
    """
    Extrator UNICO do Estagio 2: transforma os sinais crus de UMA janela no
    vetor-padrao de indicadores consumido por diagnosticar_janela. Guiado pelo
    perfil FISICO da maquina (machine_profile), serve ROPK (triaxial), CWRU e
    as outras bases com a mesma logica -- o que muda e o perfil.

    Parâmetros
    ----------
    sinais : dict de arrays.
        - perfil.triaxial:  {"x":.., "y":.., "z":..}  (X,Y = radial; Z = axial)
        - caso contrario:   {"principal":..}          (canal unico)
    f_rot  : frequencia de rotacao (Hz) desta janela, quando conhecida por outra
             via (ex.: RPM por carga no CWRU). Sobrescreve perfil.f_rot_nominal.
    sig_ref_fase : canal de referencia opcional para medir a defasagem em 1X
             (Ottawa usa o 2o acelerometro). Serve so de informacao
             adicional; nenhuma regra depende dela.
    """
    fs = perfil.fs
    bw = perfil.band_width_hz

    if perfil.triaxial:
        ax = np.asarray(sinais["x"], dtype=float)
        ay = np.asarray(sinais["y"], dtype=float)
        az = np.asarray(sinais["z"], dtype=float)
        canal_1x = ax                                 # eixo radial com sinal (evita retificacao no rastreio)
        canal_defeito = az                            # bandas de rolamento e abaixo de 1X no eixo axial
        canal_envelope = np.sqrt(ax ** 2 + ay ** 2)   # magnitude radial para o envelope
        magnitude = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
        rms = float(np.sqrt(np.mean(magnitude ** 2)))
        kurt = float(scipy_kurtosis(magnitude, fisher=False))
    else:
        sig = np.asarray(sinais["principal"], dtype=float)
        ax = ay = az = None
        canal_1x = canal_defeito = canal_envelope = sig
        rms = float(np.sqrt(np.mean(sig ** 2)))
        kurt = float(scipy_kurtosis(sig, fisher=False))

    # --- 1X mecanico: pico real (se o perfil rastreia) ou nominal ---
    f_nom = float(f_rot) if f_rot is not None else perfil.f_rot_nominal
    freq_1x = rastrear_1x(canal_1x, fs, f_nom, perfil.tol_1x) if perfil.usa_rastreio_1x else f_nom
    escala = freq_1x / perfil.f_rot_nominal   # escala das freqs de rolamento (proporcional a velocidade real)

    # --- energia 1X / 2X (radial) ---
    if perfil.triaxial:
        b1x = _rss(_band_rms_single(ax, fs, freq_1x - bw, freq_1x + bw),
                   _band_rms_single(ay, fs, freq_1x - bw, freq_1x + bw))
        b2x = _rss(_band_rms_single(ax, fs, 2 * freq_1x - bw, 2 * freq_1x + bw),
                   _band_rms_single(ay, fs, 2 * freq_1x - bw, 2 * freq_1x + bw))
        b1x_axial = _band_rms_single(az, fs, freq_1x - bw, freq_1x + bw)
        b_harm = _rss(*[_rss(_band_rms_single(ax, fs, k * freq_1x - bw, k * freq_1x + bw),
                             _band_rms_single(ay, fs, k * freq_1x - bw, k * freq_1x + bw))
                        for k in (2, 3, 4, 5, 6)])
        rms_x, rms_y, rms_z = float(np.std(ax)), float(np.std(ay)), float(np.std(az))
        radial_energy = _rss(rms_x, rms_y)
        axial_radial = min(rms_z / radial_energy, 100.0) if radial_energy > 1e-12 else 0.0
    else:
        b1x = _band_rms_single(canal_1x, fs, freq_1x - bw, freq_1x + bw)
        b2x = _band_rms_single(canal_1x, fs, 2 * freq_1x - bw, 2 * freq_1x + bw)
        b1x_axial = None
        b_harm = _rss(*[_band_rms_single(canal_1x, fs, k * freq_1x - bw, k * freq_1x + bw)
                        for k in (2, 3, 4, 5, 6)])
        axial_radial = None

    # --- sub-harmonico (folga) -- so se o perfil define a banda ---
    # A banda do perfil esta escrita na f_rot_nominal. Quando a velocidade da
    # janela e informada (f_rot), ela escala junto, para continuar abaixo do 1X
    # (ex.: ROPK com a antena a 0,4 grau/s -> motor a 20 Hz, nao 50 Hz). Sem
    # f_rot a escala e 1.
    banda_sub = None
    if perfil.sub_band is not None:
        escala_sub = f_nom / perfil.f_rot_nominal
        banda_sub = _band_rms_single(canal_defeito, fs,
                                     perfil.sub_band[0] * escala_sub,
                                     perfil.sub_band[1] * escala_sub)

    # --- rolamento: banda bruta + envelope por classe caracterizada ---
    bearing = {}
    curtose_env = 0.0
    banda_ressonancia = None
    if perfil.bearing_bands:
        banda_ressonancia, curtose_env = kurtogram_best_band(
            canal_envelope, fs,
            band_width=perfil.envelope_band_width_hz,
            f_min=perfil.envelope_f_min_hz,
            f_max=perfil.envelope_fmax())
        freqs_env, espectro_env = envelope_spectrum(canal_envelope, fs, banda_ressonancia)
        for classe, (centro, lo, hi) in perfil.bearing_bands.items():
            # Escala a velocidade real muda o CENTRO da frequencia de defeito;
            # a largura da banda (offsets lo/hi em torno do centro) reflete
            # incerteza de medida e nao escala.
            c = centro * escala
            bearing[classe] = {
                "banda":    _band_rms_single(canal_defeito, fs, c - (centro - lo), c + (hi - centro)),
                "envelope": energia_em_frequencia(freqs_env, espectro_env, c),
            }

    # --- defasagem em 1X entre canal principal e referencia (so subtipo) ---
    fase_diff_1x = None
    if sig_ref_fase is not None:
        ref = np.asarray(sig_ref_fase, dtype=float)
        freqs = np.fft.rfftfreq(len(canal_1x), d=1.0 / fs)
        idx = int(np.argmin(np.abs(freqs - freq_1x)))

        def _fase(s):
            s = np.asarray(s, dtype=float)
            s = s - np.mean(s)
            return float(np.angle(np.fft.rfft(s * np.hamming(len(s)))[idx], deg=True))

        fase_diff_1x = (_fase(canal_1x) - _fase(ref) + 180.0) % 360.0 - 180.0

    return {
        "rms": rms,
        "kurtosis": kurt,
        "freq_1x_real": float(freq_1x),
        "banda_1x_radial": float(b1x),
        "banda_2x_radial": float(b2x),
        "banda_harm_radial": float(b_harm),   # 2X..6X radial (serie harmonica -> folga)
        "banda_1x_axial": (float(b1x_axial) if b1x_axial is not None else None),
        "banda_sub": (float(banda_sub) if banda_sub is not None else None),
        "axial_radial_ratio": (float(axial_radial) if axial_radial is not None else None),
        "bearing": bearing,
        "curtose_envelope": float(curtose_env),
        "banda_ressonancia": banda_ressonancia,
        "fase_diff_1x": fase_diff_1x,
    }


def diagnosticar_janela(indicadores, baseline=None, perfil=PERFIL_ROPK, thresholds=None):
    """
    Aplica as regras do Estagio 2 aos indicadores de uma janela. As regras sao
    as mesmas para toda maquina; cada uma so roda quando o perfil fornece a
    informacao que ela exige (ha rolamento caracterizado? o sensor e triaxial?).
    Sem o normal da maquina (baseline), as regras usam criterios absolutos, e a
    confianca informada e menor.

    Parâmetros
    ----------
    indicadores : dict de extrair_indicadores_diagnostico().
    baseline    : dict (mesmo schema, medias saudaveis) com banda_1x_radial,
                  banda_2x_radial e bearing[classe]["banda"/"envelope"], ou None.
    perfil      : machine_profile.PerfilMaquina (define quais regras se aplicam).

    Retorna a falha provavel, o criterio que a sustenta e todas as candidatas.
    """
    if thresholds is None:
        thresholds = THRESHOLDS
    ind = indicadores

    # Portao de sanidade: motor parado (rms baixo) -> so ruido de fundo; todas
    # as razoes espectrais viram ruido/ruido e estouram limiares por acaso. O
    # piso e FISICO (amplitude tipica da maquina): vem do perfil quando definido,
    # senao do valor padrao (0,03 g).
    piso_parado = perfil.rms_parado_g if perfil.rms_parado_g is not None else thresholds["rms_motor_girando_g"]
    if ind["rms"] < piso_parado:
        return {"falha_provavel": "indeterminado", "confianca": "-",
                "criterio": "sinal compativel com motor parado (rms baixo) -- sem vibracao rotativa para diagnosticar",
                "candidatos": [], "indicadores": ind}

    candidatos = []
    bl = baseline or {}
    bl_bearing = bl.get("bearing", {})

    # --- Regra 1: rolamento (uma por classe caracterizada no perfil) ---
    # Banda de defeito bruta e/ou envelope elevados sobre o normal.
    # O criterio impulsivo absoluto (curtose e energia) so entra quando o
    # normal nao traz o envelope para formar a razao.
    for classe, dados in ind["bearing"].items():
        base = bl_bearing.get(classe, {})
        razao_raw = dados["banda"] / base["banda"] if base.get("banda", 0) > 1e-9 else None
        razao_env = dados["envelope"] / base["envelope"] if base.get("envelope", 0) > 1e-9 else None
        raw_elevado = razao_raw is not None and razao_raw >= thresholds["razao_bpfo_elevado"]
        env_elevado = razao_env is not None and razao_env >= thresholds["razao_bpfo_elevado"]
        impulsivo = (razao_env is None
                     and ind["curtose_envelope"] > thresholds["kurtosis_impulsiva"]
                     and dados["envelope"] > thresholds["energia_envelope_bpfo"])
        if raw_elevado or env_elevado or impulsivo:
            partes = []
            if raw_elevado:
                partes.append(f"banda de defeito {razao_raw:.1f}x acima do normal da maquina")
            if env_elevado:
                partes.append(f"envelope {razao_env:.1f}x acima do normal da maquina")
            if impulsivo:
                br = ind["banda_ressonancia"]
                faixa = f", banda {br[0]:.0f}-{br[1]:.0f}Hz" if br else ""
                partes.append(f"envelope impulsivo (curtose={ind['curtose_envelope']:.1f}{faixa}, "
                              f"energia={dados['envelope']:.4f}g)")
            forca = max([r for r in (razao_raw, razao_env) if r is not None], default=0.0)
            candidatos.append({
                "falha": _BEARING_FALHA.get(classe, f"rolamento_{classe}"),
                "confianca": "alta" if (raw_elevado and (env_elevado or impulsivo)) else "media",
                "criterio": "; ".join(partes),
                "forca": float(forca),
            })

    # --- Regra 2: folga mecanica -- dois gatilhos independentes (OR) ---
    # (a) SUB-SINCRONO: energia abaixo de 1X (0.5X e fracoes). E a assinatura
    #     classica da folga estrutural. So se o perfil define a banda.
    # (b) SERIE HARMONICA: 1X elevado sobre o normal mais uma serie forte de 2X a
    #     6X, a assinatura de folga rotativa. E a que aparece na folga real da
    #     base Mendeley, que nao tem componente em 0,5X. Exigir o 1X elevado
    #     exclui o normal e o desalinhamento; a serie alta separa a folga do
    #     desbalanceamento puro, que tem 1X limpo.
    criterios_folga = []
    conf_folga = "media"
    razao_sub_1x = 0.0
    if ind["banda_sub"] is not None:
        ref_1x = ind["banda_1x_axial"] if ind["banda_1x_axial"] is not None else ind["banda_1x_radial"]
        razao_sub_1x = ind["banda_sub"] / max(ref_1x, 1e-9)
        if (razao_sub_1x > thresholds["razao_sub_1x_folga"]
                and ind["banda_sub"] > thresholds["sub_rms_piso_g"]):
            criterios_folga.append(
                f"energia sub-harmonica/1X={razao_sub_1x:.2f} (limiar {thresholds['razao_sub_1x_folga']})")
            if razao_sub_1x > thresholds["razao_sub_1x_folga"] * 2:
                conf_folga = "alta"
    # O gatilho harmonico so vale onde a folga esta EM ESCOPO para a maquina,
    # sinalizado pelo perfil ter sub_band definido (mesmo escopo do gatilho
    # sub-sincrono). Sem isso a serie harmonica de um desalinhamento/desbalanceamento
    # real (ex.: MAFAULDA, Ottawa -- sub_band=None) seria lida como folga.
    razao_harm = 0.0
    if (perfil.sub_band is not None
            and bl.get("banda_1x_radial", 0) > 1e-9 and ind.get("banda_harm_radial") is not None
            and ind["banda_1x_radial"] / bl["banda_1x_radial"] >= thresholds["razao_1x_elevado"]):
        razao_harm = ind["banda_harm_radial"] / max(ind["banda_1x_radial"], 1e-9)
        if razao_harm >= thresholds["razao_harmonicos_folga"]:
            criterios_folga.append(
                f"1X elevado + serie harmonica 2X-6X/1X={razao_harm:.2f} "
                f"(limiar {thresholds['razao_harmonicos_folga']})")
            if razao_harm >= thresholds["razao_harmonicos_folga"] * 1.5:
                conf_folga = "alta"
    if criterios_folga:
        candidatos.append({
            "falha": "folga_mecanica",
            "confianca": conf_folga,
            "criterio": "; ".join(criterios_folga),
        })

    # --- Regra 3: desalinhamento (2X/1X RELATIVO ao baseline; e/ou axial) ---
    razao_2x_1x = ind["banda_2x_radial"] / max(ind["banda_1x_radial"], 1e-9)
    axial = ind["axial_radial_ratio"]
    if bl.get("banda_1x_radial", 0) > 1e-9 and bl.get("banda_2x_radial", 0) > 1e-9:
        razao_2x_1x_base = bl["banda_2x_radial"] / max(bl["banda_1x_radial"], 1e-9)
        razao_rel = razao_2x_1x / max(razao_2x_1x_base, 1e-9)
        harmonico_elevado = razao_rel >= thresholds["razao_2x1x_relativa"]
        criterio_h = f"2X/1X {razao_rel:.1f}x acima do normal (normal da maquina)"
        severo = razao_rel >= thresholds["razao_2x1x_relativa"] * 1.5
    else:
        # Fallback sem baseline: limiar absoluto (menos robusto -- ver docstring).
        harmonico_elevado = razao_2x_1x >= thresholds["razao_2x_1x_desalinhamento"]
        criterio_h = f"2X/1X={razao_2x_1x:.2f} (absoluto, sem baseline)"
        severo = razao_2x_1x >= thresholds["razao_2x_1x_severo"]
    axial_elevado = axial is not None and axial > thresholds["axial_radial_desalinhamento"]
    if harmonico_elevado or axial_elevado:
        subtipo = "angular" if axial_elevado else "paralelo"
        partes = ([criterio_h] if harmonico_elevado else [])
        if axial is not None:
            partes.append(f"axial/radial={axial:.2f}")
        candidatos.append({
            "falha": f"desalinhamento_{subtipo}",
            "confianca": "alta" if (harmonico_elevado and severo) else "media",
            "criterio": ", ".join(partes),
        })

    # --- Regra 4: desbalanceamento (1X radial elevado sobre o baseline) ---
    # O 1X dominar o espectro nao basta, porque isso acontece em qualquer motor
    # saudavel: exige-se o 1X radial elevado sobre o normal, sem 2X/1X elevado
    # (que seria desalinhamento). Motor de inducao tem 2X natural mesmo
    # saudavel, por isso o 2X tambem e avaliado em relacao ao normal.
    radial_dominante = (axial is None) or (axial < thresholds["axial_radial_desalinhamento"])
    tem_baseline_1x = bl.get("banda_1x_radial", 0) > 1e-9
    # Com o normal da maquina, a razao sobre ele ja separa desbalanceamento de
    # ruido. Sem ele, exige-se um piso em g, para nao rotular ruido puro.
    acima_do_piso = tem_baseline_1x or (ind["banda_1x_radial"] > thresholds["rms_1x_piso_g"])
    if acima_do_piso and radial_dominante and not harmonico_elevado:
        if tem_baseline_1x:
            razao_1x = ind["banda_1x_radial"] / bl["banda_1x_radial"]
            if razao_1x >= thresholds["razao_1x_elevado"]:
                candidatos.append({
                    "falha": "desbalanceamento", "confianca": "alta",
                    "criterio": f"1X radial {razao_1x:.1f}x acima do normal da maquina",
                })
        else:
            candidatos.append({
                "falha": "desbalanceamento",
                "confianca": "baixa (sem baseline do motor -- pode ser 1X normal do estado)",
                "criterio": f"1X radial domina o espectro ({ind['banda_1x_radial']:.4f}g), sem 2X/sub-harmonicos/axial",
            })

    if not candidatos:
        return {"falha_provavel": "indeterminado", "confianca": "-", "criterio": "-",
                "candidatos": [], "indicadores": ind}

    # Prioridade por especificidade do sintoma (do mais para o menos especifico);
    # dentro da mesma prioridade (ex.: as 3 classes de rolamento), a candidata
    # mais forte (maior razao sobre o baseline) vence.
    ordem = {"rolamento_pista_externa": 0, "rolamento_pista_interna": 0, "rolamento_esfera": 0,
             "folga_mecanica": 1, "desalinhamento_angular": 2, "desalinhamento_paralelo": 2,
             "desbalanceamento": 3}
    candidatos.sort(key=lambda c: (ordem.get(c["falha"], 9), -c.get("forca", 0.0)))

    return {
        "falha_provavel": candidatos[0]["falha"],
        "confianca": candidatos[0]["confianca"],
        "criterio": candidatos[0]["criterio"],
        "candidatos": candidatos,
        "indicadores": ind,
    }
