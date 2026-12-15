"""
machine_profile.py
==================
Perfil fisico de cada maquina monitorada.

As configuracoes fisicas do equipamento parametrizam o codigo: a taxa de
amostragem, a rotacao, as frequencias caracteristicas do rolamento e os eixos
do sensor. Esses numeros ficam aqui, e em nenhum outro lugar. A logica de
deteccao e de diagnostico e a mesma para todas as maquinas, e nenhuma regra
vive neste arquivo.

Cada regra de diagnostico so roda quando o perfil traz a informacao de que ela
precisa: sem sensor triaxial, a regra de direcao nao roda; sem as frequencias
do rolamento, a regra de rolamento nao roda.

Para aplicar o metodo a uma maquina nova, basta criar um PerfilMaquina.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class PerfilMaquina:
    """
    Configuracao fisica de uma maquina. So contem PARAMETROS -- nenhuma regra
    de diagnostico vive aqui (as regras estao em diagnose_faults, iguais para
    todos os perfis).
    """
    nome: str
    fs: int                          # taxa de amostragem (Hz) apos aquisicao/decimacao
    f_rot_nominal: float             # 1X nominal (Hz) -- frequencia de rotacao do eixo

    # Meia-largura (Hz) da janela em torno de cada harmonico (1X, 2X) e de cada
    # frequencia caracteristica de rolamento, ao medir energia de banda.
    band_width_hz: float = 3.0

    # Bandas caracteristicas do rolamento (NA f_rot_nominal), ou None se o
    # rolamento da maquina nao foi caracterizado. Escalam linearmente com a
    # velocidade real (proporcionais a f_rot).
    #   formato: {classe: (freq_centro, banda_lo, banda_hi)}
    #   chaves esperadas: "pista_externa" (BPFO), "pista_interna" (BPFI),
    #                     "esfera" (BSF)
    # A banda pode ser larga e assimetrica quando se usa a faixa tipica
    # (ROPK) ou estreita quando o
    # rolamento e conhecido (CWRU: SKF 6205-2RS). O centro alimenta o envelope
    # (frequencia-alvo); a banda [lo, hi] alimenta a energia bruta.
    bearing_bands: Optional[dict] = None

    # Banda sub-sincrona (Hz) para diagnostico de folga mecanica, ou None se a
    # maquina/dataset nao permite avaliar folga.
    sub_band: Optional[tuple] = None

    # True se o sensor fornece 3 eixos (X, Y = radial; Z = axial). Habilita a
    # discriminacao direcional radial/axial (desbalanceamento vs desalinhamento).
    # Em sensores mono/bi-axiais fica False e o ramo direcional das regras
    # simplesmente nao roda -- mesma logica, menos entradas disponiveis.
    triaxial: bool = False

    # Se True, refina o 1X para o pico real numa faixa de +-tol_1x em torno do
    # nominal (vibration_features.rastrear_1x). Correto para maquinas onde o 1X
    # domina e pode derivar do nominal (servo sob carga/termica, motor de
    # inducao com escorregamento). False em bancadas de rolamento onde o 1X fica
    # enterrado sob as frequencias de defeito e a velocidade ja e conhecida por
    # outra via (ex.: RPM por carga no CWRU) -- ai a f_rot vem pronta.
    usa_rastreio_1x: bool = True
    tol_1x: float = 0.15

    # Piso de RMS (g) abaixo do qual a janela e tratada como "motor parado"
    # (sem vibracao rotativa para diagnosticar). E um parametro FISICO: depende
    # da amplitude tipica da maquina. None -> usa o default global de
    # diagnose_faults.THRESHOLDS["rms_motor_girando_g"] (0.03). Bancadas de
    # baixa amplitude (ex.: Mendeley, RMS ~0.04 mesmo girando) precisam de um
    # piso menor para nao descartar janelas de motor em operacao.
    rms_parado_g: Optional[float] = None

    # Parametros do kurtogram/envelope (Antoni 2006/2007). f_max default =
    # Nyquist - margem quando None.
    envelope_band_width_hz: float = 40.0
    envelope_f_min_hz: float = 60.0
    envelope_f_max_hz: Optional[float] = None

    def envelope_fmax(self) -> float:
        """f_max do kurtogram: explicito, ou Nyquist com margem de 200 Hz."""
        if self.envelope_f_max_hz is not None:
            return self.envelope_f_max_hz
        return self.fs / 2 - 200.0


# ---------------------------------------------------------------------------
# Instancias -- uma por maquina/dataset. Note que sao SO numeros fisicos.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ROPK -- acionamento da antena (manual da antena, ESSCO, 1972; relatorio de
# vibracao Teknikao, 2025). Reducao total do motor para a antena: 18.187:1. O
# primeiro estagio (6:1) tem pinhao de 10 dentes no eixo do motor e coroa de 60.
#
# O 1X do motor nao e fixo: acompanha a velocidade comandada da antena.
#   f_motor [Hz] = velocidade_antena [graus/s] x 18187 / 360
# 0,4 grau/s -> 20,2 Hz; 1 grau/s -> 50,5 Hz.
# ---------------------------------------------------------------------------
ROPK_REDUCAO_TOTAL = 18187.0
ROPK_RELACAO_ESTAGIO_ENTRADA = 6.0
ROPK_DENTES_PINHAO_ENTRADA = 10

# Tolerancia do rastreio do 1X quando a velocidade da antena e conhecida. O
# servo controla a velocidade, entao o 1X real fica perto do calculado; +-3%
# cobre o erro da taxa de amostragem (ex.: 782 contra 800 Hz) sem deixar o
# rastreio pular para picos vizinhos quando o 1X e fraco perto do engrenamento.
ROPK_TOL_1X_VELOCIDADE_CONHECIDA = 0.03


def f_motor_ropk(velocidade_antena_graus_s: float) -> float:
    """1X do motor (Hz) para uma velocidade da antena (graus/s)."""
    return abs(float(velocidade_antena_graus_s)) * ROPK_REDUCAO_TOTAL / 360.0


def frequencias_trem_ropk(velocidade_antena_graus_s: float) -> dict:
    """
    Frequencias caracteristicas do primeiro estagio para uma velocidade da
    antena: volta do motor (1X), volta da coroa de 60 dentes e engrenamento
    do par 10/60 (dentes do pinhao x 1X). Defeito de engrenagem aparece como
    aumento do engrenamento e bandas laterais a +-1X em torno dele.
    """
    f1 = f_motor_ropk(velocidade_antena_graus_s)
    return {
        "motor_1x": f1,
        "coroa_entrada": f1 / ROPK_RELACAO_ESTAGIO_ENTRADA,
        "engrenamento_entrada": ROPK_DENTES_PINHAO_ENTRADA * f1,
    }


# ROPK -- servomotor da antena, sensor triaxial (ADXL345), 800 leituras/s (I2C).
# A analise vai ate 400 Hz; na coleta, a taxa medida em cada arquivo substitui fs.
# f_rot_nominal = 50 Hz e o 1X com a antena a cerca de 1 grau/s (3.000 rpm,
# rotacao nominal da placa) e e a referencia em que as bandas abaixo estao
# escritas. Para outra velocidade, passe f_rot=f_motor_ropk(v) ao extrator
# (diagnose_faults.extrair_indicadores_diagnostico): as bandas escalam com ele.
# A faixa do rolamento (160 a 215 Hz a 50 Hz) e a regiao tipica da batida na
# pista externa em rolamentos de esferas, larga porque o modelo nao consta da
# documentacao. O que a regra compara e a energia nessa faixa com o normal do
# proprio motor, medido na coleta piloto.
PERFIL_ROPK = PerfilMaquina(
    nome="ROPK",
    fs=800,
    f_rot_nominal=50.0,
    band_width_hz=6.0,
    bearing_bands={"pista_externa": (178.0, 160.0, 215.0)},
    sub_band=(2.0, 42.0),
    triaxial=True,
    usa_rastreio_1x=True,
    envelope_band_width_hz=40.0,
    envelope_f_min_hz=60.0,
    envelope_f_max_hz=390.0,
)

# CWRU -- bancada de rolamento SKF 6205-2RS (drive end). Mono-axial, fs = 12 kHz.
# Frequencias de defeito a REF_RPM = 1797 rpm (f_rot = 29.95 Hz); escaladas por
# carga fora daqui (a f_rot real por arquivo e passada ao extrator). O 1X fica
# enterrado sob as frequencias de defeito -> nao rastreia 1X (velocidade vem da
# RPM conhecida por carga). Envelope busca ressonancias ate perto do Nyquist.
PERFIL_CWRU = PerfilMaquina(
    nome="CWRU",
    fs=12000,
    f_rot_nominal=29.95,          # 1797 rpm / 60
    band_width_hz=6.0,
    # SKF 6205-2RS a 1797 rpm; banda estreita (+-6 Hz) em torno de cada
    # frequencia de defeito, que e conhecida com precisao.
    bearing_bands={
        "pista_externa": (107.4, 107.4 - 6.0, 107.4 + 6.0),
        "pista_interna": (162.2, 162.2 - 6.0, 162.2 + 6.0),
        "esfera":        (141.2, 141.2 - 6.0, 141.2 + 6.0),
    },
    sub_band=None,
    triaxial=False,
    usa_rastreio_1x=False,
    envelope_band_width_hz=400.0,
    envelope_f_min_hz=300.0,
    envelope_f_max_hz=5800.0,      # Nyquist (6 kHz) - margem de 200 Hz
)

# Ottawa (UOEMD-VAFCVS) -- falha de ROTOR (desbalanceamento/desalinhamento) em
# motor de inducao. Bi-axial (2 acelerometros), fs = 2 kHz apos decimacao,
# 1X nominal por codigo de velocidade (15/30/45/60 Hz). Sem rolamento
# caracterizado (foco em rotor). Motor de inducao tem escorregamento -> rastreia
# o 1X real. Sem banda sub (folga nao rotulada no dataset).
PERFIL_OTTAWA = PerfilMaquina(
    nome="Ottawa",
    fs=2000,
    f_rot_nominal=60.0,            # sobrescrito por arquivo (VELOCIDADE_HZ)
    band_width_hz=3.0,
    bearing_bands=None,
    sub_band=None,
    triaxial=False,
    usa_rastreio_1x=True,
    tol_1x=0.15,
)

# MAFAULDA (UFRJ/SMT) -- falha de ROTOR num simulador SpectraQuest MFS-ABVT.
# TRIAXIAL com orientacao DOCUMENTADA (acelerometro overhang): axial (col 5),
# radial (col 6), tangencial (col 7) -- as duas ultimas no plano radial. Por
# isso e a base que permite separar desbalanceamento de desalinhamento pela
# direcao da vibracao. A frequencia de rotacao
# (1X) vem do proprio nome do arquivo (ex.: 36.4544.csv = 36.45 Hz) e e
# refinada pelo pico real. fs original 50 kHz, decimada para 2 kHz (rotor: 1X
# ate ~60 Hz, harmonicos bem cobertos). Rolamento (overhang/underhang) fica
# fora deste perfil -- ja coberto pelo CWRU.
PERFIL_MAFAULDA = PerfilMaquina(
    nome="MAFAULDA",
    fs=2000,
    f_rot_nominal=30.0,           # sobrescrito por arquivo (nome = freq. de rotacao)
    band_width_hz=3.0,
    bearing_bands=None,
    sub_band=None,
    triaxial=True,
    usa_rastreio_1x=True,
    tol_1x=0.10,
)

# Paderborn (KAt-DataCenter) -- falha de ROLAMENTO 6203 com DANO REAL por fadiga
# acelerada, alem de dano artificial. Mono-axial (canal vibration_1, 64 kHz),
# decimado para 32 kHz. A
# velocidade e conhecida pela condicao de operacao (N09=900 rpm=15 Hz,
# N15=1500 rpm=25 Hz), entao NAO rastreia 1X (igual ao CWRU). Frequencias de
# defeito do 6203 (fatores x f_rot): BPFO 3.053, BPFI 4.947 -- definidas a 15 Hz
# e escaladas pela velocidade real. BSF omitido: nao ha classe de falha de
# esfera no Paderborn e ~2x f_rot se confunde com o 2X.
PERFIL_PADERBORN = PerfilMaquina(
    nome="Paderborn",
    fs=32000,                     # 64 kHz nativo decimado so por 2 (preserva alta freq.)
    f_rot_nominal=15.0,           # bandas definidas a 15 Hz; f_rot real por arquivo
    band_width_hz=5.0,
    bearing_bands={
        "pista_externa": (45.8, 45.8 - 6.0, 45.8 + 6.0),   # BPFO = 3.053 x 15 Hz
        "pista_interna": (74.2, 74.2 - 6.0, 74.2 + 6.0),   # BPFI = 4.947 x 15 Hz
    },
    sub_band=None,
    triaxial=False,
    usa_rastreio_1x=False,
    envelope_band_width_hz=1000.0,
    envelope_f_min_hz=1000.0,
    envelope_f_max_hz=15800.0,    # Nyquist (16 kHz) - margem de 200 Hz
)

# Mendeley zx8pfhdtnb (Mechanical faults in rotating machinery) -- falha de ROTOR
# com 4 condicoes rotuladas: normal, desbalanceamento, desalinhamento e folga
# mecanica. E a unica base do trabalho com folga real. 4 acelerometros radiais
# (sem eixo axial), 25 kHz. O 1X medido no sinal e de cerca de 22 Hz. Decimado
# para 2,5 kHz (harmonicos de rotor ate ~8X = 176 Hz). sub_band cobre a regiao
# de 0,2X a 0,8X.
PERFIL_MENDELEY_ROTOR = PerfilMaquina(
    nome="MendeleyRotor",
    fs=2500,
    f_rot_nominal=22.0,           # medido no dado real (pico 1X ~21.5-22.1 Hz)
    band_width_hz=3.0,
    bearing_bands=None,
    sub_band=(5.0, 18.0),         # sub-sincrono: ~0.23X..0.82X (0.5X ~= 11 Hz)
    triaxial=False,
    usa_rastreio_1x=True,
    tol_1x=0.12,
    rms_parado_g=0.01,            # bancada de baixa amplitude (RMS ~0.04 girando)
)
