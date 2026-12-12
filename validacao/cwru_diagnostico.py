"""
Estagio 2 (diagnostico) na base CWRU: defeito de rolamento usinado na pista
externa, na pista interna e na esfera (SKF 6205-2RS).

40 arquivos: saudavel e 9 defeitos, cada um com 4 cargas do motor (0 a 3 HP). A
carga muda a rotacao e, com ela, as frequencias de defeito. Os arquivos com
falha foram gravados a 12 kHz e os saudaveis a 48 kHz; estes sao reduzidos a
12 kHz com filtro anti-aliasing.

O normal e calculado por carga, com metade das janelas saudaveis daquela carga;
a outra metade mede o diagnostico falso.

Uso: python validacao/cwru_diagnostico.py
"""

import glob
import os
import re
import sys

from scipy.io import loadmat

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import DADOS, exigir, gravar, matriz_confusao
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_CWRU
from vibration_features import decimate_cascade, janelar

PASTA = os.path.join(DADOS, "cwru", "raw", "cwru")
JANELA_S = 2.0
RPM_POR_CARGA = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
ROTULOS = {
    "Normal": "normal",
    "IR007": "rolamento_pista_interna", "IR014": "rolamento_pista_interna", "IR021": "rolamento_pista_interna",
    "OR0076": "rolamento_pista_externa", "OR0146": "rolamento_pista_externa", "OR0216": "rolamento_pista_externa",
    "B007": "rolamento_esfera", "B014": "rolamento_esfera", "B021": "rolamento_esfera",
}
CLASSES = ["normal", "rolamento_pista_externa", "rolamento_pista_interna", "rolamento_esfera"]


def carregar_sinal(caminho):
    """Canal do mancal do lado do motor (DE), a 12 kHz."""
    raw = loadmat(caminho)
    sinal = raw[next(k for k in raw if k.endswith("DE_time"))].flatten().astype(float)
    fs = 48000 if len(sinal) > 300_000 else 12000     # ~10 s: 480 mil amostras a 48 kHz, 120 mil a 12 kHz
    return decimate_cascade(sinal, fs, PERFIL_CWRU.fs)


def carregar(janela_s):
    """[(carga, rotulo, janelas)] de todos os arquivos da base."""
    saida = []
    for caminho in exigir(sorted(glob.glob(os.path.join(PASTA, "*.mat"))), PASTA):
        condicao, carga = re.match(r"^(.+)_(\d)\.mat$", os.path.basename(caminho)).groups()
        saida.append((int(carga), ROTULOS[condicao], janelar(carregar_sinal(caminho), PERFIL_CWRU.fs, janela_s)))
    return saida


def extrair(janela, carga):
    return extrair_indicadores_diagnostico({"principal": janela}, PERFIL_CWRU, f_rot=RPM_POR_CARGA[carga] / 60)


def diagnosticar(indicadores, normal):
    falha = diagnosticar_janela(indicadores, normal, PERFIL_CWRU)["falha_provavel"]
    return falha if falha.startswith("rolamento_") else "normal"


def main():
    print("CWRU -- Estagio 2 (diagnostico)")
    arquivos = carregar(JANELA_S)
    normais, saudaveis_teste = {}, {}
    for carga, rotulo, janelas in arquivos:
        if rotulo == "normal":
            corte = max(1, len(janelas) // 2)
            normais[carga] = agregar_baseline([extrair(j, carga) for j in janelas[:corte]])
            saudaveis_teste[carga] = janelas[corte:]

    reais, preditos = [], []
    for carga, rotulo, janelas in arquivos:
        for j in (saudaveis_teste[carga] if rotulo == "normal" else janelas):
            reais.append(rotulo)
            preditos.append(diagnosticar(extrair(j, carga), normais[carga]))
    gravar(__file__, "CWRU", "diagnostico", matriz_confusao(reais, preditos, CLASSES))


if __name__ == "__main__":
    main()
