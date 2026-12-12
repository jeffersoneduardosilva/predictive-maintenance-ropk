"""
Estagio 2 (diagnostico) na base Mendeley (Brito et al., 2023): falhas de rotor,
incluindo folga mecanica real, que nenhuma das outras bases tem.

20 arquivos zip, 5 por condicao. Cada zip traz cerca de 420 gravacoes de 1 s, a
25 kHz, com 4 acelerometros radiais. Usam-se o canal 0 (vertical, no
acoplamento) e as 60 primeiras gravacoes de cada zip. Metade das janelas
saudaveis define o normal; a outra metade mede o diagnostico falso.

Uso: python validacao/mendeley_diagnostico.py
"""

import glob
import io
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import DADOS, exigir, gravar, matriz_confusao
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_MENDELEY_ROTOR
from vibration_features import decimate_cascade

PASTA = os.path.join(DADOS, "mendeley", "raw")
FS_ORIGINAL = 25000
CANAL = 0
JANELAS_POR_TESTE = 60
TESTES = {"normal": [1, 3, 6, 9, 17], "desbalanceamento": [4, 7, 15, 18, 20],
          "desalinhamento": [2, 10, 11, 13, 16], "folga": [5, 8, 12, 14, 19]}


def carregar_teste(numero, n=JANELAS_POR_TESTE):
    """As n primeiras janelas de 1 s de um teste, a 2,5 kHz."""
    padrao = os.path.join(PASTA, f"Test {numero:02d}_*.zip")
    with zipfile.ZipFile(exigir(glob.glob(padrao), padrao)[0]) as z:
        nomes = sorted(m for m in z.namelist() if m.endswith(".npy"))[:n]
        return [decimate_cascade(np.load(io.BytesIO(z.read(m)))[CANAL], FS_ORIGINAL, PERFIL_MENDELEY_ROTOR.fs)
                for m in nomes]


def carregar_classe(classe):
    return [j for numero in TESTES[classe] for j in carregar_teste(numero)]


def extrair(janela):
    return extrair_indicadores_diagnostico({"principal": janela}, PERFIL_MENDELEY_ROTOR)


def diagnosticar(indicadores, normal):
    falha = diagnosticar_janela(indicadores, normal, PERFIL_MENDELEY_ROTOR)["falha_provavel"]
    return "normal" if falha == "indeterminado" else falha.split("_")[0]   # folga_mecanica -> folga


def main():
    print("Mendeley -- Estagio 2 (diagnostico)")
    saudaveis = carregar_classe("normal")
    corte = len(saudaveis) // 2
    normal = agregar_baseline([extrair(j) for j in saudaveis[:corte]])
    reais, preditos = [], []
    for classe in TESTES:
        for j in (saudaveis[corte:] if classe == "normal" else carregar_classe(classe)):
            reais.append(classe)
            preditos.append(diagnosticar(extrair(j), normal))
    gravar(__file__, "Mendeley", "diagnostico", matriz_confusao(reais, preditos, list(TESTES)))


if __name__ == "__main__":
    main()
