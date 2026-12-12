"""
Estagio 2 (diagnostico) na base de Paderborn: rolamento 6203 com dano real por
fadiga acelerada, alem de dano artificial.

E a base mais dificil: o dano real ainda e pequeno, e o rolamento saudavel ja
produz pequenos impactos. Ela mostra o limite do metodo.

Condicao de operacao N15_M07_F10 (1.500 rpm, 0,7 Nm, 1.000 N), 6 rolamentos por
classe e 6 gravacoes de cada um. Metade das janelas saudaveis define o normal; a
outra metade mede o diagnostico falso.

Uso: python validacao/paderborn_diagnostico.py
"""

import glob
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import DADOS, exigir, gravar, matriz_confusao
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_PADERBORN
from vibration_features import decimate_cascade, janelar

PASTA = os.path.join(DADOS, "paderborn", "raw")
FS_ORIGINAL = 64000
JANELA_S = 1.0
CONDICAO = "N15_M07_F10"
F_ROT = 25.0                       # 1.500 rpm
GRAVACOES = 6                      # por rolamento, das 20 disponiveis
ROLAMENTOS = {
    "normal": ["K001", "K002", "K003", "K004", "K005", "K006"],
    # 04, 15, 22, 30 / 04, 14, 17, 21 = dano real; 01 e 07 = dano artificial
    "rolamento_pista_externa": ["KA04", "KA15", "KA22", "KA30", "KA01", "KA07"],
    "rolamento_pista_interna": ["KI04", "KI14", "KI17", "KI21", "KI01", "KI07"],
}


def _vibracao(caminho):
    raw = loadmat(caminho, struct_as_record=False, squeeze_me=True)
    canais = np.atleast_1d(raw[next(k for k in raw if not k.startswith("__"))].Y)
    return next(np.asarray(c.Data, dtype=float).ravel() for c in canais if c.Name == "vibration_1")


def carregar_classe(classe):
    janelas = []
    for cod in ROLAMENTOS[classe]:
        pasta = os.path.join(PASTA, cod)
        for caminho in exigir(sorted(glob.glob(os.path.join(pasta, f"{CONDICAO}_{cod}_*.mat"))), pasta)[:GRAVACOES]:
            janelas += janelar(decimate_cascade(_vibracao(caminho), FS_ORIGINAL, PERFIL_PADERBORN.fs),
                               PERFIL_PADERBORN.fs, JANELA_S)
    return janelas


def extrair(janela):
    return extrair_indicadores_diagnostico({"principal": janela}, PERFIL_PADERBORN, f_rot=F_ROT)


def diagnosticar(indicadores, normal):
    falha = diagnosticar_janela(indicadores, normal, PERFIL_PADERBORN)["falha_provavel"]
    return falha if falha.startswith("rolamento_") else "normal"


def main():
    print("Paderborn -- Estagio 2 (diagnostico)")
    saudaveis = carregar_classe("normal")
    corte = len(saudaveis) // 2
    normal = agregar_baseline([extrair(j) for j in saudaveis[:corte]])
    reais, preditos = [], []
    for classe in ROLAMENTOS:
        for j in (saudaveis[corte:] if classe == "normal" else carregar_classe(classe)):
            reais.append(classe)
            preditos.append(diagnosticar(extrair(j), normal))
    gravar(__file__, "Paderborn", "diagnostico", matriz_confusao(reais, preditos, list(ROLAMENTOS)))


if __name__ == "__main__":
    main()
