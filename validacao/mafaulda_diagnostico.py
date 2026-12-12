"""
Estagio 2 (diagnostico) na base MAFAULDA (UFRJ): separar desbalanceamento de
desalinhamento pela direcao da vibracao.

O acelerometro triaxial tem orientacao documentada, e por isso esta e a base que
permite testar a regra de direcao (radial x axial). Sao usadas so as janelas com
falha: a pergunta aqui e qual falha, e nao se ha falha, que cabe ao Estagio 1
(mafaulda_deteccao.py).

Arquivos CSV sem cabecalho, 8 colunas, 50 kHz. Usa-se o acelerometro externo
(overhang): coluna 5 axial, 6 radial, 7 tangencial. O nome do arquivo e a
rotacao em Hz. O normal de cada janela vem dos arquivos saudaveis com rotacao
proxima. Ate 80 arquivos por classe, em amostragem uniforme.

Uso: python validacao/mafaulda_diagnostico.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import DADOS, SEMENTE, exigir, gravar, matriz_confusao
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_MAFAULDA
from vibration_features import decimate_cascade, janelar

PASTA = os.path.join(DADOS, "mafaulda", "raw")
FS_ORIGINAL = 50000
JANELA_S = 1.0
MAX_ARQUIVOS = 80
TOLERANCIA_HZ = 2.5
COLUNAS = {"x": 5, "y": 6, "z": 4}          # radial, tangencial, axial (a partir de 0)
CLASSES = {"desbalanceamento": ["imbalance"],
           "desalinhamento": ["horizontal-misalignment", "vertical-misalignment"]}


def _amostra(lista):
    if len(lista) <= MAX_ARQUIVOS:
        return lista
    return [lista[i] for i in np.linspace(0, len(lista) - 1, MAX_ARQUIVOS).round().astype(int)]


def arquivos_com_falha(classe):
    achados = [a for sub in CLASSES[classe]
               for a in glob.glob(os.path.join(PASTA, sub, "**", "*.csv"), recursive=True)]
    return _amostra(exigir(sorted(achados), PASTA))


def arquivos_saudaveis():
    """Embaralhados antes de dividir: o nome e a rotacao, e cada parte precisa de todas as rotacoes."""
    lista = _amostra(exigir(sorted(glob.glob(os.path.join(PASTA, "normal", "*.csv"))), PASTA))
    return [lista[i] for i in np.random.default_rng(SEMENTE).permutation(len(lista))]


def indicadores(caminho):
    """(rotacao em Hz, indicadores de cada janela) de um arquivo."""
    f_rot = float(os.path.splitext(os.path.basename(caminho))[0])
    d = pd.read_csv(caminho, header=None).to_numpy()
    eixos = {e: janelar(decimate_cascade(d[:, c], FS_ORIGINAL, PERFIL_MAFAULDA.fs), PERFIL_MAFAULDA.fs, JANELA_S)
             for e, c in COLUNAS.items()}
    return f_rot, [extrair_indicadores_diagnostico({"x": x, "y": y, "z": z}, PERFIL_MAFAULDA, f_rot=f_rot)
                   for x, y, z in zip(eixos["x"], eixos["y"], eixos["z"])]


def normal_por_rotacao(arquivos):
    """Funcao que devolve o normal calculado com os arquivos saudaveis de rotacao proxima."""
    base = [indicadores(a) for a in arquivos]

    def normal(f_rot):
        tol = TOLERANCIA_HZ
        while True:
            achados = [i for f, inds in base if abs(f - f_rot) <= tol for i in inds]
            if achados or tol >= 30:
                return agregar_baseline(achados)
            tol *= 2
    return normal


def main():
    print("MAFAULDA -- Estagio 2 (diagnostico)")
    saudaveis = arquivos_saudaveis()
    normal = normal_por_rotacao(saudaveis[:len(saudaveis) // 2])
    reais, preditos = [], []
    for classe in CLASSES:
        for caminho in arquivos_com_falha(classe):
            f_rot, inds = indicadores(caminho)
            for ind in inds:
                falha = diagnosticar_janela(ind, normal(f_rot), PERFIL_MAFAULDA)["falha_provavel"]
                reais.append(classe)
                preditos.append(falha.split("_")[0])       # desalinhamento_angular/_paralelo -> desalinhamento
    res = matriz_confusao(reais, preditos, ["desbalanceamento", "desalinhamento", "indeterminado"])
    del res["falhas_apontadas_como_falha"]                 # nao ha janelas saudaveis nesta avaliacao
    pares = [(r, p) for r, p in zip(reais, preditos) if p != "indeterminado"]
    res["janelas_classificadas"] = len(pares)
    res["separacao_correta"] = 100 * sum(r == p for r, p in pares) / len(pares)
    print(f"Separacao correta entre as janelas classificadas: {res['separacao_correta']:.1f}% de {len(pares)}")
    gravar(__file__, "MAFAULDA", "diagnostico", res)


if __name__ == "__main__":
    main()
