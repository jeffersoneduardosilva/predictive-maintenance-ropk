"""
Estagio 1 (deteccao) na base MAFAULDA.

Os atributos sao relativos ao normal da mesma rotacao, para reunir todas as
rotacoes num modelo so. As razoes entram em logaritmo, porque oscilam em torno
de 1 de forma multiplicativa. Dos arquivos saudaveis, 40% definem o normal, 30%
treinam e 30% medem o alarme falso.

Uso: python validacao/mafaulda_deteccao.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import avaliar_deteccao, gravar
from mafaulda_diagnostico import CLASSES, arquivos_com_falha, arquivos_saudaveis, indicadores, normal_por_rotacao

ATRIBUTOS = ["log_rms_sobre_normal", "log_1x_sobre_normal", "log_2x1x_sobre_normal", "axial_radial", "curtose"]


def vetor(ind, normal):
    razao = ind["banda_2x_radial"] / max(ind["banda_1x_radial"], 1e-9)
    razao_normal = normal["banda_2x_radial"] / max(normal["banda_1x_radial"], 1e-9)
    razoes = [ind["rms"] / max(normal["rms"], 1e-9),
              ind["banda_1x_radial"] / max(normal["banda_1x_radial"], 1e-9),
              razao / max(razao_normal, 1e-9)]
    return [np.log(max(r, 1e-9)) for r in razoes] + [ind["axial_radial_ratio"], ind["kurtosis"]]


def main():
    print("MAFAULDA -- Estagio 1 (deteccao)")
    saudaveis = arquivos_saudaveis()
    c1 = int(len(saudaveis) * 0.4)
    c2 = c1 + int(len(saudaveis) * 0.3)
    normal = normal_por_rotacao(saudaveis[:c1])

    def vetores(caminho):
        f_rot, inds = indicadores(caminho)
        return [vetor(i, normal(f_rot)) for i in inds]

    treino = [v for a in saudaveis[c1:c2] for v in vetores(a)]
    avaliacao = [v for a in saudaveis[c2:] for v in vetores(a)]
    classes = ["normal"] * len(avaliacao)
    for classe in CLASSES:
        novos = [v for a in arquivos_com_falha(classe) for v in vetores(a)]
        avaliacao += novos
        classes += [classe] * len(novos)
    gravar(__file__, "MAFAULDA", "deteccao", avaliar_deteccao(treino, avaliacao, classes, ATRIBUTOS))


if __name__ == "__main__":
    main()
