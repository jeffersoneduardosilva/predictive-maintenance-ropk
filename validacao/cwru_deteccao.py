"""
Estagio 1 (deteccao) na base CWRU: o sistema percebe, sem conhecer nenhuma
falha, que a janela nao e normal?

Janelas de 0,5 s, para ter janelas saudaveis em numero suficiente para o
treino. As saudaveis das quatro cargas sao reunidas: metade treina, metade mede
o alarme falso. A bancada tem uma maquina so, entao o Z-score compara cada janela
com o normal da propria maquina, e nao com outros motores.

Uso: python validacao/cwru_deteccao.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import SEMENTE, avaliar_deteccao, gravar
from cwru_diagnostico import carregar, extrair

JANELA_S = 0.5
ATRIBUTOS = ["rms", "curtose", "curtose_envelope", "maior_banda_defeito", "maior_envelope_defeito"]


def vetor(ind):
    """
    Para detectar, interessa se alguma das frequencias de defeito subiu, e nao
    qual. Elas andam juntas no sinal saudavel, e usar so a maior evita uma
    covariancia mal condicionada na distancia de Mahalanobis.
    """
    return [ind["rms"], ind["kurtosis"], ind["curtose_envelope"],
            max(d["banda"] for d in ind["bearing"].values()),
            max(d["envelope"] for d in ind["bearing"].values())]


def main():
    print("CWRU -- Estagio 1 (deteccao)")
    saudaveis, falhas, classes = [], [], []
    for carga, rotulo, janelas in carregar(JANELA_S):
        vs = [vetor(extrair(j, carga)) for j in janelas]
        if rotulo == "normal":
            saudaveis += vs
        else:
            falhas += vs
            classes += [rotulo] * len(vs)
    ordem = np.random.default_rng(SEMENTE).permutation(len(saudaveis))
    corte = len(saudaveis) // 2
    treino, teste = [saudaveis[i] for i in ordem[:corte]], [saudaveis[i] for i in ordem[corte:]]
    gravar(__file__, "CWRU", "deteccao",
           avaliar_deteccao(treino, teste + falhas, ["normal"] * len(teste) + classes, ATRIBUTOS))


if __name__ == "__main__":
    main()
