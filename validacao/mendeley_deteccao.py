"""
Estagio 1 (deteccao) na base Mendeley.

A bancada gira sempre a cerca de 22 Hz, entao um normal de referencia basta.
Das janelas saudaveis, 40% definem o normal, 30% treinam e 30% medem o alarme
falso. Aos atributos relativos junta-se a razao entre os harmonicos 2X a 6X e o
1X, que cresce com a folga.

Uso: python validacao/mendeley_deteccao.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import SEMENTE, avaliar_deteccao, gravar
from diagnose_faults import agregar_baseline
from mendeley_diagnostico import TESTES, carregar_classe, extrair

ATRIBUTOS = ["log_rms_sobre_normal", "log_1x_sobre_normal", "log_2x1x_sobre_normal", "log_harmonicos_sobre_1x",
             "curtose"]


def vetor(ind, normal):
    razao = ind["banda_2x_radial"] / max(ind["banda_1x_radial"], 1e-9)
    razao_normal = normal["banda_2x_radial"] / max(normal["banda_1x_radial"], 1e-9)
    razoes = [ind["rms"] / max(normal["rms"], 1e-9),
              ind["banda_1x_radial"] / max(normal["banda_1x_radial"], 1e-9),
              razao / max(razao_normal, 1e-9),
              ind["banda_harm_radial"] / max(ind["banda_1x_radial"], 1e-9)]
    return [np.log(max(r, 1e-9)) for r in razoes] + [ind["kurtosis"]]


def dividir_saudaveis():
    """(normal de referencia, treino, teste): 40%, 30% e 30% das janelas saudaveis."""
    janelas = carregar_classe("normal")
    janelas = [janelas[i] for i in np.random.default_rng(SEMENTE).permutation(len(janelas))]
    c1 = int(len(janelas) * 0.4)
    c2 = c1 + int(len(janelas) * 0.3)
    return janelas[:c1], janelas[c1:c2], janelas[c2:]


def main():
    print("Mendeley -- Estagio 1 (deteccao)")
    referencia, treino, teste = dividir_saudaveis()
    normal = agregar_baseline([extrair(j) for j in referencia])
    avaliacao = [vetor(extrair(j), normal) for j in teste]
    classes = ["normal"] * len(teste)
    for classe in TESTES:
        if classe != "normal":
            novos = [vetor(extrair(j), normal) for j in carregar_classe(classe)]
            avaliacao += novos
            classes += [classe] * len(novos)
    gravar(__file__, "Mendeley", "deteccao",
           avaliar_deteccao([vetor(extrair(j), normal) for j in treino], avaliacao, classes, ATRIBUTOS))


if __name__ == "__main__":
    main()
