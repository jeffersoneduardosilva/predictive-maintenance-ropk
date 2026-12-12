"""
Estagio 1 (deteccao) na base de Ottawa.

O espectro normal do motor de inducao muda muito com a velocidade e a carga.
Por isso os atributos sao razoes sobre o normal de cada combinacao de
velocidade e carga, o que permite reunir as oito combinacoes num modelo so.
Das janelas saudaveis de cada combinacao, 40% definem o normal de referencia,
30% treinam e o restante mede o alarme falso.

Uso: python validacao/ottawa_deteccao.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import avaliar_deteccao, gravar
from diagnose_faults import agregar_baseline
from ottawa_diagnostico import carregar, extrair

JANELA_S = 0.5
ATRIBUTOS = ["rms_sobre_normal", "1x_sobre_normal", "2x1x_sobre_normal", "desvio_de_fase", "curtose"]


def vetor(ind, normal):
    razao = ind["banda_2x_radial"] / max(ind["banda_1x_radial"], 1e-9)
    razao_normal = normal["banda_2x_radial"] / max(normal["banda_1x_radial"], 1e-9)
    desvio = (ind["fase_diff_1x"] - normal["fase_diff_1x"] + 180.0) % 360.0 - 180.0
    return [ind["rms"] / max(normal["rms"], 1e-9),
            ind["banda_1x_radial"] / max(normal["banda_1x_radial"], 1e-9),
            razao / max(razao_normal, 1e-9), abs(desvio), ind["kurtosis"]]


def main():
    print("Ottawa -- Estagio 1 (deteccao)")
    arquivos = carregar(JANELA_S)
    normais, treino, avaliacao, classes = {}, [], [], []
    for rotulo, chave, f_rot, janelas in arquivos:
        if rotulo != "normal":
            continue
        c1 = max(1, int(len(janelas) * 0.4))
        c2 = c1 + max(1, int(len(janelas) * 0.3))
        normais[chave] = agregar_baseline([extrair(j, f_rot) for j in janelas[:c1]])
        treino += [vetor(extrair(j, f_rot), normais[chave]) for j in janelas[c1:c2]]
        avaliacao += [vetor(extrair(j, f_rot), normais[chave]) for j in janelas[c2:]]
        classes += ["normal"] * len(janelas[c2:])
    for rotulo, chave, f_rot, janelas in arquivos:
        if rotulo != "normal":
            avaliacao += [vetor(extrair(j, f_rot), normais[chave]) for j in janelas]
            classes += [rotulo] * len(janelas)
    gravar(__file__, "Ottawa", "deteccao", avaliar_deteccao(treino, avaliacao, classes, ATRIBUTOS))


if __name__ == "__main__":
    main()
