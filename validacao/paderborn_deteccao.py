"""
Estagio 1 (deteccao) na base de Paderborn (rolamento com dano real).

Mesmos atributos da base CWRU. Metade das janelas saudaveis treina, metade mede
o alarme falso.

Uso: python validacao/paderborn_deteccao.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import SEMENTE, avaliar_deteccao, gravar
from cwru_deteccao import ATRIBUTOS, vetor
from paderborn_diagnostico import ROLAMENTOS, carregar_classe, extrair


def main():
    print("Paderborn -- Estagio 1 (deteccao)")
    vetores = {c: [vetor(extrair(j)) for j in carregar_classe(c)] for c in ROLAMENTOS}
    saudaveis = vetores.pop("normal")
    ordem = np.random.default_rng(SEMENTE).permutation(len(saudaveis))
    corte = len(saudaveis) // 2
    avaliacao = [saudaveis[i] for i in ordem[corte:]]
    classes = ["normal"] * len(avaliacao)
    for classe, vs in vetores.items():
        avaliacao += vs
        classes += [classe] * len(vs)
    gravar(__file__, "Paderborn", "deteccao",
           avaliar_deteccao([saudaveis[i] for i in ordem[:corte]], avaliacao, classes, ATRIBUTOS))


if __name__ == "__main__":
    main()
