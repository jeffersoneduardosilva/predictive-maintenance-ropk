"""
Exemplo 2 -- desbalanceamento de um rotor (base Mendeley), do dado ao resultado.
Usa as mesmas funcoes e os mesmos limiares de ../validacao.

Uso: python exemplos/exemplo_2_desbalanceamento.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(AQUI, "..", "src"), os.path.join(AQUI, "..", "validacao")]
from diagnose_faults import THRESHOLDS, agregar_baseline, diagnosticar_janela
from machine_profile import PERFIL_MENDELEY_ROTOR as P
from mendeley_diagnostico import carregar_classe, carregar_teste, diagnosticar, extrair

AZUL, VERMELHO, CINZA = "#1f4e79", "#c0392b", "#8c8c8c"


def espectro(x):
    mag = np.abs(np.fft.rfft((x - x.mean()) * np.hamming(len(x)))) * 2 / np.hamming(len(x)).sum()
    return np.fft.rfftfreq(len(x), 1 / P.fs), mag


def medidas(ind, normal):
    """As tres medidas que as regras de rotor comparam com os limiares."""
    return {
        "desbalanceamento": ind["banda_1x_radial"] / normal["banda_1x_radial"],
        "desalinhamento": (ind["banda_2x_radial"] / ind["banda_1x_radial"])
        / (normal["banda_2x_radial"] / normal["banda_1x_radial"]),
        "folga": ind["banda_harm_radial"] / ind["banda_1x_radial"],
    }


def main():
    saudaveis = carregar_classe("normal")
    falha = carregar_teste(4, 1)[0]

    print("1. DADO")
    print(f"   Test 04 (desbalanceamento), primeira gravacao: {len(falha)} leituras em 1 s, em g")
    print("   primeiras leituras:", ", ".join(f"{v:.4f}" for v in falha[:6]))

    print("2. NORMAL DA MAQUINA")
    base = saudaveis[:len(saudaveis) // 2]
    normal = agregar_baseline([extrair(j) for j in base])
    print(f"   media dos indicadores de {len(base)} janelas saudaveis")

    print("3. ESPECTRO")
    ind = extrair(falha)
    print(f"   rotacao do eixo (1X) encontrada no sinal: {ind['freq_1x_real']:.1f} Hz")
    print(f"   energia em 1X: {ind['banda_1x_radial']:.4f} g; no normal: {normal['banda_1x_radial']:.4f} g")

    print("4. REGRAS")
    limites = {"desbalanceamento": (THRESHOLDS["razao_1x_elevado"], "1X, em vezes o normal"),
               "desalinhamento": (THRESHOLDS["razao_2x1x_relativa"], "2X/1X, em vezes o normal"),
               "folga": (THRESHOLDS["razao_harmonicos_folga"], "harmonicos 2X a 6X sobre 1X")}
    m = medidas(ind, normal)
    for nome, (limite, texto) in limites.items():
        print(f"   {nome:<18}{texto:<30}{m[nome]:>6.2f}   limite {limite:<5}"
              f"{'satisfeita' if m[nome] >= limite else 'nao satisfeita'}")

    print("5. RESULTADO DESTA JANELA")
    res = diagnosticar_janela(ind, normal, P)
    print(f"   falha provavel: {res['falha_provavel']}")
    print(f"   evidencia: {res['criterio']}")

    print("6. DA JANELA AO PERCENTUAL")
    todas = carregar_classe("desbalanceamento")
    certas = sum(diagnosticar(extrair(j), normal) == "desbalanceamento" for j in todas)
    print(f"   {certas} das {len(todas)} janelas com desbalanceamento receberam o tipo correto: "
          f"{100 * certas / len(todas):.1f}%")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.2, 1]})
    n = int(0.25 * P.fs)
    t = np.arange(n) / P.fs * 1000
    for x, cor, nome in ((falha, VERMELHO, "desbalanceado"), (saudaveis[0], AZUL, "saudável")):
        axs[0].plot(t, x[:n], color=cor, lw=0.9, label=nome)
        f, mag = espectro(x)
        axs[1].plot(f[f < 160], mag[f < 160], color=cor, lw=1.3, label=nome)
    axs[0].set(title="1. O dado: 0,25 s de vibração", xlabel="tempo (ms)", ylabel="aceleração (g)")
    axs[0].legend(loc="upper right")
    axs[1].set_ylim(0, axs[1].get_ylim()[1] * 1.1)
    for k in range(1, 7):
        axs[1].axvline(k * ind["freq_1x_real"], color=CINZA, ls=":", lw=0.9, zorder=0)
        axs[1].text(k * ind["freq_1x_real"], axs[1].get_ylim()[1], f"{k}X", ha="center", va="top", color=CINZA)
    axs[1].set(title="2. O espectro: cresce o pico da rotação (1X)", xlabel="frequência (Hz)", ylabel="amplitude (g)")
    nomes = list(limites)
    v = [m[k] / limites[k][0] for k in nomes]
    axs[2].barh(nomes[::-1], v[::-1], color=[VERMELHO if x >= 1 else CINZA for x in v[::-1]])
    axs[2].axvline(1, color="black", ls="--")
    for i, x in enumerate(v[::-1]):
        axs[2].text(max(x, 1), i, f"  {x:.2f}".replace(".", ","), va="center")
    axs[2].set_xlim(0, max(v) * 1.2)
    axs[2].set(title="3. As regras: medida ÷ limite", xlabel="acima de 1, a regra é satisfeita")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.title.set_fontsize(12)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, "exemplo_2_desbalanceamento.png"), dpi=130)
    print("\nFigura gravada em exemplos/exemplo_2_desbalanceamento.png")


if __name__ == "__main__":
    main()
