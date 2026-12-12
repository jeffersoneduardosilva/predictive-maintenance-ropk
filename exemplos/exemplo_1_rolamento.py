"""
Exemplo 1 -- defeito na pista externa de um rolamento (base CWRU), do dado ao
resultado. Usa as mesmas funcoes e os mesmos limiares de ../validacao.

Uso: python exemplos/exemplo_1_rolamento.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(AQUI, "..", "src"), os.path.join(AQUI, "..", "validacao")]
from cwru_diagnostico import JANELA_S, PASTA, carregar_sinal, extrair
from diagnose_faults import agregar_baseline, diagnosticar_janela, envelope_spectrum
from machine_profile import PERFIL_CWRU as P
from vibration_features import janelar

AZUL, VERMELHO, CINZA = "#1f4e79", "#c0392b", "#8c8c8c"
CARGA = 0


def curtose_por_faixa(x):
    centros, valores, f0 = [], [], P.envelope_f_min_hz
    while f0 + P.envelope_band_width_hz <= P.envelope_fmax():
        b, a = butter(4, [f0, f0 + P.envelope_band_width_hz], btype="bandpass", fs=P.fs)
        centros.append(f0 + P.envelope_band_width_hz / 2)
        valores.append(float(kurtosis(filtfilt(b, a, x - x.mean()))))
        f0 += P.envelope_band_width_hz / 2
    return np.array(centros), np.array(valores)


def main():
    saudaveis = janelar(carregar_sinal(os.path.join(PASTA, f"Normal_{CARGA}.mat")), P.fs, JANELA_S)
    falha = janelar(carregar_sinal(os.path.join(PASTA, f"OR0076_{CARGA}.mat")), P.fs, JANELA_S)[0]

    print("1. DADO")
    print(f"   OR0076_{CARGA}.mat: {len(falha)} leituras em {JANELA_S:.0f} s ({P.fs} por segundo), em g")
    print("   primeiras leituras:", ", ".join(f"{v:.4f}" for v in falha[:6]))

    print("2. FISICA DO ROLAMENTO (SKF 6205, eixo a 1.797 rpm = 29,95 Hz)")
    alvos = {c: v[0] for c, v in P.bearing_bands.items()}
    for classe, f in alvos.items():
        print(f"   defeito na {classe:<14} repete a {f:.1f} Hz")

    print("3. NORMAL DA MAQUINA")
    base = saudaveis[:len(saudaveis) // 2]
    normal = agregar_baseline([extrair(j, CARGA) for j in base])
    print(f"   media dos indicadores de {len(base)} janelas saudaveis da mesma carga")

    print("4. ENVELOPE")
    ind = extrair(falha, CARGA)
    faixa = ind["banda_ressonancia"]
    print(f"   faixa mais impulsiva: {faixa[0]:.0f} a {faixa[1]:.0f} Hz (curtose {ind['curtose_envelope']:.1f})")

    print("5. REGRAS: energia na frequencia de cada defeito, em vezes o normal (limite: 3)")
    print(f"   {'defeito':<16}{'espectro':>10}{'envelope':>10}")
    for classe in alvos:
        r = [ind["bearing"][classe][k] / normal["bearing"][classe][k] for k in ("banda", "envelope")]
        print(f"   {classe:<16}{r[0]:>10.1f}{r[1]:>10.1f}")

    print("6. RESULTADO")
    res = diagnosticar_janela(ind, normal, P)
    print(f"   falha provavel: {res['falha_provavel']}")
    print(f"   evidencia: {res['criterio']}")

    fig, axs = plt.subplots(2, 2, figsize=(13, 7.6))
    n = int(0.1 * P.fs)
    t = np.arange(n) / P.fs * 1000
    axs[0, 0].plot(t, falha[:n], color=VERMELHO, lw=0.8, label="pista externa")
    axs[0, 0].plot(t, saudaveis[0][:n], color=AZUL, lw=0.8, label="saudável")
    axs[0, 0].set(title="1. O dado: 0,1 s de vibração", xlabel="tempo (ms)", ylabel="aceleração (g)")
    axs[0, 0].legend(loc="upper right", ncol=2)

    mag = np.abs(np.fft.rfft((falha - falha.mean()) * np.hamming(len(falha)))) * 2 / len(falha)
    f = np.fft.rfftfreq(len(falha), 1 / P.fs)
    axs[0, 1].plot(f, mag, color=VERMELHO, lw=0.6)
    axs[0, 1].axvspan(*faixa, color=CINZA, alpha=0.3)
    axs[0, 1].set(title="2. O espectro (FFT); em cinza, a faixa escolhida no passo 3", xlabel="frequência (Hz)",
                  ylabel="amplitude (g)")

    centros, curt = curtose_por_faixa(falha)
    cores = [VERMELHO if abs(c - sum(faixa) / 2) < 1 else AZUL for c in centros]
    axs[1, 0].bar(centros, curt, width=P.envelope_band_width_hz * 0.45, color=cores)
    axs[1, 0].set(title=f"3. A faixa mais impulsiva: {faixa[0]:.0f} a {faixa[1]:.0f} Hz",
                  xlabel="centro da faixa filtrada (Hz)", ylabel="curtose")

    for x, cor, nome in ((saudaveis[0], AZUL, "saudável"), (falha, VERMELHO, "pista externa")):
        fe, me = envelope_spectrum(x, P.fs, faixa)
        axs[1, 1].plot(fe[fe <= 400], me[fe <= 400], color=cor, lw=1, label=nome)
    topo = axs[1, 1].get_ylim()[1]
    axs[1, 1].text(P.f_rot_nominal + 4, topo * 0.9, "rotação\n30 Hz", color=CINZA, fontsize=9)
    for classe, nome in (("pista_externa", "externa"), ("esfera", "esfera"), ("pista_interna", "interna")):
        cor = VERMELHO if classe == "pista_externa" else CINZA
        axs[1, 1].axvline(alvos[classe], color=cor, ls="--", lw=0.9, zorder=0)
        altura = 1.16 if classe == "esfera" else 1.02
        axs[1, 1].text(alvos[classe], topo * altura, f"{nome}\n{alvos[classe]:.0f} Hz", color=cor, ha="center",
                       va="bottom", fontsize=9)
    axs[1, 1].set_ylim(0, topo * 1.35)
    axs[1, 1].set(title="4. O envelope: pico em 107 Hz, o ritmo da pista externa",
                  xlabel="frequência de repetição (Hz)", ylabel="amplitude (g)")
    axs[1, 1].legend(loc="center right")
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.title.set_fontsize(12)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, "exemplo_1_rolamento.png"), dpi=130)
    print("\nFigura gravada em exemplos/exemplo_1_rolamento.png")


if __name__ == "__main__":
    main()
