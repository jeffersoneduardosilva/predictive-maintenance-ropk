"""
Exemplo 3 -- os 22 atributos de uma janela (coleta piloto no ROPK), do dado ao
numero. Calcula a primeira e a ultima janela de 10 s da descida do motor el3 e
refaz a mao, pela formula, os atributos usados na coleta, para conferir a funcao
extract_features. A explicacao de cada atributo esta em ../ATRIBUTOS.md.

Os dados ja estao no repositorio: nao e preciso baixar nada.

Uso: python exemplos/exemplo_3_atributos.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(AQUI, "..", "src"), os.path.join(AQUI, "..", "coleta_piloto")]
from analise_coleta import ATRIBUTOS, DADOS, JAN10, SENTIDOS, carregar_ponto_motor, janelas, trechos
from vibration_features import ALL_FEATURE_COLS_3AXIS, extract_features

AZUL, VERMELHO, CINZA = "#1f4e79", "#c0392b", "#8c8c8c"


def espectro(x, fs):
    n = len(x)
    return np.fft.rfftfreq(n, 1 / fs), (2.0 / n) * np.abs(np.fft.rfft(x * np.hamming(n)))


def a_mao(W, fs):
    """Os atributos usados na coleta, escritos pela formula."""
    m = np.sqrt((W ** 2).sum(1))                           # intensidade em cada instante, juntando x, y e z
    rms = np.sqrt(np.mean(m ** 2))
    f, a = espectro(W[:, 2], fs)
    ok = (f >= 2) & (f <= 500)
    return {"rms": rms,
            "kurtosis": np.mean((m - m.mean()) ** 4) / np.mean((m - m.mean()) ** 2) ** 2,
            "crest_factor": m.max() / rms,
            "spectral_centroid": (f[ok] * a[ok]).sum() / a[ok].sum(),
            "rms_x": W[:, 0].std(), "rms_y": W[:, 1].std(), "rms_z": W[:, 2].std()}


def main():
    X, fs = carregar_ponto_motor(DADOS, "Motor 3")
    mov, _ = trechos(X, fs)
    descida = X[slice(*mov[SENTIDOS["elevacao"].index("desce")])]
    js = janelas(descida, fs, JAN10)                       # ja sem a gravidade: cada eixo menos a sua media
    pares = [("primeira", js[0][1]), ("ultima", js[-1][1])]
    fs = int(round(fs))
    print(f"el3, descida: {len(js)} janelas de 10 s, {len(js[0][1])} leituras por eixo em cada uma, {fs} por segundo\n")

    F = [extract_features(W[:, 0], W[:, 1], W[:, 2], fs=fs) for _, W in pares]
    print(f"{'atributo':<22}{'primeira':>12}{'ultima':>12}")
    for c in ALL_FEATURE_COLS_3AXIS:
        print(f"{c:<22}{F[0][c]:>12.4f}{F[1][c]:>12.4f}{'   usado na coleta' if c in ATRIBUTOS else ''}")

    print("\nConferencia pela formula:")
    for (nome, W), fx in zip(pares, F):
        mao = a_mao(W, fs)
        for c in ATRIBUTOS:
            assert abs(mao[c] - fx[c]) < 0.01 * max(abs(fx[c]), 1e-3), (nome, c, mao[c], fx[c])
        print(f"   {nome}: os {len(ATRIBUTOS)} atributos conferem")

    fig, axs = plt.subplots(2, 2, figsize=(12, 6.4), sharex="col", sharey="col")
    for (nome, W), fx, cor, linha in zip(pares, F, (AZUL, VERMELHO), axs):
        m = np.sqrt((W ** 2).sum(1))
        k = int(np.argmax(m))
        i0 = min(max(k - fs // 4, 0), len(m) - fs // 2)
        t = np.arange(fs // 2) / fs * 1000
        linha[0].plot(t, m[i0:i0 + fs // 2], color=cor, lw=0.9)
        linha[0].axhline(fx["rms"], color="black", ls="--", lw=1.2)
        linha[0].text(512, fx["rms"], "RMS", va="center", fontsize=9)
        linha[0].set_xlim(-10, 508)
        linha[0].plot(t[k - i0], m[k], "o", color="black", ms=5)
        linha[0].annotate("pico", (t[k - i0], m[k]), xytext=(8, -3), textcoords="offset points", fontsize=9)
        linha[0].set_title(f"{'Primeira' if nome == 'primeira' else 'Última'} janela: RMS {fx['rms']:.3f} g, "
                           f"fator de crista {fx['crest_factor']:.1f}, curtose {fx['kurtosis']:.1f}".replace(".", ","),
                           loc="left", fontsize=11)
        linha[0].set_ylabel("aceleração (g)")
        f, a = espectro(W[:, 2], fs)
        linha[1].plot(f, a * 1000, color=cor, lw=0.8)
        linha[1].axvline(fx["spectral_centroid"], color="black", ls="--", lw=1.2)
        linha[1].set_title(f"Espectro no eixo z: centróide em {fx['spectral_centroid']:.0f} Hz", loc="left", fontsize=11)
        linha[1].set_ylabel("amplitude (mg)")
    axs[1, 0].set_xlabel("tempo (ms), 0,5 s em volta do maior pico da janela")
    axs[1, 1].set_xlabel("frequência (Hz)")
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, "exemplo_3_atributos.png"), dpi=130)
    print("\nFigura gravada em exemplos/exemplo_3_atributos.png")


if __name__ == "__main__":
    main()
