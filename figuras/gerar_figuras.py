"""
Figuras do texto feitas com sinal das bases publicas:
    amostra_cwru     0,1 s do sinal saudavel e de cada tipo de defeito de rolamento
    indicadores      RMS, curtose e fator de crista, saudavel x defeito (CWRU)
    espectro_rotor   tempo e espectro: saudavel, desbalanceamento e folga (Mendeley)
    if_mahalanobis   Isolation Forest e Mahalanobis com dois atributos (Mendeley)

Uso: python figuras/gerar_figuras.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, kurtosis

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(AQUI, "..", "src"), os.path.join(AQUI, "..", "validacao")]
from avaliacao import mahalanobis_d2, treinar_mahalanobis
from cwru_diagnostico import PASTA as PASTA_CWRU, carregar_sinal
from diagnose_faults import agregar_baseline
from machine_profile import PERFIL_CWRU, PERFIL_MENDELEY_ROTOR
from mendeley_deteccao import dividir_saudaveis
from mendeley_diagnostico import carregar_classe, carregar_teste, extrair

AZUL, VERMELHO, CINZA = "#1f4e79", "#c0392b", "#8c8c8c"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def salvar(fig, nome):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(AQUI, f"{nome}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("gerada:", nome)


def cwru(condicao):
    x = carregar_sinal(os.path.join(PASTA_CWRU, f"{condicao}_0.mat"))
    return x - x.mean()


def amostra_cwru():
    casos = [("Normal", "Rolamento saudável", AZUL), ("OR0076", "Defeito na pista externa", VERMELHO),
             ("IR007", "Defeito na pista interna", VERMELHO), ("B007", "Defeito na esfera", VERMELHO)]
    n = int(0.1 * PERFIL_CWRU.fs)
    fig, axs = plt.subplots(4, 1, figsize=(11, 7.2), sharex=True, sharey=True)
    for ax, (cond, rotulo, cor) in zip(axs, casos):
        ax.plot(np.arange(n) / PERFIL_CWRU.fs * 1000, cwru(cond)[:n], color=cor, lw=0.8)
        ax.set_title(rotulo, loc="left", color=cor, fontsize=12)
        ax.set_ylabel("g")
        ax.set_ylim(-3.7, 3.7)
    axs[-1].set_xlabel("tempo (ms); 0,1 s de sinal = 1.200 leituras")
    salvar(fig, "amostra_cwru")


def indicadores():
    casos = [("Normal", "Rolamento saudável", AZUL), ("OR0076", "Defeito na pista externa", VERMELHO)]
    n = int(0.1 * PERFIL_CWRU.fs)
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (cond, rotulo, cor) in zip(axs, casos):
        x = cwru(cond)
        s = x[:PERFIL_CWRU.fs] - x[:PERFIL_CWRU.fs].mean()      # indicadores sobre 1 s de sinal
        rms = float(np.sqrt(np.mean(s ** 2)))
        ax.plot(np.arange(n) / PERFIL_CWRU.fs * 1000, x[:n], color=cor, lw=0.9)
        for y in (rms, -rms):
            ax.axhline(y, color="k", ls="--", lw=1.2)
        ax.set_ylim(-2.4, 2.4)
        ax.set_ylabel("aceleração (g)")
        ax.set_title(rotulo, loc="left", color=cor, weight="bold")
        texto = (f"RMS = {rms:.2f} g   curtose = {kurtosis(s, fisher=False):.1f}   "
                 f"fator de crista = {np.max(np.abs(s)) / rms:.1f}").replace(".", ",")
        ax.text(0.99, 0.95, texto, transform=ax.transAxes, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CINZA))
    axs[-1].set_xlabel("tempo (ms)")
    salvar(fig, "indicadores")


def espectro_rotor():
    fs = PERFIL_MENDELEY_ROTOR.fs

    def espectro(x):
        w = np.hamming(len(x))
        return np.abs(np.fft.rfft((x - x.mean()) * w)) * 2 / w.sum()

    casos = [(1, "Saudável", AZUL), (4, "Desbalanceamento", VERMELHO), (5, "Folga mecânica", VERMELHO)]
    dados = []
    for teste, _, _ in casos:
        janelas = carregar_teste(teste, 20)
        dados.append((janelas[0], np.mean([espectro(j) for j in janelas], axis=0)))
    f = np.fft.rfftfreq(len(dados[0][0]), 1 / fs)
    perto = np.abs(f - PERFIL_MENDELEY_ROTOR.f_rot_nominal) < 4
    f1x = f[perto][np.argmax(dados[0][1][perto])]
    topo = max(m[f < 160].max() for _, m in dados) * 1.18
    fig, axs = plt.subplots(3, 2, figsize=(12, 7.6), gridspec_kw={"width_ratios": [1, 1.5]})
    n = int(0.25 * fs)
    for (_, rotulo, cor), (x, mag), (a, b) in zip(casos, dados, axs):
        a.plot(np.arange(n) / fs * 1000, x[:n], color=cor, lw=0.8)
        a.set_title(rotulo, loc="left", color=cor, weight="bold")
        a.set_ylabel("g")
        b.plot(f[f < 160], mag[f < 160], color=cor, lw=1.4)
        for k in range(1, 7):
            b.axvline(k * f1x, color=CINZA, lw=0.9, ls=":", zorder=0)
            b.text(k * f1x, topo * 0.98, f"{k}X", ha="center", va="top", color=CINZA)
        b.set_ylim(0, topo)
        b.set_ylabel("amplitude (g)")
    axs[-1][0].set_xlabel("tempo (ms)")
    axs[-1][1].set_xlabel("frequência (Hz)")
    salvar(fig, "espectro_rotor")


def _isolar(pts, alvo, rng, caixa):
    """
    Uma arvore do Isolation Forest, seguida so no ramo do alvo: eixo e posicao
    de cada corte sao sorteados ate o alvo ficar sozinho. Devolve os cortes.
    """
    caixa = [list(lados) for lados in caixa]
    cortes = []
    while len(pts) > 1 and len(cortes) < 40:
        eixo = rng.integers(2)
        pos = rng.uniform(pts[:, eixo].min(), pts[:, eixo].max())
        cortes.append((eixo, pos, tuple(caixa[1 - eixo])))
        abaixo = alvo[eixo] < pos
        pts = pts[(pts[:, eixo] < pos) == abaixo]
        caixa[eixo][1 if abaixo else 0] = pos
    return cortes


def if_mahalanobis():
    """Dois atributos: energia em 1X e energia total, em vezes o normal. O modelo so ve janelas saudaveis."""
    referencia, treino, _ = dividir_saudaveis()
    normal = agregar_baseline([extrair(j) for j in referencia])

    def pontos(janelas):
        inds = [extrair(j) for j in janelas]
        return np.log10([[i["banda_1x_radial"] / normal["banda_1x_radial"], i["rms"] / normal["rms"]] for i in inds])

    base = pontos(treino)
    estranho = np.median(pontos(carregar_classe("desbalanceamento")), axis=0)
    tipico = base[np.argmin(((base - base.mean(axis=0)) ** 2).sum(axis=1))]
    limites = (np.log10([0.3, 60]), np.log10([0.45, 6]))

    def cortes_tipicos(p):
        pts = base if (base == p).all(axis=1).any() else np.vstack([base, p])
        arvores = sorted((_isolar(pts, p, np.random.default_rng(s), limites) for s in range(200)), key=len)
        return arvores[len(arvores) // 2]

    fig, (ai, am) = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax in (ai, am):
        ax.scatter(*base.T, s=20, color=AZUL, alpha=0.7, edgecolors="none")
        ax.scatter(*estranho, s=150, color=VERMELHO, marker="^", zorder=5)
        ax.set_xticks(np.log10([0.5, 1, 2, 5, 10, 20, 40]), ["0,5×", "1×", "2×", "5×", "10×", "20×", "40×"])
        ax.set_yticks(np.log10([0.5, 1, 2, 4]), ["0,5×", "1×", "2×", "4×"])
        ax.set(xlim=limites[0], ylim=limites[1], xlabel="vibração na rotação (× o normal)")
    ai.set_ylabel("vibração total (× o normal)")

    for p, cor, nome, (x, y) in ((tipico, "#5b9bd5", "saudável", (0.12, -0.28)),
                                 (estranho, VERMELHO, "desbalanceado", (estranho[0], estranho[1] + 0.2))):
        cortes = cortes_tipicos(p)
        for eixo, pos, lados in cortes:
            ai.plot(*(([pos, pos], lados) if eixo == 0 else (lados, [pos, pos])), color=cor, lw=1.2)
        ai.text(x, y, f"{nome}: {len(cortes)} divisões", ha="center", color=cor, weight="bold",
                bbox=dict(fc="white", ec="none", pad=1))
    ai.set_title("Isolation Forest: quantas divisões isolam o trecho?")

    mu, Sigma_inv = treinar_mahalanobis(base, reg_eps=0)
    limite = chi2.ppf(0.95, 2)
    theta = np.linspace(0, 2 * np.pi, 200)
    elipse = mu + np.sqrt(limite) * np.column_stack([np.cos(theta), np.sin(theta)]) @ np.linalg.cholesky(
        np.linalg.inv(Sigma_inv)).T
    am.plot(*elipse.T, color="#2e7d32", ls="--", lw=2)
    am.annotate("", xy=estranho, xytext=mu, arrowprops=dict(arrowstyle="->", color=VERMELHO, lw=2))
    d = float(np.sqrt(mahalanobis_d2(estranho[None], mu, Sigma_inv)[0]))
    meio = (mu + estranho) / 2
    am.text(meio[0], meio[1] + 0.3, f"distância {d:.1f}\n(limite {np.sqrt(limite):.1f})".replace(".", ","),
            ha="center", color=VERMELHO, weight="bold")
    am.set_title("Mahalanobis: a que distância do centro do normal?")
    salvar(fig, "if_mahalanobis")


if __name__ == "__main__":
    amostra_cwru()
    indicadores()
    espectro_rotor()
    if_mahalanobis()
