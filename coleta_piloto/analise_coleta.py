"""
Coleta piloto de 14/11/2026 nos oito motores do ROPK: do sinal bruto aos numeros
e figuras citados no texto.

Um unico sensor (ADXL345) foi levado de motor em motor. Pastas "Motor 1" a
"Motor 4" = elevacao (el1 a el4); "Motor A1" a "Motor A4" = azimute (az1 a az4).
O primeiro arquivo de cada pasta e o ponto do motor, o unico usado pelo metodo.
Cada captura tem um trecho parado e dois movimentos de 30 graus a 0,4 grau/s: a
elevacao sobe e desce; o azimute vai para a direita e volta.

Gera em figuras/:
    coleta_pares          RMS por motor e sentido
    coleta_espectro       espectro de cada motor, com o engrenamento calculado
    coleta_rms_janelas    RMS de cada janela de 10 s
    coleta_zscore         Z-score sobre o nivel e sobre a mudanca de cada motor
    coleta_painel_z       mudanca de cada motor na ultima janela da descida
    coleta_if_mahalanobis Isolation Forest e Mahalanobis treinados com a propria coleta
    coleta_envelope       espectro de envelope
e numeros_coleta.json.

Os dados brutos estao em dados/ (ver README.md desta pasta).

Uso: python coleta_piloto/analise_coleta.py
"""

import glob
import json
import lzma
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

_AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_AQUI, "..", "src"))

from diagnose_faults import envelope_spectrum, kurtogram_best_band  # noqa: E402
from machine_profile import frequencias_trem_ropk  # noqa: E402
from vibration_features import extract_features  # noqa: E402
from zscore_motores import aplicar_zscore_intermotores  # noqa: E402

DADOS = os.path.join(_AQUI, "dados")
OUT = os.path.join(_AQUI, "figuras")
NUMEROS = os.path.join(_AQUI, "numeros_coleta.json")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})
COR = "#1f4e79"
COR_FALHA = "#c0392b"
CINZA = "#8c8c8c"
COR_MOTOR = {"1": "#1f77b4", "2": "#ff7f0e", "3": "#2ca02c", "4": "#17375e"}

PASTAS = {"Motor 1": "el1", "Motor 2": "el2", "Motor 3": "el3", "Motor 4": "el4",
          "Motor A1": "az1", "Motor A2": "az2", "Motor A3": "az3", "Motor A4": "az4"}
PARES_ALTOS = {"el1", "el3", "az2", "az3"}          # par que vibra mais (resultado, conferido abaixo)
SENTIDOS = {"elevacao": ("sobe", "desce"), "azimute": ("direita", "esquerda")}
NOME_SENTIDO = {"sobe": "Elevação, subida", "desce": "Elevação, descida",
                "direita": "Azimute, para a direita", "esquerda": "Azimute, para a esquerda"}
VEL_ANTENA = 0.4                                    # graus/s, manobra da coleta
JAN10, JAN2 = 10.0, 2.0
ATRIBUTOS = ["rms", "kurtosis", "crest_factor", "spectral_centroid", "rms_x", "rms_y", "rms_z"]
SEMENTE = 42


# ---------------------------------------------------------------------------
# Leitura e segmentacao
# ---------------------------------------------------------------------------
def carregar_ponto_motor(base, pasta):
    """Arquivo do ponto do motor: so o trecho continuo final (o inicio e do intervalo anterior)."""
    sub = os.path.join(base, pasta, "Segunda Coleta") if pasta == "Motor 1" else os.path.join(base, pasta)
    arq = sorted(glob.glob(os.path.join(sub, "adxl_motor01_2026*.csv.xz")))[0]
    df = pd.read_csv(arq, sep=";", decimal=",", encoding="utf-8-sig")
    a = df["amostra"].to_numpy()
    idx = np.split(np.arange(len(a)), np.where(np.diff(a) != 1)[0] + 1)[-1]
    t = df["t_s"].to_numpy()[idx]
    fs = (len(idx) - 1) / (t[-1] - t[0])
    return df[["x_g", "y_g", "z_g"]].to_numpy()[idx], fs


def trechos(X, fs):
    """Trechos parados e em movimento pelo RMS em blocos de 0,5 s (descarta 1 s em cada borda)."""
    n = int(round(fs / 2))
    nb = len(X) // n
    B = X[:nb * n].reshape(nb, n, 3)
    rms = np.sqrt(((B - B.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
    on = rms > 0.045
    mov, par, i = [], [], 0
    while i < nb:
        j = i
        while j < nb and on[j] == on[i]:
            j += 1
        if on[i] and j - i >= 40:
            mov.append(((i + 2) * n, (j - 2) * n))
        if not on[i] and j - i >= 24:
            par.append(((i + 2) * n, (j - 2) * n))
        i = j
    return mov[:2], par


def janelas(S, fs, dur):
    """Janelas sem o sensor girando (gravidade estavel) e sem impacto de manuseio."""
    nw = int(round(dur * fs))
    g0 = S[:nw].mean(0)
    g0 /= np.linalg.norm(g0)
    out = []
    for w in range(len(S) // nw):
        W = S[w * nw:(w + 1) * nw]
        g = W.mean(0)
        g /= np.linalg.norm(g)
        if np.degrees(np.arccos(np.clip(g @ g0, -1, 1))) > 1.0:
            continue
        D = W - W.mean(0)
        if np.abs(D).max() > 15 * D.std(0).mean():
            continue
        out.append((w, D))
    return out


def ler_coleta(base):
    dados = {}
    for pasta, mid in PASTAS.items():
        X, fs = carregar_ponto_motor(base, pasta)
        mov, par = trechos(X, fs)
        grupo = "azimute" if mid.startswith("az") else "elevacao"
        dados[mid] = dict(X=X, fs=fs, grupo=grupo, par=par,
                          mov={SENTIDOS[grupo][k]: X[i0:i1] for k, (i0, i1) in enumerate(mov)})
    return dados


# ---------------------------------------------------------------------------
# Analises
# ---------------------------------------------------------------------------
def tabela_janelas(dados, dur):
    linhas = []
    for mid, d in dados.items():
        for s, S in d["mov"].items():
            for w, D in janelas(S, d["fs"], dur):
                f = extract_features(D[:, 0], D[:, 1], D[:, 2], fs=int(round(d["fs"])))
                linhas.append(dict(motor_id=mid, grupo=d["grupo"], sentido=s, janela=w, **f))
    return pd.DataFrame(linhas)


def zscores(F):
    """Z-score entre motores, sobre o nivel de RMS e sobre a mudanca de cada motor."""
    t0 = pd.Timestamp("2026-11-14")
    base = F.assign(estado=F.sentido, timestamp_iso=t0 + pd.to_timedelta(F.janela * 10, unit="s"))
    nivel = aplicar_zscore_intermotores(base)["zscore_rms"].to_numpy()
    ref = F.groupby(["motor_id", "sentido"]).rms.transform(
        lambda v: np.median(v.iloc[:3]) if len(v) >= 3 else np.nan)
    ok = ref.notna().to_numpy()
    mud = base[ok].assign(rms=(F.rms[ok] / ref[ok]).to_numpy())
    z_mud = np.full(len(F), np.nan)
    z_mud[ok] = aplicar_zscore_intermotores(mud)["zscore_rms"].to_numpy()
    out = F[["motor_id", "grupo", "sentido", "janela", "rms"]].copy()
    out["z_nivel"] = nivel
    out["mudanca"] = np.where(ok, F.rms / ref - 1, np.nan)
    out["z_mudanca"] = z_mud
    return out


def if_e_mahalanobis(F2):
    F2 = F2.copy()
    n = F2.groupby(["motor_id", "sentido"]).janela.transform("max") + 1
    F2["treino"] = F2.janela < n / 2
    # Isolation Forest por grupo e sentido, treino na 1a metade
    if_rows = []
    for (_, s), sub in F2.groupby(["grupo", "sentido"]):
        tr, te = sub[sub.treino], sub[~sub.treino]
        sc = StandardScaler().fit(tr[ATRIBUTOS])
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEMENTE)
        iso.fit(sc.transform(tr[ATRIBUTOS]))
        pred = iso.predict(sc.transform(te[ATRIBUTOS]))
        for m in sorted(te.motor_id.unique()):
            sel = (te.motor_id == m).to_numpy()
            if_rows.append(dict(motor=m, sentido=s, n=int(sel.sum()), marcadas=int((pred[sel] == -1).sum())))
    # Mahalanobis por motor e sentido; limiar critico chi2 99%
    lim = chi2.ppf(0.99, len(ATRIBUTOS))
    mat = []
    for (_, s), sub in F2.groupby(["grupo", "sentido"]):
        for ref in sorted(sub.motor_id.unique()):
            tr = sub[(sub.motor_id == ref) & sub.treino][ATRIBUTOS].to_numpy(float)
            if len(tr) < len(ATRIBUTOS) + 3:
                continue
            mu = tr.mean(0)
            si = np.linalg.pinv(np.cov(tr, rowvar=False) + 1e-6 * np.eye(len(ATRIBUTOS)))
            for t in sorted(sub.motor_id.unique()):
                te = sub[(sub.motor_id == t) & (~sub.treino if t == ref else True)][ATRIBUTOS].to_numpy(float)
                d2 = np.einsum("ij,jk,ik->i", te - mu, si, te - mu)
                mat.append(dict(sentido=s, ref=ref, teste=t, n=len(te), pct_critico=float((d2 >= lim).mean() * 100)))
    return pd.DataFrame(if_rows), pd.DataFrame(mat)


def espectros(dados, nper, movimento=0):
    """Espectro de cada motor no primeiro (0) ou no segundo (1) movimento da captura."""
    out = {}
    for mid, d in dados.items():
        s = SENTIDOS[d["grupo"]][movimento]
        D = signal.detrend(d["mov"][s], axis=0)
        f, p = signal.welch(D, fs=d["fs"], nperseg=nper, axis=0)
        out[mid] = (f, p.sum(1))
    return out


def distancia_espectral(dados):
    """Diferenca RMS (dB) entre espectros de janelas de 10 s: mesmo motor x motor mais parecido."""
    esp = {}
    grade = np.arange(4.0, 388.0, 4.0)        # mesma grade de frequencias para todos (a taxa varia por arquivo)
    for mid, d in dados.items():
        for s, S in d["mov"].items():
            for w, D in janelas(S, d["fs"], JAN10):
                f, p = signal.welch(D, fs=d["fs"], nperseg=196, axis=0)
                esp[(mid, s, w)] = np.interp(grade, f, 10 * np.log10(p.sum(1)))
    dist = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
    res = []
    for mid in PASTAS.values():
        dentro, entre = [], {}
        for (m, s, w), v in esp.items():
            if m != mid:
                continue
            for (m2, s2, w2), v2 in esp.items():
                if s2 != s:
                    continue
                if m2 == mid and w2 > w:
                    dentro.append(dist(v, v2))
                elif m2 != mid and m2[:2] == mid[:2]:
                    entre.setdefault(m2, []).append(dist(v, v2))
        res.append(dict(motor=mid, dentro_db=float(np.mean(dentro)),
                        outro_mais_parecido_db=float(min(np.mean(v) for v in entre.values()))))
    return pd.DataFrame(res)


def envelopes(dados):
    out = {}
    for mid, d in dados.items():
        if mid == "el4":                 # sensor deslizou no 1o movimento
            continue
        D = signal.detrend(d["mov"][SENTIDOS[d["grupo"]][0]], axis=0)
        ax = int(np.argmax(D.std(0)))
        banda, _ = kurtogram_best_band(D[:, ax], d["fs"], band_width=40.0, f_min=20.0, f_max=380.0)
        f, m = envelope_spectrum(D[:, ax], d["fs"], banda)
        out[mid] = (f, m, banda)
    return out


def destaque_no_envelope(f, m, alvo, larg=0.15, f_min=1.5, f_max=22.0):
    """
    O pico em torno de "alvo" se destaca no espectro de envelope? Devolve a parte (%) das
    outras faixas de mesma largura cujo maior valor e menor que o dele, sem contar as faixas
    vizinhas dos multiplos do alvo. Perto de 100: o pico nao e acaso.
    """
    maior = lambda c: m[(f > c - larg) & (f < c + larg)].max()
    outras = [maior(c) for c in np.arange(f_min, f_max, larg) if min(abs(c - k * alvo) for k in range(1, 8)) > 2 * larg]
    return float(np.mean(np.array(outras) < maior(alvo)) * 100)


def picos_engrenagem(esp, freqs):
    """
    Maior valor a ate 2,5 Hz de cada frequencia calculada, e quanto ele fica acima do fundo vizinho.
    Sempre existe um maior valor na faixa: so ha pico de fato quando db_acima_fundo e alto (3 dB ou mais).
    """
    alvos = {"engrenamento-1X": freqs["engrenamento_entrada"] - freqs["motor_1x"],
             "engrenamento": freqs["engrenamento_entrada"],
             "engrenamento+1X": freqs["engrenamento_entrada"] + freqs["motor_1x"]}
    res = []
    for mid, (f, p) in esp.items():
        base = signal.medfilt(p, 61)
        for nome, fa in alvos.items():
            w = (f > fa - 2.5) & (f < fa + 2.5)
            k = int(np.argmax(p[w]))
            res.append(dict(motor=mid, alvo=nome, f_hz=float(f[w][k]),
                            db_acima_fundo=float(10 * np.log10(p[w][k] / base[w][k]))))
    return pd.DataFrame(res)


def inventario(base):
    """Minutos e leituras de todos os arquivos da coleta, por tipo de captura."""
    linhas = []
    for arq in sorted(glob.glob(os.path.join(base, "**", "adxl_motor01_2026*.csv.xz"), recursive=True)):
        rel = os.path.relpath(arq, base).replace("\\", "/")
        pasta = rel.split("/")[0]
        df = pd.read_csv(arq, sep=";", decimal=",", encoding="utf-8-sig", usecols=["t_s", "amostra", "x_g", "y_g", "z_g"])
        a = df["amostra"].to_numpy()
        idx = np.split(np.arange(len(a)), np.where(np.diff(a) != 1)[0] + 1)[-1]
        t = df["t_s"].to_numpy()
        fs = (len(idx) - 1) / (t[idx[-1]] - t[idx[0]])
        X = df[["x_g", "y_g", "z_g"]].to_numpy()[idx]
        n = int(round(fs / 2))
        B = X[:len(X) // n * n].reshape(-1, n, 3)
        rms = np.sqrt(((B - B.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
        if pasta.startswith("Engrenagem"):
            tipo = "engrenagens"
        elif pasta == "Motor 1" and "Segunda" not in rel:
            tipo = "motor1_primeira_rodada"
        else:
            irmaos = sorted(glob.glob(os.path.join(os.path.dirname(arq), "adxl_motor01_2026*.csv.xz")))
            tipo = "ponto_motor" if arq == irmaos[0] else "outros_pontos"
        linhas.append(dict(tipo=tipo, arquivo=rel, mb=len(lzma.open(arq).read()) / 1e6,
                           total_s=len(df) / fs, util_s=len(idx) / fs, leituras_uteis=len(idx),
                           girando_s=float((rms > 0.045).sum() * n / fs), parado_s=float((rms < 0.03).sum() * n / fs),
                           saltos_dentro=int((np.diff(a[idx]) != 1).sum())))
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def salvar(fig, nome):
    fig.savefig(os.path.join(OUT, nome + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, nome + ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def fig_pares(F10):
    med = F10.groupby(["motor_id", "sentido"]).rms.mean().mul(1000)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, (g, ss) in zip(axes, SENTIDOS.items()):
        ms = [m for m in PASTAS.values() if (m.startswith("el") if g == "elevacao" else m.startswith("az"))]
        x = np.arange(len(ms))
        for k, s in enumerate(ss):
            v = [med.get((m, s), np.nan) for m in ms]
            b = ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=COR if k == 0 else "#e07b39",
                       label=NOME_SENTIDO[s].split(", ")[1])
            for xi, vi in zip(x + (k - 0.5) * 0.38, v):
                ax.text(xi, vi + 6, f"{vi:.0f}", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}\n({'par alto' if m in PARES_ALTOS else 'par baixo'})" for m in ms])
        ax.set_title("Elevação" if g == "elevacao" else "Azimute")
        ax.axhline(16, color=CINZA, ls="--", lw=1)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("RMS no ponto do motor (mg)")
    axes[0].text(-0.45, 26, "ruído do sensor parado", fontsize=8, color=CINZA,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
    salvar(fig, "coleta_pares")


def fig_espectro(esp, freqs):
    """Espectro dos oito motores, com as tres frequencias calculadas marcadas e explicadas na propria figura."""
    fe, f1 = freqs["engrenamento_entrada"], freqs["motor_1x"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, g, topo in zip(axes, ["el", "az"], [205, 47]):
        for mid, (f, p) in esp.items():
            if mid.startswith(g):
                ax.plot(f, np.sqrt(p) * 1000, lw=1.2, color=COR_MOTOR[mid[-1]], label=mid)
        ax.axvline(fe, color=COR_FALHA, ls="--", lw=1.2, zorder=0)
        for k in (-1, 1):
            ax.axvline(fe + k * f1, color=CINZA, ls="--", lw=1.2, zorder=0)
        ax.set_ylim(0, topo)
        ax.set_ylabel("vibração (mg/$\\sqrt{\\mathrm{Hz}}$)")
        ax.set_title("Elevação, subida" if g == "el" else "Azimute, para a direita", loc="left", weight="bold")
        ax.legend(frameon=False, ncol=2, loc="upper left")

    def amp(mid, alvo):
        f, p = esp[mid]
        w = (f > alvo - 2.5) & (f < alvo + 2.5)
        k = int(np.argmax(p[w]))
        return float(f[w][k]), float(np.sqrt(p[w][k]) * 1000)

    def circulo(ax, x, y, cor, alt):
        ax.add_patch(matplotlib.patches.Ellipse((x, y), 11, alt, fill=False, ec=cor, lw=2, zorder=6))

    a, b = axes
    seta = dict(arrowstyle="->", lw=1.4)
    x, y = amp("el1", fe)
    circulo(a, x, y, COR_FALHA, 26)
    a.annotate(f"1. Encontro dos dentes\ncalculado: {fe:.0f} Hz; medido: {x:.0f} Hz", xy=(x + 5, y + 6), xytext=(236, 88), fontsize=11,
               color=COR_FALHA, weight="bold", arrowprops=dict(color=COR_FALHA, **seta))
    for k, (tx, ty) in ((-1, (92, 118)), (1, (236, 62))):
        x, y = amp("el1", fe + k * f1)
        circulo(a, x, y, "#444444", 26)
        texto = "2. Pico lateral\numa volta do motor antes" if k < 0 else "2. Pico lateral, uma volta do motor depois"
        a.annotate(texto, xy=(x + 5.5 * k, y), xytext=(tx, ty), fontsize=11, color="#444444",
                   arrowprops=dict(color="#444444", **seta))
    for k in (-1, 1):
        a.annotate("", xy=(fe + k * f1, 176), xytext=(fe, 176), arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
        a.text(fe + k * f1 / 2, 181, f"{f1:.0f} Hz", ha="center", fontsize=10)
    a.text(236, 176, "20 Hz = uma volta do motor", fontsize=10, va="center")
    x, y = amp("az3", fe)
    circulo(b, x, y - 1.5, COR_FALHA, 9)
    b.annotate("1. Encontro dos dentes\nclaro em az2 e az3", xy=(x + 5, y), xytext=(236, 28), fontsize=11, color=COR_FALHA,
               weight="bold", arrowprops=dict(color=COR_FALHA, **seta))
    b.text(fe - f1 - 4, 30, "sem picos laterais claros", fontsize=11, color="#444444", ha="right")
    b.set_xlabel("Frequência (Hz)")
    b.set_xlim(2, 391)
    fig.tight_layout(h_pad=1.2)
    salvar(fig, "coleta_espectro")


def fig_rms_janelas(F10):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharey=True)
    for ax, s in zip(axes.flat, ["sobe", "desce", "direita", "esquerda"]):
        sub = F10[F10.sentido == s]
        for m, g in sub.groupby("motor_id"):
            ax.plot(g.janela + 1, g.rms * 1000, "o-", ms=4, lw=1.2, color=COR_MOTOR[m[-1]], label=m)
        ax.set_title(NOME_SENTIDO[s], loc="left")
        ax.set_ylim(0, 450)
    for ax in axes[1]:
        ax.set_xlabel("Janela de 10 s, na ordem da manobra")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMS (mg)")
    fig.tight_layout(h_pad=2.0)
    handles = [plt.Line2D([], [], color=COR_MOTOR[k], marker="o", ms=4, lw=1.2) for k in "1234"]
    fig.legend(handles, [f"el{k} / az{k}" for k in "1234"], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.05))
    salvar(fig, "coleta_rms_janelas")


def fig_zscore(Z):
    """Em cima, o Z-score sobre o RMS medido; embaixo, sobre a mudanca de cada motor, que e a forma do metodo."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.9), sharex=True, sharey="row")
    linhas = [("z_nivel", "(a) Compara o RMS medido", "mostra a divisão em pares, e não uma mudança", (-13, 11)),
              ("z_mudanca", "(b) Compara quanto cada motor mudou", "a forma usada no método: mostra quem mudou mais que os outros", (-6.4, 7.4))]
    for row, (campo, _, _, (lo, hi)) in enumerate(linhas):
        for col, s in enumerate(["sobe", "desce", "direita", "esquerda"]):
            ax, sub = axes[row, col], Z[Z.sentido == s]
            for a, b, cor in [(-2, 2, "#e8f3e8"), (2, 3, "#fdeccb"), (-3, -2, "#fdeccb"), (3, hi, "#f9dcd8"), (lo, -3, "#f9dcd8")]:
                ax.axhspan(a, b, color=cor, zorder=0, lw=0)
            for m, g in sub.groupby("motor_id"):
                g = g.dropna(subset=[campo])
                ax.plot(g.janela + 1, g[campo], "o-", ms=4, lw=1.4, color=COR_MOTOR[m[-1]])
            ax.set_ylim(lo, hi)
            ax.set_xlim(0.6, 7.4)
            ax.set_xticks(range(1, 8))
            ax.grid(False)
            ax.set_title(NOME_SENTIDO[s], fontsize=10.5, loc="left")
            if row == 1:
                ax.axvline(3.5, color=CINZA, lw=1, ls=":")
                ax.set_xlabel("Janela de 10 s")
        axes[row, 0].set_ylabel("Z-score")
        for y, nome in [(0, "normal"), (2.5, "alerta"), ((3 + hi) / 2, "crítico"), (-2.5, "alerta"), ((lo - 3) / 2, "crítico")]:
            axes[row, 3].text(1.02, y, nome, transform=axes[row, 3].get_yaxis_transform(), fontsize=9.5, va="center",
                              color="#444444")
    nota = dict(fontsize=10, weight="bold", color=COR_FALHA)
    axes[0, 0].text(7.2, 8.4, "el1 e el3: par\nque vibra mais", ha="right", va="center", fontsize=10, weight="bold")
    axes[0, 0].text(7.2, -6.6, "el2 e el4: par\nque vibra menos", ha="right", va="center", fontsize=10, weight="bold")
    axes[1, 0].text(2.05, -5.9, "referência", ha="center", fontsize=9.5, color="#444444")
    for m, s, txt, pos in [("el3", "desce", "el3 mudou mais\nque os outros", (0.9, 5.6)),
                           ("az3", "direita", "az3 vibrou um\npouco menos (7%)", (0.9, 5.6))]:
        g = Z[(Z.sentido == s) & (Z.motor_id == m)].dropna(subset=["z_mudanca"])
        alvo = g.iloc[-1] if m == "el3" else g[g.janela == 4].iloc[0]
        ax = axes[1, 1 if m == "el3" else 2]
        ax.add_patch(matplotlib.patches.Ellipse((alvo.janela + 1 - (0.5 if m == "el3" else 0), alvo.z_mudanca - (0.5 if m == "el3" else 0)),
                                                1.9 if m == "el3" else 0.9, 2.4 if m == "el3" else 1.2, fill=False, ec=COR_FALHA, lw=2, zorder=6))
        ax.text(*pos, txt, va="center", **nota)
    handles = [plt.Line2D([], [], color=COR_MOTOR[k], marker="o", ms=4, lw=1.4) for k in "1234"]
    fig.tight_layout(h_pad=4.0, rect=(0, 0, 1, 0.91))
    for row, (_, tit, sub_, _) in enumerate(linhas):
        caixa = axes[row, 0].get_position()
        fig.text(caixa.x0, caixa.y1 + 0.043, tit, fontsize=12.5, weight="bold")
        fig.text(caixa.x0 + (0.235 if row == 0 else 0.335), caixa.y1 + 0.043, sub_, fontsize=11, color="#444444")
    fig.legend(handles, [f"motor {k} (el{k} ou az{k})" for k in "1234"], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.01))
    salvar(fig, "coleta_zscore")


def fig_painel_z(Z):
    """Painel do Z-score para a figura das tres comparacoes: el desce, ultima janela, mudanca de cada motor."""
    sub = Z[(Z.sentido == "desce") & (Z.janela == Z[Z.sentido == "desce"].janela.max())].set_index("motor_id").sort_index()
    mud = sub.mudanca * 100
    ref = float(mud.drop("el3").median())
    fig, ax = plt.subplots(figsize=(5.9, 5.4))
    ax.bar(range(len(mud)), mud.values, width=0.6, color=[COR_FALHA if m == "el3" else COR for m in mud.index])
    ax.axhline(ref, color="black", lw=2, ls="--")
    ax.axhline(0, color=CINZA, lw=1)
    ax.text(-0.45, ref + 1.2, "os outros três", fontsize=15)
    z = float(sub.loc["el3", "z_mudanca"])
    ax.text(2, mud["el3"] + 1.0, f"Z = {z:.1f}".replace(".", ","), ha="center", fontsize=17, color=COR_FALHA,
            weight="bold")
    ax.set_xticks(range(len(mud)))
    ax.set_xticklabels(mud.index, fontsize=14)
    ax.set_ylim(min(-6, mud.min() - 3), mud.max() * 1.3)
    ax.set_ylabel("mudança em relação ao próprio motor (%)", fontsize=13)
    ax.set_title("Z-score entre motores: este motor\nmudou mais que os outros?", fontsize=18)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    salvar(fig, "coleta_painel_z")


def fig_if_mahalanobis(IFR, MAT):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    IFR = IFR[IFR.n >= 5].copy()          # el4 subindo: 1 janela so (sensor deslizou)
    IFR["pct"] = IFR.marcadas / IFR.n * 100
    ordem = ["sobe", "desce", "direita", "esquerda"]
    IFR["o"] = IFR.sentido.map(ordem.index)
    IFR = IFR.sort_values(["o", "motor"]).reset_index(drop=True)
    x = np.arange(len(IFR)) + IFR.o * 0.8
    cores = [COR_FALHA if (r.motor == "el3" and r.sentido == "desce") else CINZA for r in IFR.itertuples()]
    a.bar(x, IFR.pct, 0.7, color=cores)
    a.axhline(5, color=COR, ls="--", lw=1)
    a.text(x.max() + 0.5, 6, "5% esperado", color=COR, fontsize=9, ha="right")
    a.set_xticks(x)
    a.set_xticklabels(IFR.motor, fontsize=9, rotation=90)
    for s in ordem:
        xs = x[IFR.sentido == s]
        if len(xs):
            a.text(xs.mean(), -16, s, ha="center", fontsize=10)
    a.set_ylim(0, 80)
    a.set_ylabel("Janelas de teste marcadas (%)")
    a.set_title("(a) Isolation Forest, treino na 1ª metade", loc="left")
    sub = MAT[MAT.sentido == "desce"]
    ms = sorted(sub.ref.unique())
    M = sub.pivot(index="ref", columns="teste", values="pct_critico").loc[ms, ms].to_numpy()
    im = b.imshow(M, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(ms)):
        for j in range(len(ms)):
            b.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=10,
                   color="white" if M[i, j] > 60 else "black", fontweight="bold" if i == j else None)
    b.set_xticks(range(len(ms)))
    b.set_xticklabels(ms)
    b.set_yticks(range(len(ms)))
    b.set_yticklabels([f"ref. {m}" for m in ms])
    b.set_xlabel("Motor testado")
    b.grid(False)
    b.set_title("(b) Mahalanobis, elevação descendo:\n% acima do limiar crítico", loc="left")
    salvar(fig, "coleta_if_mahalanobis")


def fig_envelope(env, freqs):
    f0 = freqs["coroa_entrada"]
    fig, ax = plt.subplots(figsize=(11, 6.0))
    ms = list(env)
    for i, mid in enumerate(ms):
        f, m, _ = env[mid]
        sel = (f >= 1) & (f <= 22)
        y = m[sel] / m[sel].max()
        off = (len(ms) - 1 - i) * 1.15
        ax.plot(f[sel], y + off, color=COR, lw=0.9)
        ax.text(0.7, off + 0.1, mid, ha="right", fontsize=10, fontweight="bold")
    for k in range(1, 7):
        ax.axvline(k * f0, color=COR_FALHA, ls="--", lw=0.9)
        ax.text(k * f0, len(ms) * 1.15 + 0.05, f"{k * f0:.1f}".replace(".", ","), ha="center", fontsize=9,
                color=COR_FALHA, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks([])
    ax.set_xlim(-0.6, 22)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Frequência de modulação (Hz)")
    ax.grid(False)
    salvar(fig, "coleta_envelope")


# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)

    dados = ler_coleta(DADOS)
    freqs = frequencias_trem_ropk(VEL_ANTENA)
    F10 = tabela_janelas(dados, JAN10)
    F2 = tabela_janelas(dados, JAN2)
    Z = zscores(F10)
    IFR, MAT = if_e_mahalanobis(F2)
    esp = espectros(dados, 4096)
    env = envelopes(dados)
    dist = distancia_espectral(dados)
    eng = picos_engrenagem(esp, freqs)
    eng2 = picos_engrenagem(espectros(dados, 4096, movimento=1), freqs)

    # pares: razao media do par alto / par baixo por sentido
    med = F10.groupby(["motor_id", "sentido"]).rms.mean()
    razoes = {}
    for g, ss in SENTIDOS.items():
        for s in ss:
            alto = np.mean([med[(m, s)] for m in PARES_ALTOS if (m, s) in med and m.startswith(g[:2] if g == "elevacao" else "az")])
            baixo = np.mean([med[(m, s)] for m in PASTAS.values()
                             if (m, s) in med and m not in PARES_ALTOS and (m.startswith("el") if g == "elevacao" else m.startswith("az"))])
            razoes[s] = float(alto / baixo)
    cv = F10.groupby(["motor_id", "sentido"]).rms.agg(lambda v: v.std() / v.mean())
    sigma_mud = Z.dropna(subset=["mudanca"])
    ds = []
    for _, sub in sigma_mud.groupby(["sentido", "janela"]):
        v = sub.set_index("motor_id").mudanca
        ds += [v[m] - np.median(v.drop(m)) for m in v.index]
    ds = np.array(ds)
    sig = 1.4826 * np.median(np.abs(ds - np.median(ds)))
    picos_env = {}
    for mid, (f, m, banda) in env.items():
        w, faixa = (f > 3.0) & (f < 3.8), (f > 1.5) & (f < 22)
        picos_env[mid] = dict(pico_3_4_hz=float(f[w][np.argmax(m[w])]), banda_kurtograma_hz=list(map(float, banda)),
                              destaque_3_4_hz_pct=round(destaque_no_envelope(f, m, freqs["coroa_entrada"]), 1),
                              maior_pico_hz=round(float(f[faixa][np.argmax(m[faixa])]), 2))

    # ruido com o motor parado (RMS em blocos de 0,5 s dos trechos parados)
    ruido = {}
    for mid, d in dados.items():
        n = int(round(d["fs"] / 2))
        blocos = [d["X"][i:i + n] for i0, i1 in d["par"] for i in range(i0, i1 - n, n)]
        if blocos:
            ruido[mid] = round(float(np.median([np.sqrt(((b - b.mean(0)) ** 2).sum(1).mean()) for b in blocos])) * 1000, 1)
    # razao dentro do par, janela a janela, contra a mediana das janelas 1 a 3
    razao_par = {}
    for a_, b_ in [("el1", "el3"), ("el2", "el4"), ("az2", "az3"), ("az1", "az4")]:
        for s in F10[F10.motor_id == a_].sentido.unique():
            A = F10[(F10.motor_id == a_) & (F10.sentido == s)].set_index("janela").rms
            B = F10[(F10.motor_id == b_) & (F10.sentido == s)].set_index("janela").rms
            r = (A / B).dropna()
            if len(r) >= 4:
                razao_par[f"{a_}/{b_}|{s}"] = round(float((r / np.median(r.iloc[:3]) - 1).abs().max()), 3)

    inv = inventario(DADOS)
    resumo_inv = inv.groupby("tipo").agg(arquivos=("arquivo", "size"), mb=("mb", "sum"),
                                         total_min=("total_s", lambda v: v.sum() / 60),
                                         util_min=("util_s", lambda v: v.sum() / 60),
                                         girando_min=("girando_s", lambda v: v.sum() / 60),
                                         parado_min=("parado_s", lambda v: v.sum() / 60),
                                         leituras_uteis=("leituras_uteis", "sum")).round(1)

    numeros = {
        "inventario_por_tipo": resumo_inv.reset_index().to_dict("records"),
        "inventario_total": {"arquivos": int(len(inv)), "mb": round(float(inv.mb.sum()), 1),
                             "total_min": round(float(inv.total_s.sum() / 60), 1),
                             "util_min": round(float(inv.util_s.sum() / 60), 1),
                             "girando_min": round(float(inv.girando_s.sum() / 60), 1),
                             "parado_min": round(float(inv.parado_s.sum() / 60), 1),
                             "leituras_uteis": int(inv.leituras_uteis.sum()),
                             "saltos_dentro_das_capturas": int(inv.saltos_dentro.sum())},
        "velocidade_antena_graus_s": VEL_ANTENA,
        "ruido_parado_mg": ruido,
        "razao_par_variacao_max_abs": razao_par,
        "rms_movimento_mg_min_max": [round(float(F10.rms.min() * 1000), 1), round(float(F10.rms.max() * 1000), 1)],
        "frequencias_trem_hz": freqs,
        "fs_medida_hz": {m: round(d["fs"], 1) for m, d in dados.items()},
        "janelas_10s_movimento": int(len(F10)),
        "janelas_2s_movimento": int(len(F2)),
        "rms_medio_mg": {f"{m}|{s}": round(v * 1000, 1) for (m, s), v in med.items()},
        "razao_par_alto_baixo": {k: round(v, 2) for k, v in razoes.items()},
        "cv_rms_janelas": {"mediana": round(float(cv.median()), 4), "max": round(float(cv.max()), 4)},
        "z_nivel_alarmes": {"janelas": int((Z.z_nivel.abs() >= 2).sum()), "total": int(len(Z))},
        "z_mudanca_alarmes": {"janelas": int((Z.z_mudanca.abs() >= 2).sum()), "total": int(Z.z_mudanca.notna().sum())},
        "z_mudanca_criticos": Z[Z.z_mudanca.abs() >= 3][["motor_id", "sentido", "janela", "mudanca", "z_mudanca"]]
        .round(3).to_dict("records"),
        "z_nivel_max_abs_por_sentido_motor": {f"{s}|{m}": round(float(g.z_nivel.abs().max()), 2)
                                              for (s, m), g in Z.groupby(["sentido", "motor_id"])},
        "sigma_robusto_mudanca": round(float(sig), 4),
        "mudanca_minima_z3": round(float(3 * sig), 4),
        "isolation_forest": {"marcadas": int(IFR.marcadas.sum()), "total": int(IFR.n.sum()),
                             "por_motor_sentido": IFR.assign(pct=lambda d: (d.marcadas / d.n * 100).round(1)).to_dict("records")},
        "mahalanobis": {
            "outros_motores_pct_critico_min": round(float(MAT[MAT.ref != MAT.teste].pct_critico.min()), 1),
            "proprio_motor_pct_critico": MAT[MAT.ref == MAT.teste][["ref", "sentido", "n", "pct_critico"]].round(1).to_dict("records")},
        "distancia_espectral_db": dist.round(2).to_dict("records"),
        "engrenagem_picos": eng.round(2).to_dict("records"),
        "engrenagem_picos_segundo_movimento": eng2.round(2).to_dict("records"),
        "envelope": picos_env,
    }
    with open(NUMEROS, "w", encoding="utf-8") as fh:
        json.dump(numeros, fh, indent=2, ensure_ascii=False)

    fig_pares(F10)
    fig_espectro(esp, freqs)
    fig_rms_janelas(F10)
    fig_zscore(Z)
    fig_painel_z(Z)
    fig_if_mahalanobis(IFR, MAT)
    fig_envelope(env, freqs)
    print(f"figuras em {OUT}; numeros em {NUMEROS}")


if __name__ == "__main__":
    main()
