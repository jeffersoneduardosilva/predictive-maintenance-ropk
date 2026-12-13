"""
As tres tecnicas do Estagio 1 nos dados reais do ROPK, com o mesmo protocolo, e
a aplicacao do Estagio 2 as janelas do trecho que mais se afastou do normal.

Janelas de 2 s com o motor girando. Parte das janelas de cada captura faz o
papel de normal e o resto e testado. As quatro avaliacoes:

    z_proprio      Z-score, grupo de um motor: o motor contra o proprio normal.
    z_grupo        Z-score, grupo de quatro motores. Os motores foram medidos um
                   de cada vez; as capturas do mesmo eixo e sentido sao alinhadas
                   pela posicao na manobra, como se fossem simultaneas.
    if             Isolation Forest, um modelo por grupo e sentido.
    mahalanobis    media e covariancia de cada motor e sentido.

Todas usam o limite de alerta do metodo, que deixa cerca de 5% de marcacoes em
dados normais: |Z| >= 2, contaminacao de 5% e quantil de 95% da qui-quadrado.

Duas formas de escolher o normal:

    inicio         a primeira metade da captura; a segunda e testada.
    alternado      blocos de 10 s alternados (1o, 3o, 5o...), de modo que o normal
                   cubra a manobra inteira; os outros blocos sao testados.

Os motores nao tem falha conhecida: nada aqui mede acerto. Mede-se quanto cada
tecnica marca o proprio motor e se ela distingue um motor do outro.

Gera figuras/coleta_tres_tecnicas e numeros_tres_tecnicas.json.

Uso: python coleta_piloto/tres_tecnicas.py
"""

import dataclasses
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from analise_coleta import (ATRIBUTOS, DADOS, JAN2, JAN10, NOME_SENTIDO, SEMENTE, VEL_ANTENA, _AQUI,
                            janelas, ler_coleta, salvar, tabela_janelas)
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_ROPK, ROPK_TOL_1X_VELOCIDADE_CONHECIDA, f_motor_ropk
from zscore_motores import ZSCORE_ALERTA, aplicar_zscore_intermotores

TECNICAS = {"z_proprio": "Z-score\n(o próprio motor)", "z_grupo": "Z-score\n(grupo de 4)",
            "if": "Isolation\nForest", "mahalanobis": "Mahalanobis"}
MIN_JANELAS = 10          # el4 na subida: o sensor girou e quase nada se aproveita
FAIXAS = [(2, 60), (60, 160), (160, 245), (245, 390)]      # Hz; a terceira contem o engrenamento e as laterais
BLOCO = int(JAN10 / JAN2)


def mahalanobis_d2(X, ref):
    mu = ref.mean(0)
    si = np.linalg.pinv(np.cov(ref, rowvar=False) + 1e-6 * np.eye(ref.shape[1]))
    return np.einsum("ij,jk,ik->i", X - mu, si, X - mu)


def z_robusto(x, ref):
    c = np.median(ref)
    return (x - c) / (1.4826 * np.median(np.abs(ref - c)))


def avaliar(F2, modo):
    """Marca cada janela com as quatro avaliacoes. Devolve as janelas e os testes cruzados entre motores."""
    F = F2.copy()
    n = F.groupby(["motor_id", "sentido"]).janela.transform("max") + 1
    F["treino"] = F.janela < n / 2 if modo == "inicio" else (F.janela // BLOCO) % 2 == 0
    cont = F[F.treino].groupby(["motor_id", "sentido"]).size()
    F = F[[cont.get((m, s), 0) >= MIN_JANELAS for m, s in zip(F.motor_id, F.sentido)]].reset_index(drop=True)
    for t in TECNICAS:
        F[t] = False
    F["z1"] = np.nan

    # Cada motor contra o proprio normal
    cruzado = []
    lim = chi2.ppf(0.95, len(ATRIBUTOS))
    for s, sub in F.groupby("sentido"):
        for ref in sorted(sub.motor_id.unique()):
            tr = sub[(sub.motor_id == ref) & sub.treino]
            for m in sorted(sub.motor_id.unique()):
                te = sub[(sub.motor_id == m) & (~sub.treino)]
                z = z_robusto(te.rms.to_numpy(), tr.rms.to_numpy())
                d2 = mahalanobis_d2(te[ATRIBUTOS].to_numpy(float), tr[ATRIBUTOS].to_numpy(float))
                if m == ref:
                    F.loc[te.index, "z1"] = z
                    F.loc[te.index, "z_proprio"] = np.abs(z) >= ZSCORE_ALERTA
                    F.loc[te.index, "mahalanobis"] = d2 >= lim
                else:
                    cruzado.append(dict(sentido=s, ref=ref, teste=m, n=len(te), z_proprio=int((np.abs(z) >= 2).sum()),
                                        mahalanobis=int((d2 >= lim).sum())))

    # Z-score entre os motores do eixo, sobre a mudanca em relacao ao proprio normal
    ref = F[F.treino].groupby(["motor_id", "sentido"]).rms.median()
    mud = F.assign(rms=F.rms / [ref[(m, s)] for m, s in zip(F.motor_id, F.sentido)], estado=F.sentido,
                   timestamp_iso=pd.Timestamp("2026-11-14") + pd.to_timedelta(F.janela * JAN2, unit="s"))
    F["mudanca"] = mud.rms - 1
    F["z4"] = aplicar_zscore_intermotores(mud)["zscore_rms"]
    F["z_grupo"] = F.z4.abs() >= ZSCORE_ALERTA

    # Isolation Forest por grupo e sentido
    for _, sub in F.groupby("sentido"):
        tr, te = sub[sub.treino], sub[~sub.treino]
        sc = StandardScaler().fit(tr[ATRIBUTOS])
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEMENTE).fit(sc.transform(tr[ATRIBUTOS]))
        F.loc[te.index, "if"] = iso.predict(sc.transform(te[ATRIBUTOS])) == -1
    return F[~F.treino].copy(), pd.DataFrame(cruzado)


def estagio2(dados):
    """
    Estagio 2 nas janelas de 10 s. O normal de cada captura sao as tres primeiras
    janelas. A orientacao dos eixos do sensor em relacao ao eixo do motor nao foi
    registrada na coleta, entao a regra de direcao fica desligada e usa-se o eixo
    do sensor com mais vibracao.
    """
    linhas = []
    for mid, d in dados.items():
        fs = int(round(d["fs"]))
        perfil = dataclasses.replace(PERFIL_ROPK, fs=fs, triaxial=False, tol_1x=ROPK_TOL_1X_VELOCIDADE_CONHECIDA,
                                     envelope_f_max_hz=fs / 2 - 10.0, band_width_hz=2.0)
        for s, S in d["mov"].items():
            js = janelas(S, d["fs"], JAN10)
            if len(js) < 4:
                continue
            ax = int(np.argmax(js[0][1].std(0)))
            inds = [extrair_indicadores_diagnostico({"principal": D[:, ax]}, perfil, f_rot=f_motor_ropk(VEL_ANTENA))
                    for _, D in js]
            normal = agregar_baseline(inds[:3])
            sub1x_normal = float(np.mean([i["banda_sub"] / i["banda_1x_radial"] for i in inds[:3]]))
            for (w, _), ind in list(zip(js, inds))[3:]:
                r = diagnosticar_janela(ind, normal, perfil)
                linhas.append(dict(
                    motor=mid, sentido=s, janela=int(w) + 1, falha_provavel=r["falha_provavel"],
                    criterio=r["criterio"], rms_sobre_normal=ind["rms"] / normal["rms"],
                    b1x_sobre_normal=ind["banda_1x_radial"] / normal["banda_1x_radial"],
                    b2x1x_sobre_normal=(ind["banda_2x_radial"] / ind["banda_1x_radial"])
                    / (normal["banda_2x_radial"] / normal["banda_1x_radial"]),
                    sub_sobre_1x=ind["banda_sub"] / ind["banda_1x_radial"],
                    sub1x_sobre_normal=(ind["banda_sub"] / ind["banda_1x_radial"]) / sub1x_normal,
                    harmonicos_sobre_1x=ind["banda_harm_radial"] / ind["banda_1x_radial"],
                    rolamento_sobre_normal=ind["bearing"]["pista_externa"]["banda"]
                    / normal["bearing"]["pista_externa"]["banda"],
                    envelope_rolamento_sobre_normal=ind["bearing"]["pista_externa"]["envelope"]
                    / normal["bearing"]["pista_externa"]["envelope"]))
    return pd.DataFrame(linhas)


def energia_por_faixa(dados, motor="el3", sentido="desce"):
    """Em que faixa de frequencia cresceu a vibracao, das 3 primeiras janelas de 10 s para as 2 ultimas (3 eixos)."""
    d = dados[motor]
    E = []
    for _, D in janelas(d["mov"][sentido], d["fs"], JAN10):
        f = np.fft.rfftfreq(len(D), 1 / d["fs"])
        P = (np.abs(np.fft.rfft(D * np.hamming(len(D))[:, None], axis=0)) ** 2).sum(1)
        E.append([P[(f > a) & (f <= b)].sum() for a, b in FAIXAS])
    E = np.array(E)
    antes, depois = E[:3].mean(0), E[-2:].mean(0)
    return {"faixas_hz": FAIXAS, "amplitude_depois_sobre_antes": np.sqrt(depois / antes).round(3).tolist(),
            "parcela_do_aumento_pct": (100 * (depois - antes) / (depois - antes).sum()).round(1).tolist()}


def figura(T):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), sharey=True)
    for ax, (modo, tit) in zip(axes, [("inicio", "(a) normal: a primeira metade da captura"),
                                      ("alternado", "(b) normal: blocos alternados de 10 s")]):
        tab = T[modo].groupby(["sentido", "motor_id"])[list(TECNICAS)].mean() * 100
        ordem = [(s, m) for s in NOME_SENTIDO for m in sorted(T["inicio"].motor_id.unique()) if (s, m) in tab.index]
        M = tab.loc[ordem].to_numpy(float)
        ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if M[i, j] > 55 else "black")
        ax.set_xticks(range(len(TECNICAS)))
        ax.set_xticklabels(TECNICAS.values(), fontsize=9)
        ax.set_yticks(range(len(ordem)))
        ax.set_yticklabels([f"{m}, {s}" for s, m in ordem])
        for i in range(1, len(ordem)):
            if ordem[i][0] != ordem[i - 1][0]:
                ax.axhline(i - 0.5, color="white", lw=4)
        ax.grid(False)
        ax.set_title(tit, loc="left", fontsize=11)
    fig.tight_layout(w_pad=2)
    salvar(fig, "coleta_tres_tecnicas")


def resumo(te, cruz):
    out = {"janelas_testadas": len(te), "marcadas": {t: int(te[t].sum()) for t in TECNICAS},
           "pct": {t: round(100 * float(te[t].mean()), 1) for t in TECNICAS},
           "pct_sem_el3_descida": {t: round(100 * float(
               te[~((te.motor_id == "el3") & (te.sentido == "desce"))][t].mean()), 1) for t in TECNICAS},
           "por_motor_sentido": [], "outro_motor": {}}
    for (s, m), g in te.groupby(["sentido", "motor_id"]):
        out["por_motor_sentido"].append(dict(sentido=s, motor=m, n=len(g), mudanca_mediana=round(float(g.mudanca.median()), 3),
                                             **{t: round(100 * float(g[t].mean()), 1) for t in TECNICAS}))
    for t in ("z_proprio", "mahalanobis"):
        out["outro_motor"][t] = {"janelas": int(cruz.n.sum()), "marcadas": int(cruz[t].sum()),
                                 "pct": round(100 * float(cruz[t].sum() / cruz.n.sum()), 1),
                                 "pct_minimo_por_par": round(100 * float((cruz[t] / cruz.n).min()), 1)}
    return out


def main():
    dados = ler_coleta(DADOS)
    F2 = tabela_janelas(dados, JAN2)
    T, numeros = {}, {"janela_s": JAN2, "atributos": ATRIBUTOS}
    for modo in ("inicio", "alternado"):
        T[modo], cruz = avaliar(F2, modo)
        numeros[modo] = resumo(T[modo], cruz)
        print(modo, json.dumps({k: v for k, v in numeros[modo].items() if k != "por_motor_sentido"}, indent=1))
        print(pd.DataFrame(numeros[modo]["por_motor_sentido"]).to_string())
    E2 = estagio2(dados)
    print(E2.drop(columns="criterio").round(2).to_string())
    numeros["el3_descida_por_faixa"] = energia_por_faixa(dados)
    print(numeros["el3_descida_por_faixa"])
    numeros["estagio2"] = {"janelas": len(E2), "falha_provavel": E2.falha_provavel.value_counts().to_dict(),
                           "sub1x_sobre_normal_min_max": [round(float(v), 2) for v in (E2.sub1x_sobre_normal.min(), E2.sub1x_sobre_normal.max())],
                           "b1x_sobre_normal_min_max": [round(float(v), 2) for v in (E2.b1x_sobre_normal.min(), E2.b1x_sobre_normal.max())],
                           "b2x1x_sobre_normal_min_max": [round(float(v), 2) for v in (E2.b2x1x_sobre_normal.min(), E2.b2x1x_sobre_normal.max())],
                           "rolamento_sobre_normal_min_max": [round(float(v), 2) for v in (E2.rolamento_sobre_normal.min(), E2.rolamento_sobre_normal.max())],
                           "envelope_rolamento_sobre_normal_min_max": [round(float(v), 2) for v in (E2.envelope_rolamento_sobre_normal.min(), E2.envelope_rolamento_sobre_normal.max())],
                           "el3_descida": E2[(E2.motor == "el3") & (E2.sentido == "desce")].round(3).to_dict("records")}
    figura(T)
    with open(os.path.join(_AQUI, "numeros_tres_tecnicas.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(numeros, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


if __name__ == "__main__":
    main()
