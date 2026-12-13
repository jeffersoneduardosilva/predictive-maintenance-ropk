"""
avaliacao.py
============
Parte comum a todos os programas de ../validacao: onde estao os dados, o treino
e a avaliacao do Estagio 1, a matriz de confusao do Estagio 2 e a gravacao do
resultado em ../resultados/<programa>.json.

Os dados ficam em ../dados. Para usar outra pasta, defina a variavel de
ambiente ROPK_DADOS.
"""

import json
import os
import platform

import numpy as np
import scipy
import sklearn
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from zscore_motores import ZSCORE_ALERTA

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DADOS = os.environ.get("ROPK_DADOS") or os.path.join(RAIZ, "dados")
RESULTADOS = os.path.join(RAIZ, "resultados")
SEMENTE = 42


# ---------------------------------------------------------------------------
# Estagio 1 -- deteccao nao supervisionada
# ---------------------------------------------------------------------------
def treinar_mahalanobis(X, reg_eps=1e-3):
    """Normal da maquina: media e inversa da covariancia (com regularizacao)."""
    X = np.asarray(X, dtype=float)
    Sigma = np.cov(X, rowvar=False)
    return X.mean(axis=0), np.linalg.inv(Sigma + reg_eps * np.eye(Sigma.shape[0]))


def mahalanobis_d2(X, mu, Sigma_inv):
    diff = np.asarray(X, dtype=float) - mu
    return np.einsum("ij,jk,ik->i", diff, Sigma_inv, diff)


def zscore_uma_maquina(rms_treino, rms):
    """
    Z-score robusto com um grupo de uma maquina so: sem outras maquinas para
    comparar, a referencia e o proprio normal, com mediana e MAD do treino.
    """
    centro = np.median(rms_treino)
    return (np.asarray(rms) - centro) / (1.4826 * np.median(np.abs(rms_treino - centro)))


def _taxas(pred, y):
    vp, fn = int(np.sum(pred & y)), int(np.sum(~pred & y))
    fp, vn = int(np.sum(pred & ~y)), int(np.sum(~pred & ~y))
    return {"tpr": 100 * vp / (vp + fn) if vp + fn else None,
            "fpr": 100 * fp / (fp + vn) if fp + vn else None,
            "vp": vp, "fn": fn, "fp": fp, "vn": vn}


def avaliar_deteccao(X_treino, X_aval, classes_aval, atributos):
    """
    Treina o Isolation Forest e a distancia de Mahalanobis so com janelas
    saudaveis (X_treino) e mede o acerto em X_aval, que tem janelas saudaveis
    guardadas fora do treino e janelas com falha.

    As bases publicas tem uma maquina so. O Z-score entra entao com um grupo de
    uma maquina, que se compara com o proprio normal; usa o primeiro atributo
    (RMS) e o limite de alerta, |Z| >= 2. "Combinado" reune as duas tecnicas
    treinadas; "Combinado das tres" inclui o Z-score.

    O rotulo (classes_aval) so e usado aqui, para conferir o resultado.
    """
    X_treino, X_aval = np.asarray(X_treino, dtype=float), np.asarray(X_aval, dtype=float)
    y = np.array([c != "normal" for c in classes_aval])

    escala = StandardScaler().fit(X_treino)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEMENTE, n_jobs=-1)
    iso.fit(escala.transform(X_treino))
    mu, Sigma_inv = treinar_mahalanobis(X_treino)
    limite = float(chi2.ppf(0.95, X_treino.shape[1]))

    por_if = iso.predict(escala.transform(X_aval)) == -1
    por_maha = mahalanobis_d2(X_aval, mu, Sigma_inv) >= limite
    por_z = np.abs(zscore_uma_maquina(X_treino[:, 0], X_aval[:, 0])) >= ZSCORE_ALERTA
    combinado = por_if | por_maha

    tecnicas = {"Z-score (uma maquina)": por_z, "Isolation Forest": por_if, "Mahalanobis": por_maha,
                "Combinado": combinado, "Combinado das tres": combinado | por_z}
    res = {"atributos": list(atributos), "janelas_treino": len(X_treino), "janelas_avaliadas": len(X_aval),
           "limite_d2": limite, "tecnicas": {n: _taxas(p, y) for n, p in tecnicas.items()},
           "tpr_por_falha_combinado": {}}

    print(f"\n{len(X_treino)} janelas saudaveis no treino | {len(X_aval)} avaliadas "
          f"({int((~y).sum())} saudaveis, {int(y.sum())} com falha)")
    for nome, r in res["tecnicas"].items():
        print(f"  {nome:<22} TPR {r['tpr']:5.1f}%   FPR {r['fpr']:5.1f}%   "
              f"(VP {r['vp']}, FN {r['fn']}, FP {r['fp']}, VN {r['vn']})")
    print("Deteccao por tipo de falha (combinado):")
    for c in sorted(set(classes_aval) - {"normal"}):
        sel = np.array([x == c for x in classes_aval])
        pct = 100 * float(combinado[sel].mean())
        res["tpr_por_falha_combinado"][c] = pct
        print(f"  {c:<26} {int(combinado[sel].sum())}/{int(sel.sum())} ({pct:.1f}%)")
    return res


# ---------------------------------------------------------------------------
# Estagio 2 -- diagnostico
# ---------------------------------------------------------------------------
def matriz_confusao(reais, preditos, classes):
    """Matriz de confusao (linha = falha real, coluna = falha apontada) e acerto por classe."""
    reais, preditos = list(reais), list(preditos)
    linhas = [c for c in classes if c in set(reais)]
    matriz = {r: {p: sum(1 for a, b in zip(reais, preditos) if a == r and b == p) for p in classes} for r in linhas}
    acerto = {r: 100 * matriz[r].get(r, 0) / reais.count(r) for r in linhas}

    larg = max(len(c) for c in classes) + 2
    print("\nMatriz de confusao (linha = real, coluna = apontada):")
    print(" " * 26 + "".join(f"{c:>{larg}}" for c in classes))
    for r in linhas:
        print(f"{r:<26}" + "".join(f"{matriz[r][p]:>{larg}}" for p in classes))
    print("Acerto por classe:")
    for r in linhas:
        print(f"  {r:<26} {matriz[r].get(r, 0)}/{reais.count(r)} ({acerto[r]:.1f}%)")

    falhas = [p for r, p in zip(reais, preditos) if r != "normal"]
    return {"janelas_avaliadas": len(reais), "matriz": matriz, "acerto_por_classe": acerto,
            "falhas_apontadas_como_falha": 100 * sum(p != "normal" for p in falhas) / len(falhas) if falhas else None}


# ---------------------------------------------------------------------------
# Registro
# ---------------------------------------------------------------------------
def gravar(arquivo, base, estagio, resultado):
    """Grava o resultado do programa em resultados/<programa>.json."""
    nome = os.path.splitext(os.path.basename(arquivo))[0]
    os.makedirs(RESULTADOS, exist_ok=True)
    conteudo = {"programa": f"validacao/{nome}.py", "base": base, "estagio": estagio,
                "versoes": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
                **resultado}
    with open(os.path.join(RESULTADOS, nome + ".json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(conteudo, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"\nResultado gravado em resultados/{nome}.json")


def exigir(arquivos, pasta):
    """Para com uma mensagem clara quando a base ainda nao foi baixada."""
    if not arquivos:
        raise SystemExit(f"Nenhum arquivo encontrado em {pasta}. Ver dados/README.md.")
    return arquivos
