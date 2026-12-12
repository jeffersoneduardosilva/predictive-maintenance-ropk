"""
Estagio 2 (diagnostico) na base de Ottawa (UOEMD-VAFCVS): falhas de rotor em
motor de inducao.

A base nao documenta a orientacao dos acelerometros, e cada falha esta em um
motor fisico diferente. Sem saber o que e radial e o que e axial, a direcao da
vibracao nao separa desbalanceamento de desalinhamento. Por isso o resultado
principal e "falha de rotor" contra "normal", e a separacao entre os dois e
relatada a parte, pela defasagem em 1X entre os acelerometros (proxima de 180
graus no desalinhamento, segundo Randall): ela fica perto do acaso.

Rotor empenado e barras quebradas nao tem regra propria; entram para verificar
se sao ao menos percebidas como falha.

Velocidades constantes de 15, 30, 45 e 60 Hz, com e sem carga. O normal e
calculado para cada combinacao de velocidade e carga.

Uso: python validacao/ottawa_diagnostico.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from avaliacao import DADOS, exigir, gravar, matriz_confusao
from diagnose_faults import agregar_baseline, diagnosticar_janela, extrair_indicadores_diagnostico
from machine_profile import PERFIL_OTTAWA
from vibration_features import decimate_cascade, janelar

PASTA = os.path.join(DADOS, "ottawa", "raw", "2_CSV_Data_Files")
CARGAS = {0: "1_Unloaded_Condition", 1: "2_Loaded_Condition"}
FS_ORIGINAL = 42000
JANELA_S = 2.0
VELOCIDADE_HZ = {1: 15.0, 2: 30.0, 3: 45.0, 4: 60.0}
ROTULOS = {"H_H": "normal", "R_U": "desbalanceamento", "R_M": "desalinhamento",
           "B_R": "rotor_empenado", "K_A": "barras_quebradas"}


def carregar(janela_s):
    """[(rotulo, (velocidade, carga), f_rot, janelas)]; cada janela = (acelerometro 1, acelerometro 2)."""
    saida = []
    for carga, sub in CARGAS.items():
        for cond, rotulo in ROTULOS.items():
            for cod, f_rot in VELOCIDADE_HZ.items():
                caminho = os.path.join(PASTA, sub, f"{cond}_{cod}_{carga}.csv")
                exigir(os.path.isfile(caminho), caminho)
                df = pd.read_csv(caminho)
                j1, j2 = (janelar(decimate_cascade(df.iloc[:, c].to_numpy(float), FS_ORIGINAL, PERFIL_OTTAWA.fs),
                                  PERFIL_OTTAWA.fs, janela_s) for c in (0, 2))
                saida.append((rotulo, (cod, carga), f_rot, list(zip(j1, j2))))
    return saida


def extrair(janela, f_rot):
    return extrair_indicadores_diagnostico({"principal": janela[0]}, PERFIL_OTTAWA, f_rot=f_rot,
                                           sig_ref_fase=janela[1])


def main():
    print("Ottawa -- Estagio 2 (diagnostico)")
    arquivos = carregar(JANELA_S)
    normais, saudaveis_teste = {}, {}
    for rotulo, chave, f_rot, janelas in arquivos:
        if rotulo == "normal":
            corte = max(1, len(janelas) // 2)
            normais[chave] = agregar_baseline([extrair(j, f_rot) for j in janelas[:corte]])
            saudaveis_teste[chave] = janelas[corte:]

    linhas = []
    for rotulo, chave, f_rot, janelas in arquivos:
        for j in (saudaveis_teste[chave] if rotulo == "normal" else janelas):
            ind = extrair(j, f_rot)
            falha = diagnosticar_janela(ind, normais[chave], PERFIL_OTTAWA)["falha_provavel"]
            perto_de_180 = abs(180.0 - abs(ind["fase_diff_1x"])) <= 25.0
            linhas.append({"real": rotulo, "carga": chave[1],
                           "predito": "normal" if falha == "indeterminado" else "falha_rotor",
                           "subtipo": "desalinhamento" if perto_de_180 else "desbalanceamento"})
    df = pd.DataFrame(linhas)

    res = matriz_confusao(["normal" if r == "normal" else "falha_rotor" for r in df.real], df.predito,
                          ["normal", "falha_rotor"])
    print("Apontadas como falha de rotor, por falha real:")
    res["falha_de_rotor_por_falha_real"] = {}
    for r, g in df[df.real != "normal"].groupby("real"):
        pct = 100 * float((g.predito == "falha_rotor").mean())
        res["falha_de_rotor_por_falha_real"][r] = pct
        print(f"  {r:<26} {pct:.1f}%")

    print("Separacao entre desbalanceamento e desalinhamento (acaso = 50%):")
    sub = df[df.real.isin(["desbalanceamento", "desalinhamento"]) & (df.predito == "falha_rotor")]
    res["separacao_correta"] = {"geral": 100 * float((sub.real == sub.subtipo).mean())}
    for (r, carga), g in sub.groupby(["real", "carga"]):
        res["separacao_correta"][f"{r}, {'com' if carga else 'sem'} carga"] = 100 * float((g.real == g.subtipo).mean())
    for nome, pct in res["separacao_correta"].items():
        print(f"  {nome:<32} {pct:.1f}%")
    gravar(__file__, "Ottawa", "diagnostico", res)


if __name__ == "__main__":
    main()
