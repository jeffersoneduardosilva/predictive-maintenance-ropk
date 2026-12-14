# Resultados

Todos os números desta página são a saída dos programas de [`validacao/`](validacao), gravada em
[`resultados/`](resultados). TPR é a parte das janelas com falha que gerou alarme; FPR, a parte das janelas
saudáveis que gerou alarme falso, medida em janelas fora do treino.

## Detecção (Estágio 1)

Células: TPR / FPR. Combinado: alarme quando o Isolation Forest ou a distância de Mahalanobis alarma. O Z-score usa
aqui um grupo de uma máquina só, porque as bases não têm máquinas irmãs; por isso ele fica fora do combinado. A última
coluna mostra o resultado se ele entrasse.

| Base | Z-score (uma máquina) | Isolation Forest | Mahalanobis | Combinado | Com o Z-score | Janelas: treino / avaliação | Programa |
|---|---|---|---|---|---|---|---|
| CWRU | 100% / 16,0% | 89,9% / 8,0% | 76,7% / 0,0% | 89,9% / 8,0% | 100% / 22,0% | 50 / 770 | [cwru_deteccao.py](validacao/cwru_deteccao.py) |
| Ottawa | 93,8% / 50,0% | 93,4% / 8,3% | 100% / 16,7% | 100% / 16,7% | 100% / 50,0% | 48 / 688 | [ottawa_deteccao.py](validacao/ottawa_deteccao.py) |
| MAFAULDA | 54,6% / 31,2% | 34,1% / 0,0% | 89,2% / 33,8% | 89,4% / 33,8% | 90,4% / 42,5% | 70 / 880 | [mafaulda_deteccao.py](validacao/mafaulda_deteccao.py) |
| Mendeley | 11,8% / 1,1% | 75,8% / 7,8% | 87,2% / 8,9% | 87,4% / 11,1% | 87,4% / 11,1% | 90 / 990 | [mendeley_deteccao.py](validacao/mendeley_deteccao.py) |
| Paderborn | 40,8% / 0,0% | 28,9% / 6,9% | 37,6% / 1,4% | 42,2% / 6,9% | 48,4% / 6,9% | 72 / 359 | [paderborn_deteccao.py](validacao/paderborn_deteccao.py) |

## Diagnóstico (Estágio 2)

Parte das janelas de cada condição que recebeu o tipo correto.

| Base | Condição | Tipo correto | Programa |
|---|---|---|---|
| CWRU | pista interna | 45 de 60 (75,0%) | [cwru_diagnostico.py](validacao/cwru_diagnostico.py) |
| | pista externa | 40 de 60 (66,7%) | |
| | esfera | 23 de 60 (38,3%) | |
| | saudável, sem diagnóstico de falha | 13 de 14 (92,9%) | |
| Mendeley | desbalanceamento | 300 de 300 (100%) | [mendeley_diagnostico.py](validacao/mendeley_diagnostico.py) |
| | folga mecânica | 294 de 300 (98,0%) | |
| | desalinhamento | 125 de 300 (41,7%) | |
| | saudável, sem diagnóstico de falha | 140 de 150 (93,3%) | |
| MAFAULDA | desbalanceamento | 342 de 400 (85,5%) | [mafaulda_diagnostico.py](validacao/mafaulda_diagnostico.py) |
| | desalinhamento | 221 de 400 (55,3%) | |
| | separação entre os dois, nas 691 janelas classificadas | 81,5% | |
| Ottawa | falha de rotor, sem distinguir o tipo | 150 de 160 (93,8%) | [ottawa_diagnostico.py](validacao/ottawa_diagnostico.py) |
| | saudável, sem diagnóstico de falha | 24 de 24 (100%) | |
| Paderborn | pista interna | 22 de 143 (15,4%) | [paderborn_diagnostico.py](validacao/paderborn_diagnostico.py) |
| | pista externa | 18 de 144 (12,5%) | |
| | saudável, sem diagnóstico de falha | 61 de 72 (84,7%) | |

Na CWRU, 82,2% das janelas com defeito foram reconhecidas como defeito de rolamento, mesmo quando a peça apontada
não era a correta. Em Ottawa, a orientação dos sensores não é documentada, e a separação entre desbalanceamento e
desalinhamento ficou em 62,5% (acaso: 50%).

## As três técnicas na coleta do ROPK

Parte das janelas de teste (2 s) que cada técnica marcou. Os motores não têm falha conhecida: a tabela não mede acerto,
e o valor de comparação é cerca de 5%, o esperado em dados normais. Programa:
[coleta_piloto/tres_tecnicas.py](coleta_piloto/tres_tecnicas.py).

| Técnica | Normal: 1ª metade, descida do el3 | idem, outros 14 trechos | Normal: blocos alternados, descida do el3 | idem, outros 14 trechos |
|---|---|---|---|---|
| Janelas testadas | 19 | 257 | 19 | 245 |
| Z-score, quatro motores | 73,7% | 4,3% | 42,1% | 3,7% |
| Isolation Forest | 63,2% | 5,8% | 15,8% | 6,9% |
| Mahalanobis | 57,9% | 33,5% | 15,8% | 11,0% |
| Z-score, um motor (só para comparação) | 68,4% | 19,5% | 26,3% | 11,0% |

As três primeiras são as técnicas do método. O Z-score de um motor entra só para comparação e não é o mesmo que Mahalanobis: os dois
comparam o motor com o seu próprio normal, mas o Z-score olha só o RMS (a intensidade), e Mahalanobis olha sete atributos em
conjunto (o jeito de vibrar).

**Como ler.** Cada número é a parte das janelas marcadas como fora do normal. Quanto maior a distância entre a descida do
el3 e os outros trechos, mais claro é o destaque do el3. Um trecho é um motor em um sentido do movimento; a subida do el4
não foi avaliada, porque o sensor girou.

Por motor e sentido, com o normal na primeira metade da captura (com os blocos alternados:
[figura](coleta_piloto/figuras/coleta_tres_tecnicas_alternado.png)):

![Janelas marcadas por técnica, motor e sentido](coleta_piloto/figuras/coleta_tres_tecnicas.png)

## Do texto ao programa

| Tabela ou figura do texto | Onde está no repositório |
|---|---|
| Perfis físicos usados no trabalho | [src/machine_profile.py](src/machine_profile.py) |
| Atributos de cada janela | explicação em [ATRIBUTOS.md](ATRIBUTOS.md); programas em [src/vibration_features.py](src/vibration_features.py) e [exemplos/exemplo_3_atributos.py](exemplos/exemplo_3_atributos.py) |
| Regras do Estágio 2 | explicação em [CAMINHO.md](CAMINHO.md#5-estagio-2-diagnostico); programa em [src/diagnose_faults.py](src/diagnose_faults.py) |
| Detecção nas bases públicas | `validacao/*_deteccao.py` |
| Diagnóstico nas bases públicas | `validacao/*_diagnostico.py` |
| Sinal com rolamento saudável e com defeito, com os indicadores | [figuras/gerar_figuras.py](figuras/gerar_figuras.py), `indicadores` |
| Sinal da bancada de rotor, no tempo e no espectro | [figuras/gerar_figuras.py](figuras/gerar_figuras.py), `espectro_rotor` |
| As três comparações do Estágio 1 | Z-score: [coleta_piloto/analise_coleta.py](coleta_piloto/analise_coleta.py), `coleta_painel_z`; as outras duas: [figuras/gerar_figuras.py](figuras/gerar_figuras.py), `if_mahalanobis` |
| Estágio 2 num rolamento com defeito na pista externa | [exemplos/exemplo_1_rolamento.py](exemplos/exemplo_1_rolamento.py) |
| Coleta piloto: espectro, RMS por sentido e Z-score | [coleta_piloto/analise_coleta.py](coleta_piloto/analise_coleta.py) |
| Coleta piloto: as três técnicas e o tipo de falha | [coleta_piloto/tres_tecnicas.py](coleta_piloto/tres_tecnicas.py) |
