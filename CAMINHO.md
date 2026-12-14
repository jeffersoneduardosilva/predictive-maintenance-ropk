# Do sinal ao resultado

Esta página acompanha uma janela de vibração por todos os passos do método, e mostra de onde vem cada número do
texto. Cada passo diz o que é feito, por que, e em que arquivo está.

| Passo | O que acontece | Programa |
|---|---|---|
| [1. Dado](#1-dado) | O sinal bruto é cortado em janelas | [`src/vibration_features.py`](src/vibration_features.py), `janelar` |
| [2. Perfil da máquina](#2-perfil-da-maquina) | A física diz em que frequências procurar | [`src/machine_profile.py`](src/machine_profile.py) |
| [3. Atributos](#3-atributos-da-janela) | Cada janela vira 22 números | [`src/vibration_features.py`](src/vibration_features.py), `extract_features` |
| [4. Estágio 1](#4-estagio-1-deteccao) | Três técnicas dizem se a janela saiu do normal | [`src/zscore_motores.py`](src/zscore_motores.py) e [`src/avaliacao.py`](src/avaliacao.py) |
| [5. Estágio 2](#5-estagio-2-diagnostico) | Regras físicas indicam a falha provável | [`src/diagnose_faults.py`](src/diagnose_faults.py) |
| [6. Da janela ao percentual](#6-da-janela-ao-percentual) | A conta que gera as tabelas | [`validacao/`](validacao) |
| [7. No ROPK](#7-no-ropk) | Os mesmos passos na coleta de 14/11/2026 | [`coleta_piloto/`](coleta_piloto) |

Para ver os passos com gráficos, em duas janelas reais, abra os [exemplos](exemplos/README.md).

<a name="1-dado"></a>
## 1. Dado

Um arquivo de vibração é uma lista de leituras de aceleração, em *g*, a intervalos iguais. Ele é cortado em janelas: de
0,5 a 2 s nas bases públicas, conforme a duração das gravações, e de 10 s no ROPK. Cada janela é avaliada sozinha.

Filtros entram em três pontos, cada um com um motivo:

| Onde | Filtro | Por que | Programa |
|---|---|---|---|
| Na aquisição | o do próprio ADXL345 | limita o sinal à metade da taxa de leitura configurada | dentro do sensor |
| Nas bases gravadas em taxa maior | passa-baixa, antes de reduzir a taxa | sem ele, as frequências altas reapareceriam como baixas (*aliasing*) | `decimate_cascade`, em [`src/vibration_features.py`](src/vibration_features.py) |
| No envelope | passa-banda, na faixa mais impulsiva | separa as batidas do rolamento da vibração do eixo | `envelope_spectrum`, em [`src/diagnose_faults.py`](src/diagnose_faults.py) |

De cada eixo subtrai-se também a média, que é a gravidade. Nenhum outro filtro é aplicado ao sinal do ROPK: com o motor
parado, o ruído fica entre 15 e 19 mg, contra 131 mg ou mais com ele girando, e a FFT já separa as frequências.

<a name="2-perfil-da-maquina"></a>
## 2. Perfil da máquina

Cada falha aparece em uma frequência que depende da máquina: da rotação, do rolamento e das engrenagens. Esses números
formam o perfil, o único lugar em que uma máquina difere da outra. As regras são as mesmas para todas.

No ROPK, o perfil vem da documentação da antena e da coleta piloto:

| Parâmetro | Valor | Origem |
|---|---|---|
| Redução total | 18.187 voltas do motor por volta da antena | manual da antena (ESSCO, 1972) |
| Primeiro estágio do redutor | pinhão de 10 dentes, coroa de 60 | relatório de vibração de 2025 |
| Rotação do motor (1X) | velocidade da antena × 18.187 / 360: 20,2 Hz a 0,4°/s | `f_motor_ropk` |
| Engrenamento | 10 × 1X: 202,1 Hz a 0,4°/s | confirmado na coleta: pico claro em cinco dos oito motores, entre 201,6 e 204,3 Hz |
| Faixa do rolamento | em torno de 3,6 × 1X | faixa típica de rolamentos de esferas; o normal é o medido na coleta |

<a name="3-atributos-da-janela"></a>
## 3. Atributos da janela

Uma janela de 10 s a 1.000 leituras por segundo tem dez mil leituras por eixo. Ela é resumida em 22 números: a
intensidade (RMS), a presença de batidas (curtose, fator de crista), a energia em 1X, 2X, 3X e nas faixas de rolamento, e
a direção da vibração. Cada base pública usa cinco deles, escolhidos conforme a falha que ela contém.

A página [ATRIBUTOS.md](ATRIBUTOS.md) explica cada um: o que mede, a conta e o valor em duas janelas reais do ROPK.

<a name="4-estagio-1-deteccao"></a>
## 4. Estágio 1: detecção

Pergunta: **esta janela é normal?** Três técnicas respondem, cada uma com uma referência. Nenhuma vê um exemplo de falha.

| Técnica | Referência | Conta | Alerta |
|---|---|---|---|
| Z-score entre motores | os outros motores do mesmo eixo | `Z = d / (1,4826 × MAD)`, em que `d` é a distância à mediana dos outros | `abs(Z) ≥ 2` |
| Isolation Forest | o normal do grupo | quantas divisões ao acaso isolam a janela | modelo treinado com 5% de contaminação |
| Distância de Mahalanobis | o normal do próprio motor | `D² = (x − μ)ᵀ Σ⁻¹ (x − μ)` | `D²` acima do quantil de 95% da qui-quadrado |

Basta uma delas alarmar. Nas bases públicas há uma máquina só; por isso, o Z-score compara a janela com o normal dela mesma
e é mostrado à parte. Os resultados estão em [RESULTADOS.md](RESULTADOS.md#detecção-estágio-1).

<a name="5-estagio-2-diagnostico"></a>
## 5. Estágio 2: diagnóstico

Pergunta: **qual é a falha provável?** Cada falha deixa uma assinatura conhecida no espectro (Randall, 2011). O programa
mede a energia nas frequências do perfil, divide pelo normal da própria máquina e compara com um limite. Não há treino.

As regras estão na função `diagnosticar_janela`, e os limites, no quadro `THRESHOLDS`, no início do mesmo
[arquivo](src/diagnose_faults.py). Eles são valores de partida, iguais para todas as bases.

<a name="regra-do-rolamento"></a>
### Regra do rolamento

- **Por que:** uma marca na pista bate uma vez a cada esfera que passa. O ritmo dessas batidas é calculado pela geometria.
- **O que mede:** a energia nesse ritmo, no espectro comum e no envelope.
- **Limite:** 3 vezes o normal, em um dos dois.
- **Resultado:** na CWRU, 82,2% das janelas com defeito foram reconhecidas como rolamento: pista interna 45 de 60, externa
  40 de 60, esfera 23 de 60. Na Paderborn, com dano real ainda pequeno, 22 de 143 e 18 de 144.
- **Ver funcionando:** [exemplo 1](exemplos/README.md#1-defeito-na-pista-externa-de-um-rolamento). Programas:
  [CWRU](validacao/cwru_diagnostico.py) e [Paderborn](validacao/paderborn_diagnostico.py).

<a name="regra-da-folga"></a>
### Regra da folga mecânica

- **Por que:** uma peça solta bate a cada volta, e a batida espalha energia pelos múltiplos da rotação (2X, 3X...) ou abaixo
  dela.
- **O que mede:** a soma da energia de 2X a 6X dividida por 1X, ou a energia abaixo de 1X dividida por 1X.
- **Limite:** série de 2X a 6X a partir de 0,9, com 1X também elevado (1,5 vez o normal); ou energia abaixo de 1X acima de 0,5.
- **Resultado:** 294 de 300 janelas (98,0%) na Mendeley, a única base com folga real.
- **Limitação conhecida:** o critério da energia abaixo de 1X disparou sem folga na coleta do ROPK (ver o [passo 7](#7-no-ropk)).
- **Programa:** [Mendeley](validacao/mendeley_diagnostico.py).

<a name="regra-do-desalinhamento"></a>
### Regra do desalinhamento

- **Por que:** dois eixos fora de linha forçam o acoplamento duas vezes por volta, e empurram a máquina na direção do eixo.
- **O que mede:** 2X dividido por 1X, e a vibração axial dividida pela radial, quando o sensor tem três eixos.
- **Limite:** 2X/1X a partir de 3 vezes o normal, ou axial/radial acima de 0,6.
- **Resultado:** 221 de 400 janelas (55,3%) na MAFAULDA e 125 de 300 (41,7%) na Mendeley. É a falha mais difícil das quatro.
- **Programas:** [MAFAULDA](validacao/mafaulda_diagnostico.py) e [Mendeley](validacao/mendeley_diagnostico.py).

<a name="regra-do-desbalanceamento"></a>
### Regra do desbalanceamento

- **Por que:** a massa maior de um lado puxa o eixo uma vez por volta.
- **O que mede:** a energia em 1X, na direção radial.
- **Limite:** 1,5 vez o normal, sem 2X elevado.
- **Resultado:** 300 de 300 janelas (100%) na Mendeley e 342 de 400 (85,5%) na MAFAULDA.
- **Ver funcionando:** [exemplo 2](exemplos/README.md#2-desbalanceamento-de-um-rotor). Programas:
  [Mendeley](validacao/mendeley_diagnostico.py) e [MAFAULDA](validacao/mafaulda_diagnostico.py).

### Quando mais de uma regra dispara, ou nenhuma

Vale a assinatura mais específica, nesta ordem: rolamento, folga, desalinhamento, desbalanceamento. Se nenhuma dispara, a
falha fica *indeterminada* e o alarme do Estágio 1 continua valendo.

<a name="6-da-janela-ao-percentual"></a>
## 6. Da janela ao percentual

Cada programa de [`validacao/`](validacao) repete os passos em todas as janelas de uma base e conta os acertos. O rótulo da
base só é lido no fim, para conferir. Por exemplo, as 300 janelas com desbalanceamento da Mendeley receberam o tipo correto:
300 / 300 = 100%. As contagens ficam gravadas em [`resultados/`](resultados), com as versões das bibliotecas.

```bash
python validacao/mendeley_diagnostico.py      # uma base
python validacao/rodar_todas.py               # todas
```

<a name="7-no-ropk"></a>
## 7. No ROPK

A coleta piloto já está neste repositório e roda sem baixar nada:

```bash
python coleta_piloto/analise_coleta.py    # espectro, RMS e Z-score entre motores
python coleta_piloto/tres_tecnicas.py     # as três técnicas e as regras do Estágio 2
```

Os motores não têm falha conhecida, então a coleta **não mede acerto**: mostra como cada passo se comporta no sinal real.
Nas 60 janelas avaliadas pelo Estágio 2:

| Regra | Medida, em vezes o normal | Limite | Disparou? |
|---|---|---|---|
| Rolamento, no espectro | 0,87 a 1,13 | 3 | não |
| Rolamento, no envelope | 0,31 a 1,99 | 3 | não |
| Desalinhamento (2X/1X) | 0,68 a 1,51 | 3 | não |
| Desbalanceamento (1X) | 0,75 a 1,40 | 1,5 | não |
| Folga, energia abaixo de 1X | 0,70 a 1,47 | compara com 1X, e não com o normal | em 40 janelas |

O último caso é um erro do critério, e não folga: a energia abaixo de 1X é parecida nas janelas tomadas como normal, e o 1X
desses motores é fraco. O ajuste previsto é comparar também essa medida com o normal do motor.
