# Os atributos de uma janela

Uma janela de 10 s tem milhares de leituras por eixo. Para comparar uma janela com outra, ela é resumida em 22 números, os
**atributos**. Cada um responde a uma pergunta simples sobre a vibração. Esta página diz o que cada um mede, como é
calculado e quanto vale em duas janelas reais: a primeira e a última da descida do motor el3, na coleta piloto no ROPK.

Para refazer os números desta página, sem baixar nada:

```bash
python exemplos/exemplo_3_atributos.py
```

O cálculo está na função `extract_features`, em [`src/vibration_features.py`](src/vibration_features.py). O exemplo refaz
pela fórmula os sete atributos usados na coleta e confere com a função.

![As duas janelas](exemplos/exemplo_3_atributos.png)

## Antes da conta

O sensor mede a aceleração em três eixos, *x*, *y* e *z*, em *g*. De cada eixo subtrai-se a média da janela, que é a
gravidade. Os atributos de intensidade e de forma usam os três eixos juntos, pela intensidade em cada instante:

$$m_i = \sqrt{x_i^2 + y_i^2 + z_i^2}$$

Os atributos de frequência usam o espectro de um eixo só, porque juntar os três dessa forma alteraria as frequências.

## Quanto a máquina vibra

| Atributo | Pergunta | Conta | Primeira | Última |
|---|---|---|---|---|
| **RMS** (`rms`) * | qual é a intensidade média? | raiz da média de *m²* | 0,217 g | 0,271 g |
| Pico (`peak`) | qual foi a maior leitura? | maior *m* | 1,089 g | 1,101 g |
| **RMS por eixo** (`rms_x`, `rms_y`, `rms_z`) * | em que direção vibra mais? | desvio-padrão de cada eixo | 0,089; 0,190; 0,051 g | 0,100; 0,244; 0,062 g |

**Leitura:** do começo ao fim da descida, o el3 passou a vibrar 25% mais, sobretudo no eixo *y*. O pico quase não mudou:
cresceu a vibração contínua, e não uma batida isolada.

## Que forma tem a vibração

| Atributo | Pergunta | Conta | Primeira | Última |
|---|---|---|---|---|
| **Curtose** (`kurtosis`) * | há batidas bruscas? | média de (*m* − média)⁴ dividida pela variância ao quadrado | 8,1 | 5,5 |
| **Fator de crista** (`crest_factor`) * | o maior pico se destaca? | pico ÷ RMS | 5,0 | 4,1 |
| Assimetria (`skewness`) | os desvios são mais para um lado? | média de (*m* − média)³ dividida pelo desvio-padrão ao cubo | 1,9 | 1,4 |

**Leitura:** um sinal sem batidas tem curtose perto de 3. As batidas do el3 ficaram menos destacadas no fim da descida,
porque a vibração de fundo subiu.

## Em que frequência vibra

A FFT separa o sinal em frequências. Estes atributos usam o espectro do eixo *z*.

| Atributo | Pergunta | Conta | Primeira | Última |
|---|---|---|---|---|
| **Centróide** (`spectral_centroid`) * | a vibração é mais grave ou mais aguda? | média das frequências, com peso igual à amplitude | 209 Hz | 215 Hz |
| Pico do espectro (`fft_peak`) | qual é a maior componente? | maior amplitude | 0,0034 g | 0,0064 g |

Os sete atributos seguintes medem a energia em faixas de frequência (RMS das amplitudes dentro da faixa). As faixas têm
posição fixa, para o motor a 50 Hz, a sua rotação nominal:

| Atributo | Faixa | O que aparece ali |
|---|---|---|
| `band_sub_rms` | 2 a 42 Hz | abaixo da rotação: folga |
| `band_1x_rms` | 44 a 56 Hz | uma vez por volta (1X): desbalanceamento |
| `band_2x_rms` | 94 a 106 Hz | duas vezes por volta (2X): desalinhamento |
| `band_3x_rms` | 144 a 156 Hz | três vezes por volta (3X): folga |
| `band_bpfo_rms` | 160 a 215 Hz | batidas na pista externa do rolamento |
| `band_bpfi_rms` | 235 a 315 Hz | batidas na pista interna do rolamento |
| `band_high_rms` | 315 a 500 Hz | alta frequência: desgaste |

No ROPK, a 800 leituras por segundo, a análise vai até 400 Hz, e a última faixa fica entre 315 e 400 Hz.

## Em que direção está cada frequência

O desbalanceamento empurra o motor para os lados (direção radial, *x* e *y*); o desalinhamento empurra também ao longo do
eixo (direção axial, *z*). Cinco atributos separam os dois:

| Atributo | Conta |
|---|---|
| `band_1x_radial_rms`, `band_1x_axial_rms` | energia em 1X em cada direção |
| `band_2x_radial_rms`, `band_2x_axial_rms` | energia em 2X em cada direção |
| `axial_radial_ratio` | RMS axial ÷ RMS radial |

## Quais foram usados na coleta do ROPK

Os sete marcados com * (RMS, curtose, fator de crista, centróide e o RMS dos três eixos), que não dependem da rotação. Na
coleta, o motor girou a 20 Hz, e não a 50 Hz, então as faixas fixas não caem sobre 1X, 2X e 3X. O Estágio 2 não usa essas
faixas: ele calcula as suas a partir da rotação de cada janela (ver [CAMINHO.md](CAMINHO.md#2-perfil-da-maquina)).
