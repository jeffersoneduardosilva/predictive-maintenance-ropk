# Coleta piloto no ROPK, 14/11/2026

Um único sensor ADXL345 foi levado aos oito motores da antena; as capturas não são simultâneas. O método usa o ponto
do motor: 106 janelas de 10 s com o motor girando.

| Arquivo | Conteúdo |
|---|---|
| [`dados/`](dados) | Dados brutos: 29 arquivos, 5,15 milhões de leituras úteis |
| [`analise_coleta.py`](analise_coleta.py) | Do sinal bruto aos números e figuras do texto |
| [`numeros_coleta.json`](numeros_coleta.json) | Todos os números calculados |
| [`tres_tecnicas.py`](tres_tecnicas.py) | As três técnicas do Estágio 1 e as regras do Estágio 2 nas mesmas janelas |
| [`numeros_tres_tecnicas.json`](numeros_tres_tecnicas.json) | Números dessa avaliação, por motor e sentido |
| [`figuras/`](figuras) | Espectro, RMS, Z-score entre motores, Isolation Forest, Mahalanobis e envelope |

```bash
python coleta_piloto/analise_coleta.py
python coleta_piloto/tres_tecnicas.py
```

## Os dados

São os arquivos gravados no dia, sem nenhuma alteração, apenas comprimidos em `.xz` (503 MB viram cerca de 45 MB).
O pandas lê direto:

```python
import pandas as pd
df = pd.read_csv("coleta_piloto/dados/Motor 2/adxl_motor01_20261114_111210.csv.xz",
                 sep=";", decimal=",", encoding="utf-8-sig")
```

| Pasta | Motor |
|---|---|
| `Motor 1` a `Motor 4` | elevação, el1 a el4 |
| `Motor A1` a `Motor A4` | azimute, az1 a az4 |
| `Engrenagem Azimute`, `Engrenagem Elevação` | capturas extras nas engrenagens, fora da análise |

Em cada pasta de motor há três arquivos, em ordem de horário: sensor no **motor** (o único que a análise usa), na
gaiola e na caixa de engrenagens. No Motor 1, vale a subpasta `Segunda Coleta`; os três arquivos soltos são de uma
primeira rodada, com outro roteiro.

| Coluna | Conteúdo |
|---|---|
| `data_hora` | horário do computador que gravou |
| `t_s` | instante da leitura, em segundos, no relógio do nó |
| `motor` | sempre 1, porque o nó era um só; o motor é dado pela pasta |
| `boot` | identificador da inicialização do nó |
| `amostra` | número da leitura |
| `x_g`, `y_g`, `z_g` | aceleração, em g |
| `x_raw`, `y_raw`, `z_raw` | valor lido do sensor (1 unidade = 3,9 mg) |

Cada captura tem um trecho parado e dois movimentos de 30°, a 0,4°/s: a elevação sobe e desce; o azimute vai para a
direita e volta.

**Cuidados ao usar:**

- O começo de cada arquivo, antes do salto na coluna `amostra`, é resto da captura anterior: enquanto o notebook está
  desconectado, o nó guarda até 12.000 leituras (15 s) e as envia quando a conexão volta. A análise o descarta.
- O nó foi configurado para 800 leituras por segundo; a taxa medida é de cerca de 782, porque o ritmo é dado pelo
  relógio do próprio sensor. A análise usa a taxa medida em cada arquivo.
- Em duas capturas o sensor girou no lugar (`Motor 4`, ponto do motor, e `Motor 3`, gaiola). A análise descarta o
  trecho do Motor 4 pela mudança na direção da gravidade.

## O que esta coleta não mostra

Os motores não têm falha conhecida, e nenhuma inspeção foi feita no dia. Um Z-score alto indica que aquele motor
mudou mais que os outros do mesmo eixo, e não que ele tem defeito.
