# Exemplos: do dado ao resultado

Cada programa acompanha uma janela de sinal real por todos os passos, com as mesmas funções e os mesmos limites da
validação.

## 1. Defeito na pista externa de um rolamento

```bash
python exemplos/exemplo_1_rolamento.py
```

1. **Dado.** 2 s de vibração do arquivo `OR0076_0.mat` (CWRU): 24.000 leituras de aceleração, em g.
2. **Física.** Com o eixo a 1.797 rpm, um defeito na pista externa do rolamento SKF 6205 produz uma batida 107,4
   vezes por segundo; na pista interna, 162,2; na esfera, 141,2.
3. **Normal.** A média dos indicadores em 5 janelas do rolamento saudável, com a mesma carga.
4. **Envelope.** O programa procura a faixa de frequência em que o sinal é mais impulsivo (maior curtose), filtra
   essa faixa e mede com que ritmo a amplitude sobe e desce.
5. **Regras.** A energia no ritmo de cada defeito é dividida pela do normal. O limite é 3 vezes:

   | Defeito | Espectro comum | Envelope |
   |---|---|---|
   | **pista externa** | 0,2 | **55,8** |
   | pista interna | 0,9 | 5,8 |
   | esfera | 0,1 | 6,7 |

   Os três passam do limite no envelope, porque o sinal todo ficou mais impulsivo; vale o maior.
6. **Resultado.** Falha provável: pista externa, que é a correta. O espectro comum, sozinho, não a mostraria.

No gráfico 4, o maior pico do envelope é o da rotação do eixo (30 Hz). As regras de rolamento não o usam: elas medem só
o ritmo de cada defeito.

![Exemplo 1](exemplo_1_rolamento.png)

## 2. Desbalanceamento de um rotor

```bash
python exemplos/exemplo_2_desbalanceamento.py
```

1. **Dado.** 1 s de vibração do teste 04 (Mendeley): 2.500 leituras, em g. No tempo, o sinal desbalanceado quase não
   se distingue do saudável.
2. **Normal.** A média dos indicadores em 150 janelas do rotor saudável.
3. **Espectro.** A rotação do eixo (1X) aparece em 22 Hz. A energia ali passou de 0,0002 g para 0,0035 g.
4. **Regras.**

   | Falha | O que a regra mede | Medida | Limite | |
   |---|---|---|---|---|
   | **desbalanceamento** | energia em 1X, em vezes o normal | **16,09** | 1,5 | satisfeita |
   | desalinhamento | 2X dividido por 1X, em vezes o normal | 0,03 | 3 | não |
   | folga | harmônicos 2X a 6X divididos por 1X | 0,46 | 0,9 | não |

5. **Resultado.** Falha provável: desbalanceamento, que é a correta.
6. **Da janela ao percentual.** Repetindo os mesmos passos nas 300 janelas com desbalanceamento, as 300 recebem o
   tipo correto. É daí que vem o 100% da tabela de diagnóstico.

![Exemplo 2](exemplo_2_desbalanceamento.png)

## 3. Os atributos de uma janela do ROPK

```bash
python exemplos/exemplo_3_atributos.py
```

Calcula os 22 atributos da primeira e da última janela da descida do el3, na coleta piloto, e confere pela fórmula os sete
usados na coleta. Não é preciso baixar nada. A explicação de cada atributo está em [ATRIBUTOS.md](../ATRIBUTOS.md).

![Exemplo 3](exemplo_3_atributos.png)
