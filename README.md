# Manutenção preditiva dos motores do radiotelescópio do ROPK

Código do texto de qualificação *Sistema de Monitoramento Inteligente para Manutenção Preditiva do
Radiotelescópio do ROPK*, de Jefferson Eduardo da Silva, orientado pelo Prof. Rogério de Oliveira
(Mestrado Profissional em Computação Aplicada, Universidade Presbiteriana Mackenzie).

*English: code and reproducible results for a master's qualification on vibration-based predictive maintenance
of the eight antenna motors of the Pierre Kaufmann Radio Observatory (Brazil). Stage 1 detects anomalies without
labels; Stage 2 indicates the probable fault from its characteristic frequencies. Both are evaluated on five public
datasets.*

## O problema

A antena do Rádio Observatório Pierre Kaufmann (ROPK) é movida por oito motores com redutor: quatro no azimute e
quatro na elevação. Não há histórico de falhas rotuladas, o sinal de vibração inclui as engrenagens do redutor e
nenhum equipamento pode emitir rádio durante as observações.

## O método

| | Estágio 1: detecção | Estágio 2: diagnóstico |
|---|---|---|
| Pergunta | O motor saiu do normal? | Qual é a falha provável? |
| Como | Compara cada janela com os outros motores do mesmo grupo (Z-score), com o histórico normal do grupo (Isolation Forest) e com o histórico normal do próprio motor (Mahalanobis) | Mede a energia nas frequências características de cada falha (espectro e envelope) e aplica regras |
| Usa rótulos? | Não | Não |

Grupo são os quatro motores do mesmo eixo (azimute ou elevação), que fazem o mesmo movimento. Motores de eixos
diferentes não são comparados entre si, nem estados de operação diferentes.

> **Z-score e Isolation Forest: qual é a diferença?** Os dois usam o grupo, mas a referência é outra.
>
> - O **Z-score** compara com o **presente**: como este motor está vibrando em relação aos outros três, no mesmo
>   momento? Usa um só atributo, o RMS, e não precisa de histórico. Não percebe quando os quatro pioram juntos.
> - O **Isolation Forest** compara com o **passado**: esta janela se parece com o que o grupo já mostrou em operação
>   normal? Um único modelo aprende com as janelas normais dos quatro motores reunidas e usa vários atributos ao mesmo
>   tempo. Percebe quando o grupo inteiro muda, mas precisa de histórico normal.
>
> Exemplo: se os quatro motores passam a vibrar mais ao mesmo tempo, o Z-score não acusa, porque nenhum se afastou dos
> outros; o Isolation Forest pode acusar, porque o grupo saiu do seu normal.

Nas bases públicas não há um grupo de motores: o Isolation Forest e a Mahalanobis aprendem com as janelas saudáveis
da própria base. Na coleta piloto, os motores foram medidos um de cada vez, e o Z-score compara o mesmo trecho do
movimento de cada um.

Os rótulos das bases públicas servem só para conferir o resultado. A lógica é a mesma em todas as bases; o que muda
é o **perfil físico** da máquina (rotação, rolamento, eixos do sensor), em
[`src/machine_profile.py`](src/machine_profile.py).

## Comece por aqui

**[Do sinal ao resultado](CAMINHO.md)** acompanha o método passo a passo: o que cada regra mede, o limite, o programa e o
resultado nas bases. **[Os atributos](ATRIBUTOS.md)** explica os 22 números que resumem cada janela, com a fórmula e um
exemplo real.

### Exemplos

Cada exemplo segue **uma janela de sinal real**, do dado ao resultado, e imprime cada passo:

1. [Defeito na pista externa de um rolamento](exemplos/README.md#1-defeito-na-pista-externa-de-um-rolamento)
2. [Desbalanceamento de um rotor](exemplos/README.md#2-desbalanceamento-de-um-rotor)
3. [Os 22 atributos de uma janela do ROPK](exemplos/README.md#3-os-atributos-de-uma-janela-do-ropk), que roda sem baixar nada

## Resultados

A tabela resume a detecção combinada (Isolation Forest ou Mahalanobis). TPR é a parte das janelas com falha que
gerou alarme; FPR é a parte das janelas saudáveis que gerou alarme falso.

| Base | O que tem | TPR | FPR |
|---|---|---|---|
| CWRU | rolamento, defeito usinado | 89,9% | 8,0% |
| Ottawa | motor de indução, falhas de rotor | 100% | 16,7% |
| MAFAULDA | rotor, sensor triaxial | 89,4% | 33,8% |
| Mendeley | rotor, inclui folga mecânica | 87,4% | 11,1% |
| Paderborn | rolamento, inclui dano real por fadiga | 42,2% | 6,9% |

O diagnóstico, os resultados por técnica e o programa que gera cada tabela e figura do texto estão em
[RESULTADOS.md](RESULTADOS.md).

## Como reproduzir

Com Docker, nas versões fixadas em [`requirements.txt`](requirements.txt):

```bash
docker build -t ropk .
docker run --rm -v "$PWD":/projeto ropk python validacao/rodar_todas.py
docker run --rm -v "$PWD":/projeto ropk python exemplos/exemplo_1_rolamento.py
```

Sem Docker, com Python 3.11:

```bash
pip install -r requirements.txt
python validacao/rodar_todas.py           # ou só uma base: rodar_todas.py cwru
```

A coleta do ROPK já está no repositório e roda sem baixar nada:

```bash
python coleta_piloto/analise_coleta.py    # espectro, RMS e Z-score entre motores
python coleta_piloto/tres_tecnicas.py     # as três técnicas do Estágio 1 e as regras do Estágio 2
```

Para a validação e os exemplos, baixe as bases públicas conforme [`dados/README.md`](dados/README.md). Elas pertencem a terceiros e não são
redistribuídas aqui. O menor caminho é baixar só a CWRU (cerca de 130 MB) e rodar `rodar_todas.py cwru` e o
exemplo 1.

## Organização

| Pasta | Conteúdo |
|---|---|
| [`src/`](src) | O método: atributos, perfis físicos, Z-score entre motores, diagnóstico e avaliação |
| [`validacao/`](validacao) | Um programa de detecção e um de diagnóstico por base pública |
| [`exemplos/`](exemplos) | Dois defeitos, do dado ao resultado, e os atributos de uma janela |
| [`coleta_piloto/`](coleta_piloto) | Coleta de 14/11/2026 nos oito motores do ROPK: dados brutos, análise e figuras |
| [`figuras/`](figuras) | Figuras do texto feitas com sinal das bases públicas |
| [`firmware/`](firmware) | Nó de aquisição (ESP32 e ADXL345) |
| [`dados/`](dados) | Onde baixar cada base e as somas de verificação |
| [`resultados/`](resultados) | Saída de cada programa de validação, em JSON |

## Limites

- O **Z-score entre motores** compara máquinas irmãs fazendo o mesmo trabalho, e nenhuma das cinco bases públicas
  tem esse dado. Nelas, ele é calculado com um grupo de uma máquina só, contra o normal da própria máquina. A forma
  com quatro motores é aplicada na coleta piloto do ROPK.
- A coleta piloto não tem falha conhecida nem inspeção que sirva de rótulo. Ela mostra o comportamento dos motores,
  e **não mede acerto** de detecção.
- O desalinhamento é reconhecido só em parte, e o dano real inicial de rolamento (Paderborn) é o caso mais difícil.

## Licença e citação

Código sob licença [MIT](LICENSE). Para citar, use [CITATION.cff](CITATION.cff). Ao usar uma das bases, cite também
os autores dela ([`dados/README.md`](dados/README.md)).
