# Nó de aquisição

Módulo WT32-ETH01 (ESP32 com Ethernet) e acelerômetro ADXL345, ligados por I2C. O nó só lê o sensor e envia o sinal
bruto por cabo, com o Wi-Fi e o Bluetooth desligados. Toda a análise é feita fora dele.

- O ADXL345 mede 800 vezes por segundo nos três eixos, a maior taxa que a ligação I2C comporta, na faixa de ±16 g.
- O módulo agrupa as leituras em blocos de 50, cada um com o horário e um número de sequência, e os envia por TCP ao
  computador, que grava o arquivo da captura.
- Se o cabo ou o computador ficarem indisponíveis, os blocos esperam em uma fila de até 15 s e são enviados quando a
  conexão volta; o número de sequência permite descartar repetições e registrar lacunas.

O código do nó será incluído nesta pasta.
