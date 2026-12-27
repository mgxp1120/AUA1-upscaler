# AUA1 v4

## Travamentos e compatibilidade
- Prioridade de GPU para o AUA1 (execute como administrador para maior efeito).
- Quadro capturado não é mais descartado com a GPU ocupada: é tentado de novo em 1 ms; fila de 2 quadros.
- Mouse de câmera não gera redesenhos extras; travamento de mouse do próprio jogo é respeitado.
- Captura acima de 60 FPS no Windows 11 24H2+.
- Sobreposição só aparece com o primeiro quadro (evita tela preta).
- Recuperação após queda do driver; corrigido acesso fora do array no contador da fila.
- GPU dedicada preferida em notebooks híbridos.

## IA
- Pesos retreinados (tools/train_numpy.py); ver artifacts/numpy_training_report.json.
- Correção da IA não é mais reduzida nas bordas (texto/mira/HUD).
- Leituras de textura compartilhadas entre pixels em cs_conv2/cs_h2/cs_h3 (mesma saída).

## Limites
- Tela cheia exclusiva e captura protegida não funcionam.
- Alguns jogos (ex.: Watch Dogs 2) podem manter a resolução interna ao redimensionar a janela:
  escolha "Não alterar o jogo" e reduza a resolução nas opções do próprio jogo.

## v5
- Pesos retreinados com entrada serrilhada (a v4 piorava a imagem em jogos sem antisserrilhado).

## v6
- "Sincronizar tela": no máximo um quadro por atualização do monitor, sempre o mais novo, sem bloquear.
- Contador detalhado mostra o pior intervalo entre quadros exibidos.
- Menos trabalho repetido: cursor do sistema só muda quando preciso; limpeza de tela só com barras pretas.
