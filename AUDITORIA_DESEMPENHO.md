# Auditoria de desempenho — AUA1

## Escopo

Leitura estática do caminho WGC → cópia D3D11 → compute opcional → composição → swap chain. Não há benchmark de GPU executado nesta auditoria; as mudanças removem trabalho e contenção desnecessários identificados no código, mas a variação real de FPS precisa ser medida no PC de destino.

## Problemas concretos encontrados e corrigidos

1. **Prioridade de GPU elevada pelo próprio overlay.** A função raiseGpuPriority chamava D3DKMTSetProcessSchedulingPriorityClass(..., 4), elevava a prioridade do processo e configurava SetGPUThreadPriority(7). Isso podia fazer o AUA1 competir agressivamente com o jogo pela mesma GPU. A escalada foi removida; agora o Windows agenda o overlay sem esse favorecimento artificial.
2. **Seção crítica multithread desnecessária no contexto imediato.** O callback CreateFreeThreaded só chama SetEvent(frameEvent). A cópia, os dispatches, as queries e o desenho permanecem na thread principal. Portanto, ID3D11Multithread::SetMultithreadProtected(TRUE) não era necessário e adicionava sincronização a cada chamada D3D11. Foi removido.
3. **Polling a cada 1 ms.** Quando existia trabalho pendente mas nenhum sinal do waitable object era necessário, o loop acordava a cada milissegundo para consultar o gate da GPU. O intervalo passou a 8 ms; a chegada de um novo frame WGC ainda acorda o loop imediatamente.
4. **Estado incorreto após DXGI_ERROR_WAS_STILL_DRAWING.** O sinal do waitable object podia já ter sido consumido, mas slotHeld continuava marcado como pronto. Agora o token é liberado para que a próxima tentativa aguarde um novo sinal.
5. **Fila GPU maior do que o descrito.** O gate possuía dois slots e aceitava até dois frames pendentes. Foi limitado a um slot para evitar que o AUA1 acumule trabalho na fila da mesma GPU usada pelo jogo.
6. **Profiling frequente para um overlay.** A coleta de timestamps passou de 1/4 para 1/8 frames. Continua útil para identificar o estágio caro, com menos consultas de diagnóstico.

## Custo que permanece quando a IA está desligada

O caminho sem IA e sem Temporal já pula os dispatches compute de reconstrução/composição. Ainda faz a captura WGC, uma cópia de textura para a textura própria do AUA1 e um desenho em tela cheia no overlay. Além disso, a nitidez acima de 0% executa quatro leituras adicionais de vizinhança por pixel de saída, além da amostra principal. Em 1920×1080 a 60 Hz, são aproximadamente 622 milhões de instruções de amostragem de textura por segundo no limite teórico de 5 amostras por pixel (o cache reduz o tráfego efetivo de memória). Isso torna a nitidez um alvo concreto de teste quando o usuário compara IA desligada.

## Custo dos modos de IA

- **Leve:** dois dispatches convolucionais; o primeiro produz dois buffers de 4 canais e o segundo combina esses recursos para gerar um resíduo de luminância em escala 2×.
- **Alta:** três dispatches convolucionais, com intermediários Texture2DArray de quatro slices em FP16. É naturalmente mais cara; o estágio adicional e as matrizes maiores aumentam instruções e tráfego.
- **Composição:** atualmente cs_temporal é executado sempre que IA ou Temporal está ligado, inclusive quando Temporal está desligado. Essa etapa opera na resolução final do monitor. É um candidato importante à próxima otimização, mas fundi-la ao pixel shader exige medir a qualidade da nitidez e o número de amostras; uma fusão ingênua pode trocar um dispatch por mais leituras por pixel e ficar mais lenta.
- **Temporal:** estima movimento por busca local nos pixels capturados, sem vetores reais do motor. A estimativa e a composição adicionam custo e podem ser desligadas independentemente.

## Limites da reconstrução atual

Os modelos são redes convolucionais espaciais pequenas e geram um resíduo de luminância de um canal; não fazem segmentação semântica de vegetação/objetos e não recebem profundidade, jitter subpixel, exposição nem motion vectors do jogo. O modelo Alta tem mais capacidade que Leve, mas isso não equivale à arquitetura temporal integrada do DLSS. Os pesos devem ser avaliados com capturas reais de jogos e conjuntos de validação separados. PSNR em fotos genéricas e HUD sintético não comprova reconstrução de vegetação ou detalhes distantes.

## Próxima etapa de IA sem sacrificar os modos que já estão visualmente aprovados

1. Medir o tempo GPU de captura, rede, composição e desenho com a RX 560, e comparar com IA/Temporal/nitidez em zero.
2. Otimizar a etapa de composição IA-only sem alterar o resultado visual nos modos com Temporal; aceitar a fusão apenas se reduzir tempo GPU medido e passar comparação de imagem.
3. Evoluir o treino para cenas reais com vegetação fina, cercas, cabos, folhagem distante, sombras e HUDs variados. Separar por jogo/cena entre treino e validação; manter os pesos atuais até os candidatos vencerem em cenas não vistas.
4. Só então avaliar uma rede multiescala ou temporal mais capaz. Sem os dados auxiliares do motor, o objetivo realista é SR espacial/temporal aproximada, não paridade garantida com DLSS.

## Como validar a revisão

Comparar o mesmo jogo/cena, mesma resolução interna e mesma nitidez, com IA desligada, Leve e Alta; desligar ML online e Temporal durante a linha de base. Registrar FPS do jogo, frametime, GPU, VRAM, idade de captura, CPU envio, GPU ms e descartes. Uma melhora em FPS do AUA1 não basta: é necessário verificar que o frametime do jogo também melhora.


## Achados adicionais — cadência e sincronização

A leitura do caminho de execução mostrou que o timestamp `Direct3D11CaptureFrame.SystemRelativeTime` era usado apenas para calcular idade/intervalo; ele não controlava a cadência de apresentação. O modo chamado “Ritmo adaptativo” apenas aguardava o waitable object e limitava a fila do swap chain. O código, porém, chamava sempre `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`, que não sincroniza a imagem ao VBlank. Isso explica por que a opção não representava uma sincronização real com a atualização do monitor.

A revisão agora usa `Present(1, 0)` quando **VSync do monitor** está ligado e conserva `Present(0, DXGI_PRESENT_DO_NOT_WAIT)` como modo imediato opcional. Também usa um fence D3D11.4 com evento Win32 para acordar a thread quando o trabalho GPU termina; a query `D3D11_QUERY_EVENT` é mantida como fallback para drivers sem essa interface.

Foi identificado ainda um erro objetivo: depois que o gate GPU foi reduzido para `std::array<Slot, 1>`, `pendingCount()` continuou somando `slots_[0]` e `slots_[1]`. Essa leitura excedia o array e foi substituída por uma iteração sobre os slots válidos.

### Limite da conclusão

Esses achados demonstram defeitos no controle de apresentação e uma leitura fora dos limites; não provam, sem medição na RX 560, que sejam a única causa da sensação de travamento. A API WGC entrega frames do compositor, não o evento nativo de apresentação do jogo. A sincronização introduzida alinha o overlay ao VBlank, mas não sincroniza o pipeline interno do jogo nem elimina cadência irregular quando o FPS do jogo não se divide pelo refresh do monitor.
