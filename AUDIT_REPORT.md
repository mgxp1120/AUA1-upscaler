# AUA1 — relatório de auditoria da sincronização

Data: 27/12/2026

## Escopo da revisão

Foram examinados o executável C++/D3D11, shaders HLSL, controlador de ML online, pesos embarcados e backups, scripts e testes de treinamento, workflow CI, CMake, documentação e inventário de dados/artefatos.

## Achados confirmados no código

1. **A opção de sincronização não sincronizava com VBlank.** O controle chamado “Ritmo adaptativo” habilitava a espera no waitable object e limitava a fila, mas a chamada de apresentação permanecia `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`. No modelo flip, esse intervalo zero não sincroniza a apresentação ao VBlank. Agora o modo ligado chama `Present(1, 0)`; o modo desligado conserva a apresentação imediata.
2. **A fila de apresentação e a cadência do jogo eram conceitos misturados.** `SetMaximumFrameLatency(1)` e o waitable object limitam quantos frames podem ficar enfileirados; não são um relógio de VBlank. A interface passou a se chamar “VSync do monitor” e a documentação separa esses papéis.
3. **O gate de GPU tinha uma leitura fora do array.** Após reduzir os slots para `std::array<Slot, 1>`, `pendingCount()` continuava a acessar `slots_[1]`. A função agora percorre o array e há teste específico para impedir regressão.
4. **A thread descobria a conclusão da GPU por polling.** Com uma única query em voo, a verificação a cada 8 ms poderia atrasar a retomada em até quase esse intervalo. Foi introduzido sinal por D3D11.4 fence + evento Win32, que acorda o loop; drivers sem essa interface continuam usando `D3D11_QUERY_EVENT` e polling de 2 ms apenas quando há trabalho à espera.
5. **O timestamp WGC não participava do agendamento.** `SystemRelativeTime` era calculado para idade/intervalo, mas não era usado para sincronizar apresentação. O novo modo usa VBlank do monitor, enquanto a captura continua dirigida por eventos WGC e drenada para a mais recente.

## Outras áreas revisadas

- Pipeline de runtime: WGC, cópia de textura, resize e alocação lazy, compute shaders, profiler GPU, apresentação DXGI, cursor/HUD, loop de mensagens, foco da janela, início/parada, perda de dispositivo e persistência de configurações.
- HLSL: busca de movimento, convoluções Leve/Alta, composição/resíduo, proteção heurística HUD-like e shader de nitidez.
- ML online: captura 32×32, readback assíncrono limitado, worker CPU, pseudo-rótulos e persistência por jogo.
- Treinamento: scripts PyTorch/NumPy, dataset e validação holdout por arquivo; artefatos candidatos e pesos originais/backups.
- Automação: CMake, FXC, workflow Windows, testes de frame pacing, shader e integração de treinamento.

Os pesos e as topologias da IA não foram alterados: não havia evidência de que retreinar a rede resolveria o defeito de sincronização.

## Limites importantes

O AUA1 usa Windows Graphics Capture. Ele recebe imagens do compositor, não os eventos internos de `Present` do jogo, motion vectors reais, profundidade ou jitter. Portanto, `Present(1,0)` sincroniza o overlay com o monitor, mas não faz o AUA1 conhecer a cadência exata do motor. Em taxas como 50 FPS num monitor de 72 Hz, a imagem mais recente pode ser repetida em alguns refreshes. Isso não é criação de frames adicionais.

`Present/s` conta chamadas de apresentação aceitas, não frames únicos do jogo nem scanout físico. O timestamp WGC é o QPC em que o compositor renderizou a captura; a idade exibida não é latência total até o pixel.

## Validação e próximos critérios

O workflow Actions deve compilar em Windows com MSVC/FXC e rodar os testes automáticos. Isso comprova compilação e invariantes de código, não comportamento visual ou ganhos de FPS na RX 560. Não foi possível medir Watch Dogs 2/Subnautica, frametime real, tearing, VRAM ou latência final nesta sessão.

No PC de destino, compare a mesma cena com VSync do monitor ligado/desligado, IA desligada/Leve/Alta e Temporal isolado. Registre frametime do jogo, Captura, IA, Present, idade, fila, capturas substituídas, adiamentos GPU e recusas Present. Só atribuir a melhora à correção depois desse teste.


## Evidência da captura enviada após a revisão #51

A captura enviada mostra no painel `intervalo 64,6 ms`, `IA 16/s`, `Present 16/s`, `CPU envio 0,44 ms`, enquanto os estágios GPU amostrados somam cerca de 2,5 ms. O overlay externo da mesma imagem indica o jogo perto de 59 FPS, GPU em torno de 98% e VRAM global próxima de 3,8/4,0 GB. Isso é compatível com a hipótese de que o pipeline WGC/DWM esteja recebendo imagens novas a aproximadamente 15,5 Hz enquanto o jogo continua submetendo mais frames, possivelmente sob pressão de GPU/memória. Não prova a causa: `Present/s` e `Captura` anteriores não eram suficientes para separar callback, lote de pool e nova imagem.

O painel anterior chamava a contagem de objetos retirados do pool de “Captura”, embora vários objetos pudessem ser intermediários substituídos antes do processamento. Também congelava `idade` no valor medido no instante do processamento. A telemetria nova separa callbacks WGC/s, frames drenados do pool/s, cadência de origem estimada por timestamp de todos os frames drenados do pool WGC, IA/s, Present/s, idade atualizada continuamente, tempo CPU da chamada Present e uso/budget local de memória atribuído ao processo AUA1.

O orçamento consultado via DXGI é **por processo**; não deve ser interpretado como a VRAM total do jogo ou da máquina. O tempo GPU por etapa também cobre apenas os comandos do AUA1, não o uso global da GPU. Para sustentar a conclusão, precisamos comparar callbacks WGC, intervalo de timestamp, tempo Present e uso do AUA1 em uma execução real.

Referências das APIs: `GraphicsCaptureSession.MinUpdateInterval` é uma configuração de intervalo mínimo, não uma taxa de captura garantida; `SystemRelativeTime` é o timestamp QPC do compositor. `IDXGIAdapter3::QueryVideoMemoryInfo` retorna uso e orçamento do processo, e a documentação avisa que exceder o orçamento pode causar stutter/paging.


## Evidência adicional do teste em Watch Dogs 2

A captura de tela do usuário mostra intervalo WGC de 64,6 ms, IA 16/s, Present 16/s, CPU envio 0,44 ms e tempos GPU do AUA1 somando aproximadamente 2,5 ms. O contador externo parece mostrar o jogo perto de 59 FPS, GPU em ~98% e memória global de vídeo em ~3,8/4,0 GB. O cenário é compatível com captura/composição do Windows entregando imagens novas em torno de 15,5 Hz, apesar de o jogo submeter mais quadros; a pressão de GPU/memória é uma hipótese plausível, ainda não comprovada.

A versão anterior do painel misturava o total de objetos drenados do frame pool com a cadência de imagens novas, e calculava idade apenas no instante do processamento. Isso podia mostrar `Captura 32` mesmo com intervalo de 64,6 ms (~15,5 novas/s) e deixar `idade 0,0` congelada. A telemetria nova separa callbacks WGC/s, objetos drenados do pool/s, cadência de origem por timestamps coletados em cada objeto antes da substituição, idade atualizada em tempo real, tempo CPU da chamada Present e uso/orçamento local de VRAM atribuído ao processo AUA1.

O dado `VRAM AUA1 proc` é uso e orçamento do processo, não a ocupação total de VRAM da máquina. Os tempos GPU em `GPU ms` também pertencem apenas ao AUA1; não incluem o jogo nem o compositor. Essa distinção impede concluir que a IA custa 2,5 ms no total da GPU.


## Análise da captura em cena com vegetação

A captura enviada mostra WGC eventos 29/s, pool 29/s, novos ~34,3/s, IA 20/s, Present 20/s, fila 1/1, 18 adiamentos GPU, cinco substituições, IA 0,96 ms, composição 0,35 ms, desenho 12,49 ms, CPU 0,43 ms, Present CPU 0,05 ms e uso local atribuído ao processo AUA1 de 61/3464 MB. Isso aponta para pressão no estágio GPU de desenho/apresentação, não para o custo da convolução neural: Leve está medido abaixo de 1 ms, enquanto o bloco de desenho supera 12 ms. A VRAM atribuída ao próprio AUA1 está muito abaixo do orçamento DXGI reportado; a telemetria não mostra que o AUA1 tenha esgotado seu orçamento local. O contador global de GPU/memória mostrado pela ferramenta externa é outro valor.

O shader final ps_sharp foi inspecionado. No caminho neural, mesmo quando sharp era zero, carregava o pixel central e quatro vizinhos em resolução de saída, calculava min/max e só então multiplicava a correção pela nitidez. Esse trabalho era desnecessário quando nitidez estava desligada. Com nitidez ativa, as leituras eram repetidas em toda a imagem 1920×1080. O jogo e o AUA1 compartilham a GPU, então a vegetação, que aumenta a carga de renderização do jogo, pode tornar esse custo extra mais visível.

A correção adiciona retorno antecipado no shader quando sharp efetivo é zero, eliminando as quatro leituras vizinhas. Também foi introduzido bypass adaptativo da nitidez adicional: aciona se desenho GPU >= 6 ms, pelo menos quatro adiamentos GPU na janela de diagnóstico ou idade da captura >= 55 ms; mantém a IA e seus pesos ativos; restaura após seis janelas consecutivas com desenho <= 3,5 ms, até um adiamento GPU e idade <= 45 ms. O painel mostra o estado. Isso reduz somente sharpening, não altera a rede de reconstrução.

### Interpretação e limites

O tempo de Present da CPU é 0,05 ms, então a evidência não aponta para uma chamada DXGI bloqueando a thread CPU. O valor desenho 12,49 ms é o intervalo GPU entre os timestamps que delimitam os comandos de desenho do overlay. Como timestamp queries medem o relógio da GPU e o aplicativo compartilha a GPU com o jogo, esse intervalo pode aumentar por concorrência e preempção de outro trabalho GPU; não é um benchmark isolado do pixel shader. A API de timestamp requer o par de timestamps e o resultado disjoint para conversão confiável ([documentação D3D11_QUERY](https://learn.microsoft.com/en-us/windows/win32/api/d3d11/ne-d3d11-d3d11_query)).

WGC recebe cerca de 29 eventos por segundo nesta captura e MinUpdate aparece como padrão. A propriedade GraphicsCaptureSession.MinUpdateInterval só está documentada para builds Windows 26100/28000; em versões sem essa interface, o aplicativo não consegue solicitar o intervalo menor por esse caminho. A frequência observada não prova que WGC seja a única causa ([documentação MinUpdateInterval](https://learn.microsoft.com/en-us/uwp/api/windows.graphics.capture.graphicscapturesession.minupdateinterval?view=winrt-28000)).


## Segunda intervenção após a captura com vegetação

A captura anterior mostrou que o bypass de nitidez já estava ativo, mas o estágio GPU de desenho subiu para 18,98 ms. A IA Leve permaneceu em 0,95 ms e a composição em 0,35 ms; Present na CPU ficou em 0,05 ms. Isso reforça que a rede neural não é o estágio dominante nesse cenário. O intervalo GPU de desenho inclui os comandos do overlay e pode sofrer contenção/preempção do jogo na GPU partilhada; não é uma medição isolada do pixel shader.

A segunda intervenção adapta a resolução do backbuffer DXGI do overlay para 85% ou 70% quando a pressão persiste. A captura WGC, as convoluções neurais e o histórico continuam com a dimensão lógica anterior; as viewports e os samples por UV normalizada fazem a saída neural ser rasterizada no backbuffer menor, que o DXGI estica para o HWND do monitor. As áreas de saída passam para aproximadamente 72% ou 49% dos pixels do modo 100%. O objetivo é diminuir o custo final de rasterização, não reduzir o custo da IA.

O controlador baixa uma etapa quando desenho GPU >= 8 ms, adiamentos GPU >= 8 ou idade >= 60 ms. Recupera uma etapa após oito janelas estáveis com desenho <= 5,5 ms, até um adiamento e idade <= 40 ms. A alteração de backbuffer só é tentada após a conclusão do trabalho GPU e disponibilidade do waitable object; se ResizeBuffers/RTV falhar, a aplicação tenta recriar/recuperar o buffer anterior e desativa novas tentativas nesta sessão.

Esta mudança tem compromisso visual: o upscaler mantém sua reconstrução lógica em 1080p, mas rasterizar a saída em 85%/70% pode suavizar detalhes finos. A qualidade final e a redução de tempo GPU precisam ser medidas na RX 560; não há benchmark local de hardware nesta auditoria.


## Instrumentação adicional após a captura em saída 70%

A captura mais recente mostra `saida auto 70%`, `desenho 0,18 ms`, IA 0,96 ms e composição 0,35 ms, mas IA/Present continuam em 16/s. WGC registra 26 eventos/s e a cadência por timestamp estima ~30/s, com idade de 52,5 ms. Há zero adiamentos GPU na janela, mas a fila aparece 1/1. Portanto, o custo GPU medido do desenho final caiu bastante após o backbuffer adaptativo, mas a taxa de processamento ainda não acompanha a cadência observada de captura. Isso demonstra que a resolução adaptativa reduziu o estágio que pretendia reduzir, mas não resolveu a limitação de cadência.

O contador anterior `adiamentos GPU` não cobre a espera pelo waitable object DXGI: o tick chama `swapSlotReady()` antes de `GpuFrameGate::tryBegin()`, de modo que, enquanto o slot não está disponível, a tentativa do gate nem acontece e o contador de adiamentos permanece zero. O painel agora mede independentemente o tempo de conclusão do gate (`gpuFrameGate.submit` até a primeira observação de conclusão), a duração/quantidade das esperas do frame-latency waitable object, timeouts fail-open e a origem dos despertares do loop (WGC, DXGI slot, fence GPU e timeout).

O próximo diagnóstico deve comparar `gate` e `slot`: gate alto com slot baixo aponta para espera/contensão da GPU; slot alto com gate baixo aponta para frame-latency pacing/DXGI; ambos baixos, com WGC baixo, aponta para a frequência de captura; todos baixos com IA FPS baixo sugere custo CPU/loop/outro ramo ainda não instrumentado. Os contadores são atualizados em janelas e ainda precisam de confirmação no computador do usuário.
