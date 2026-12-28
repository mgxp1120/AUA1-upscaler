# AUA1 — notas de implementação e validação

## Sincronização, fila e diagnóstico

O nome anterior **“Ritmo adaptativo”** era enganoso: o app sempre usava `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`, e o waitable object apenas limitava a profundidade da fila do swap chain. A atualização agora chama `Present(1, 0)` quando **VSync do monitor** está marcado (padrão), sincronizando o overlay ao VBlank. Com a opção desmarcada, permanece o modo imediato não bloqueante `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`.

A swap chain flip-model usa `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` e `SetMaximumFrameLatency(1)` quando suportado. Esse objeto limita apresentações enfileiradas; não é o relógio de VBlank. A fila de processamento GPU também fica limitada a um frame para descartar capturas antigas em vez de acumular latência.

Quando disponíveis, `ID3D11Device5` e `ID3D11DeviceContext4` permitem criar um `ID3D11Fence` e registrar um evento Win32 em `SetEventOnCompletion`. O evento entra no loop de mensagens, acordando-o assim que o trabalho GPU termina. Se a interface não estiver disponível ou a configuração do fence falhar, o fallback mantém `D3D11_QUERY_EVENT` com polling de 2 ms enquanto existe trabalho pendente.

Foi corrigido um erro de limite introduzido na versão anterior: `GpuFrameGate` possuía `std::array<Slot, 1>`, mas `pendingCount()` lia `slots_[1]`. A contagem agora percorre apenas os elementos existentes.

O painel mostra intervalo/idade WGC, capturas substituídas, adiamentos por GPU ocupada e recusas Present. `Present/s` é o número de submissões aceitas pela swap chain, não o número de frames únicos do jogo nem o scanout físico do monitor.

## O que a sincronização consegue e o que não consegue

O callback WGC apenas sinaliza `frameEvent`; a thread principal drena a frame pool até o frame mais recente e usa o timestamp `SystemRelativeTime` para diagnóstico. A sincronização VSync do overlay alinha a apresentação ao monitor, mas o AUA1 não intercepta o `Present` do jogo e não conhece seus timestamps internos. Quando FPS do jogo e refresh do monitor não têm uma cadência divisível, alguns refreshes podem repetir a captura mais recente. Não se deve chamar isso de sincronização nativa com o jogo.

O timestamp WGC é o QPC do momento em que o compositor renderizou a captura. A idade exibida não representa latência total até o pixel do monitor.

## IA e conteúdo do repositório

Os pesos Leve/Alta e a topologia neural foram preservados nesta revisão. Leve usa duas etapas convolucionais; Alta usa três e intermediários FP16. Temporal estima movimento por pixels capturados, sem vetores reais do motor. ML online é um controlador de parâmetros de composição com pseudo-rótulos, não um retreinamento da rede convolucional.

O dataset interno de treinamento usa imagens de demonstração e HUD/miras sintéticos; não contém screenshots reais de gameplay. Os relatórios PSNR são métricas desse conjunto e não comprovam melhoria visual em jogos específicos. Os scripts `tools/train_advanced.py`, `tools/train_game_dataset.py` e `tools/train_numpy.py` produzem/ajustam candidatos; pesos de produção só devem ser promovidos após validação separada e inspeção visual.

## Validação

A suíte Python e o build MSVC/FXC executam no GitHub Actions em Windows. O build não substitui o teste DXGI/WGC e o benchmark da RX 560. A revisão precisa ser comparada em uma mesma cena com VSync do monitor ligado/desligado, IA desligada/Leve/Alta e Temporal isolado. Registrar frametime do jogo, Captura, IA, Present, idade, fila e descartes.
