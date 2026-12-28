# Correções de estabilidade — AUA1

## Correções nesta revisão

- O overlay inicia com alfa global zero e só fica opaco depois de um `Present` bem-sucedido. Isso evita que o conteúdo indefinido do backbuffer cubra o jogo durante a inicialização ou retomada de foco.
- A retomada após perda de foco volta a deixar o overlay transparente e invalida o histórico temporal até receber uma captura nova.
- A espera pela latência da swap chain usa fatias curtas de 2 ms. O loop principal pode bombear mensagens entre as esperas; mensagens Win32 não são confundidas com a sinalização do objeto DXGI.
- Se já houver um frame pendente, o loop não espera desnecessariamente pelo evento de captura antes de processá-lo.
- O despacho do shader de movimento recebe as dimensões completas da imagem. `run()` converte essas dimensões em grupos 8x8; antes, o chamador passava dimensões já divididas por oito, causando subdespacho e deixando blocos do mapa de movimento sem atualização.
- `Present` trata `DXGI_STATUS_OCCLUDED` separadamente e só contabiliza apresentações bem-sucedidas.
- O handle do evento de captura é fechado na saída do aplicativo.

## Limites de validação

Os testes Python do treinador foram executados neste ambiente. A compilação C++/HLSL, a execução do Windows Graphics Capture, o comportamento do DXGI em VSync e a validação visual precisam ser confirmados em Windows com a GPU e o monitor de destino. Este pacote não declara esses testes como aprovados.


## Revisão de sincronização — 27/12/2026

- Corrigido o acesso fora dos limites em `GpuFrameGate::pendingCount()`: a versão de um slot lia `slots_[1]`. A contagem agora percorre somente os slots existentes.
- O checkbox foi renomeado para **VSync do monitor**. Ligado, usa `Present(1, 0)`; desligado, usa apresentação imediata não bloqueante. A antiga opção chamava-se “Ritmo adaptativo”, mas não sincronizava o VBlank e era uma descrição incorreta.
- A conclusão do trabalho GPU usa D3D11.4 fence + evento, quando disponível. O loop inclui o evento junto aos eventos WGC/DXGI. Em drivers sem suporte, usa a query assíncrona com polling de 2 ms quando existe trabalho pendente.
- A fila de trabalho permanece limitada a um frame para privilegiar a captura mais recente em vez de acumular latência.
- Os testes agora verificam a contagem dentro dos limites, o caminho de VSync selecionado e a disponibilidade do fallback de query.

## O que esta correção não afirma

O timestamp WGC mede o horário em que o compositor renderizou a captura. O AUA1 não recebe o relógio interno do jogo nem o evento de `Present` original. Portanto, sincronizar o overlay ao VBlank não cria uma relação um a um com os frames do jogo e não garante que 50 FPS se tornem perfeitamente uniformes em 72 Hz. O teste visual e o frametime do jogo ainda precisam ser medidos no PC de destino.
