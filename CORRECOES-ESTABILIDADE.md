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
