# AUA1 — notas de implementação e validação

## Sincronização e apresentação

A captura agora é retirada da fila do Windows Graphics Capture primeiro. Quando o VSync do AUA1 está marcado, a espera no `GetFrameLatencyWaitableObject` ocorre depois que há um frame (ou atualização visual) pronto e antes de iniciar os comandos GPU daquele frame. A espera usa `MsgWaitForMultipleObjects` com timeout curto e retorno ao loop de mensagens, sem bloquear indefinidamente a interface. Não há uma segunda espera imediatamente antes de `Present`. Isso evita bloquear a aquisição da captura atrás da fila de apresentação e segue a ordem recomendada para swap chains com frame-latency waitable object.

No modo sem VSync, o aplicativo não aguarda o objeto de latência. O tearing só é habilitado quando `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)` confirma suporte, e a flag de apresentação só é passada com `SyncInterval == 0`.

A taxa de atualização é consultada pela configuração ativa de displays do Windows (`QueryDisplayConfig`), preservando valores fracionários quando disponíveis, com fallback para `EnumDisplaySettingsW`. O cálculo dos FPS usa `QueryPerformanceCounter`. O mapa de movimento armazena deslocamento, confiança fotométrica e erro por bloco; a composição reprojeta o histórico e o valida em YCoCg antes de misturá-lo. O histórico em RGBA16F reduz a quantização entre frames. Os contadores exibem separadamente frames retirados da captura, frames processados, chamadas `Present` bem-sucedidas e frames descartados/substituídos para manter a latência baixa (submissões à swap chain, não scanout físico). Consultas `D3D11_QUERY_TIMESTAMP` com `D3D11_QUERY_TIMESTAMP_DISJOINT` medem, sem bloquear, cópia, movimento, inferência, composição e desenho do overlay. O estágio Captura mede a cópia de textura, não a espera WGC; o estágio Desenho termina antes de `Present`. Nenhum deles mede scanout ou latência ponta a ponta.

## Interface e preferências

A interface Win32 mantém as dependências existentes e adiciona tema escuro/claro. As preferências de resolução, nitidez, IA, contador, Temporal, VSync e tema são persistidas em `%LOCALAPPDATA%\\AUA1\\settings.ini`.

## Treinamento

`tools/train_game_dataset.py` treina apenas a arquitetura residual Leve já consumida pelos shaders existentes. As imagens de referência são reduzidas 2× usando média de área. Quando há múltiplas pastas de captura, treino e validação são separados por pasta inteira para reduzir vazamento de frames correlacionados; em datasets planos, a separação continua sendo por arquivo. O script exporta um HLSL candidato e um relatório JSON. Os pesos oficiais são preservados.

O modelo continua sendo de luminância. Heurísticas de borda do shader são proteções locais; não devem ser descritas como detecção semântica de objetos ou de HUD. A nova etapa temporal é inspirada em princípios gerais de upscalers temporais modernos, mas utiliza fluxo óptico aproximado a partir da imagem final, não vetores/depth fornecidos pelo motor do jogo.

## O que não foi validado

Não foram retreinados os pesos oficiais, não foi fornecido dataset real de jogos e não foram executados benchmarks em uma RX 560 ou outra GPU. A compilação C++/HLSL depende do runner Windows com MSVC, Windows SDK e FXC. A estabilidade visual, a cadência de apresentação e o custo de GPU ainda precisam ser verificados com jogos reais. O build Windows/FXC não foi executado neste ambiente Linux; a alteração da composição temporal e a consulta fracionária do refresh precisam passar pelo workflow Windows antes de serem consideradas integradas em uma release.

## Referências de arquitetura

A revisão adota princípios gerais observáveis em upscalers temporais modernos — histórico reprojetado, avaliação de confiança e rejeição de amostras divergentes — sem copiar modelos proprietários. O DLSS 4.5 documenta uma arquitetura transformer de segunda geração e maior contexto temporal. O FSR Upscaling 4.1.2 documenta uma integração ML baseada em HLSL CS 6.6 para DirectX 12 ou SPIR-V 1.5 para Vulkan, com vetores de movimento fornecidos pela aplicação e distribuição assinada. A base AUA1 continua em D3D11 / SM5 por compatibilidade; por isso, o fluxo de movimento é estimado na imagem capturada e tem limitações diferentes das integrações nativas.

- NVIDIA: https://developer.nvidia.com/blog/nvidia-dlss-4-5-delivers-super-resolution-upgrades-and-new-dynamic-multi-frame-generation/
- AMD GPUOpen: https://gpuopen.com/manuals/fsr_sdk/techniques/super-resolution-ml/

### Treinamento candidato e interpretação das métricas

O script `tools/train_game_dataset.py` treina apenas um candidato compatível com a rede Leve. A validação atual mede erro de **predição do resíduo de luminância** em arquivos/cenas retidos; os valores em dB não representam PSNR da imagem reconstruída completa. A aprovação de um candidato exige comparação visual e avaliação do pipeline completo no jogo. Os pesos de produção não são sobrescritos pelo treinamento.
