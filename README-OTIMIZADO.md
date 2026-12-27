# AUA1 — notas de implementação e validação

## Sincronização e apresentação

A captura agora é retirada da fila do Windows Graphics Capture primeiro. Quando o VSync do AUA1 está marcado, a espera no `GetFrameLatencyWaitableObject` ocorre depois que há um frame (ou atualização visual) pronto e antes de iniciar os comandos GPU daquele frame. Não há uma segunda espera imediatamente antes de `Present`. Isso evita bloquear a aquisição da captura atrás da fila de apresentação e segue a ordem recomendada para swap chains com frame-latency waitable object.

No modo sem VSync, o aplicativo não aguarda o objeto de latência. O tearing só é habilitado quando `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)` confirma suporte, e a flag de apresentação só é passada com `SyncInterval == 0`.

A taxa nominal do monitor é obtida por `EnumDisplaySettingsW`. Os contadores exibem separadamente frames retirados da captura, frames processados e chamadas `Present` bem-sucedidas (submissões à swap chain, não scanout físico). Consultas `D3D11_QUERY_TIMESTAMP` com `D3D11_QUERY_TIMESTAMP_DISJOINT` medem, sem bloquear, cópia, movimento, inferência, composição e desenho do overlay. O estágio Captura mede a cópia de textura, não a espera WGC; o estágio Desenho termina antes de `Present`. Nenhum deles mede scanout ou latência ponta a ponta.

## Interface e preferências

A interface Win32 mantém as dependências existentes e adiciona tema escuro/claro. As preferências de resolução, nitidez, IA, contador, Temporal, VSync e tema são persistidas em `%LOCALAPPDATA%\\AUA1\\settings.ini`.

## Treinamento

`tools/train_advanced.py` faz fine-tuning das arquiteturas residuais Leve e Alta existentes, com degradações de imagem variáveis, augmentation, máscara de HUD sintético e validação separada por arquivo. `tools/fetch_reference_dataset.py` baixa referências abertas 1080p/1440p/alta resolução sob demanda e gera um manifesto de licença/atribuição.

Os pesos atuais foram ajustados localmente com fotografias de demonstração e HUD sintético: Leve +0,083 dB ponderado / proxy HUD +0,108 dB (PSNR geral -0,009 dB); Alta +0,065 dB ponderado / proxy HUD +0,075 dB, em validação interna. Nenhum desses valores é benchmark de jogo real.

A implementação do treinador Alta também reproduz a normalização de entrada `[-1, 1]` presente no shader, coberta por teste automatizado.

O modelo continua sendo de luminância. O shader inclui uma heurística de contornos orientados para preservar linhas finas e HUD-like, mas isso não é segmentação nem detecção semântica de HUD. O AUA1 também não recebe vetores de movimento verdadeiros do motor do jogo, diferentemente de uma integração nativa de super-resolução temporal.

## O que não foi validado

Não foi possível baixar/treinar com o dataset externo de jogos neste ambiente e não foram executados benchmarks em uma RX 560 ou outra GPU. O ajuste dos pesos internos foi feito com imagens fotográficas de demonstração e HUD sintético. A compilação C++/HLSL depende do runner Windows com MSVC, Windows SDK e FXC. A estabilidade visual, a cadência de apresentação e o custo de GPU ainda precisam ser verificados com jogos reais.


## Aprendizado online opcional

A interface tem a opção **Machine Learning online (beta)**, desligada por padrão. A cada 120 frames, um compute shader produz uma amostra 32×32; uma fila de readback assíncrona e limitada entrega a amostra a uma thread separada. Um micro-modelo atualiza lentamente um perfil por executável para adaptar ganho neural, proteção de contornos HUD-like, confiança temporal e limite do resíduo. Se todos os slots estiverem ocupados, a amostra é descartada: o render não espera pelo treinador.

Os perfis ficam em `%LOCALAPPDATA%\AUA1\profiles`. Esse mecanismo não modifica os pesos convolucionais da rede principal, porque não existe uma referência HR do jogo para supervisionar essa atualização. É um adaptador online com pseudo-rótulos baseados em estatísticas visuais, experimental e sem garantia de melhoria em todo jogo.
