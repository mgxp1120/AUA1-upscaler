# AUA1 — notas de implementação e validação

## Sincronização e apresentação

O AUA1 não aplica VSync próprio ao overlay. A versão anterior esperava o `GetFrameLatencyWaitableObject` e apresentava com `Present(1)`, criando uma segunda cadência de sincronização independente da cadência do jogo. Essa espera foi removida. O overlay apresenta a captura mais recente com `Present(0, 0)` e deixa o compositor do Windows compor a janela transparente, sem solicitar tearing explícito nem impor outro intervalo vertical.

A interface mostra: **“⚠️ Recomendado: ativar o VSync dentro do jogo.”** Essa é uma recomendação, não uma configuração controlada pelo AUA1. A compatibilidade final ainda depende de como cada jogo apresenta seus frames e de o jogo estar em modo janela/janela sem bordas.

A taxa nominal do monitor é obtida por `EnumDisplaySettingsW`. Os contadores exibem separadamente frames retirados da captura, frames processados e chamadas `Present` bem-sucedidas (submissões à swap chain, não scanout físico). Consultas `D3D11_QUERY_TIMESTAMP` com `D3D11_QUERY_TIMESTAMP_DISJOINT` medem, sem bloquear, cópia, movimento, inferência, composição e desenho do overlay. O estágio Captura mede a cópia de textura, não a espera WGC; o estágio Desenho termina antes de `Present`. Nenhum deles mede scanout ou latência ponta a ponta.

## Interface e preferências

A interface Win32 mantém as dependências existentes e adiciona tema escuro/claro. As preferências de resolução, nitidez, IA, contador, Temporal e tema são persistidas em `%LOCALAPPDATA%\\AUA1\\settings.ini`.

## Treinamento

`tools/train_advanced.py` faz fine-tuning das arquiteturas residuais Leve e Alta existentes, com degradações de imagem variáveis, augmentation, máscara de HUD sintético e validação separada por arquivo. `tools/fetch_reference_dataset.py` baixa referências abertas 1080p/1440p/alta resolução sob demanda e gera um manifesto de licença/atribuição.

Os pesos atuais foram ajustados localmente com 20 imagens de referência do `scikit-image` e HUD/miras sintéticos: Leve +1,644 dB ponderado / proxy HUD +1,863 dB / PSNR geral +0,498 dB; Alta +0,106 dB ponderado / proxy HUD +0,130 dB / PSNR geral +0,028 dB, em validações internas separadas. Nenhum desses valores é benchmark de jogo real.

A implementação do treinador Alta também reproduz a normalização de entrada `[-1, 1]` presente no shader, coberta por teste automatizado.

O modelo continua sendo de luminância. O shader inclui uma heurística de contornos orientados para preservar linhas finas e HUD-like, mas isso não é segmentação nem detecção semântica de HUD. O AUA1 também não recebe vetores de movimento verdadeiros do motor do jogo, diferentemente de uma integração nativa de super-resolução temporal.

## O que não foi validado

Não foi possível baixar/treinar com o dataset externo de jogos neste ambiente e não foram executados benchmarks em uma RX 560 ou outra GPU. O ajuste dos pesos internos foi feito com imagens fotográficas de demonstração e HUD sintético. A compilação C++/HLSL depende do runner Windows com MSVC, Windows SDK e FXC. A estabilidade visual, a cadência de apresentação e o custo de GPU ainda precisam ser verificados com jogos reais.


## Aprendizado online opcional

A interface tem a opção **Machine Learning online (beta)**, desligada por padrão. A cada 120 frames, um compute shader produz uma amostra 32×32; uma fila de readback assíncrona e limitada entrega a amostra a uma thread separada. Um micro-modelo atualiza lentamente um perfil por executável para adaptar ganho neural, proteção de contornos HUD-like, confiança temporal e limite do resíduo. Se todos os slots estiverem ocupados, a amostra é descartada: o render não espera pelo treinador.

Os perfis ficam em `%LOCALAPPDATA%\AUA1\profiles`. Esse mecanismo não modifica os pesos convolucionais da rede principal, porque não existe uma referência HR do jogo para supervisionar essa atualização. É um adaptador online com pseudo-rótulos baseados em estatísticas visuais, experimental e sem garantia de melhoria em todo jogo.
