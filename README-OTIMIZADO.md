# AUA1 — notas de implementação e validação

## Sincronização, fila e diagnóstico de quadros

A versão anterior já apresentava com intervalo zero, mas não limitava explicitamente o trabalho GPU pendente. Em jogos nos quais a captura chega mais rápido do que a reconstrução termina, isso podia acumular trabalho e aumentar a idade visual do frame. Agora o overlay usa `Present(0, DXGI_PRESENT_DO_NOT_WAIT)` e deixa o compositor do Windows compor a janela. Quando o driver aceita, a swap chain flip-model é criada com `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` e limite de latência de 1 frame; se a criação opcional falhar, o app tenta uma swap chain flip-model sem esse sinalizador. O app não espera o objeto de latência: a sincronização de VSync continua a cargo do jogo, conforme o aviso da interface.

Foi adicionado um gate de submissão com uma consulta `D3D11_QUERY_EVENT`. Antes de processar outra captura, o app consulta a conclusão sem bloquear (`D3D11_ASYNC_GETDATA_DONOTFLUSH`); se o frame anterior ainda estiver na GPU, descarta a captura nova em vez de acumular trabalho atrasado. A fila foi reduzida para um único frame pendente. `Present` também usa `DXGI_PRESENT_DO_NOT_WAIT`; `DXGI_ERROR_WAS_STILL_DRAWING` vira uma atualização descartada, não um travamento do loop. Isso limita a fila, mas pode reduzir a taxa processada quando a GPU não acompanha a taxa do jogo.

Os diagnósticos agora mostram intervalo entre frames do compositor e idade da captura com `Direct3D11CaptureFrame.SystemRelativeTime`, fila GPU ocupada, frames descartados por captura substituída/pressão da GPU/Present e tempo de submissão CPU. `Captura`, `IA` e `Present` continuam sendo contadores distintos; `Present` representa submissões aceitas pela swap chain, não scanout físico. As consultas timestamp medem os estágios GPU, mas não a latência de ponta a ponta.

A detecção de foco aceita a janela principal, janelas proprietárias e outras janelas do mesmo processo do jogo, evitando ocultar o overlay ao abrir alguns popups internos. A configuração de captura não força mais um intervalo mínimo explícito de 1 ms.

A interface recomenda: **“⚠️ Recomendado: ativar o VSync dentro do jogo.”** A compatibilidade continua condicionada à captura WGC: usar janela ou janela sem bordas. Tela cheia exclusiva, conteúdo protegido, certos anti-cheats e alguns caminhos de apresentação podem impedir a captura; nenhum overlay externo consegue garantir suporte universal a todos os jogos/modos.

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


## Concorrência WGC/D3D11 e overhead

A frame pool usa `CreateFreeThreaded`, portanto sua atividade pode ocorrer em uma thread interna. O contexto imediato D3D11 é protegido por `ID3D11Multithread::SetMultithreadProtected(TRUE)` antes de ser fornecido ao WGC. O loop principal aguarda o evento de captura e mensagens da UI, com watchdog de 50 ms, e o profiler coleta timestamps em 1 de cada 4 frames para reduzir overhead de diagnóstico.
