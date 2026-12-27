# AUA1 — relatório de auditoria da revisão de compatibilidade

Data: 27/12/2026

## Escopo

- Revisão da sincronização entre Windows Graphics Capture (WGC), contexto D3D11, processamento e apresentação DXGI.
- Redução de trabalho pendente na GPU, coalescência de capturas antigas e menor overhead do loop/profiler.
- Instrumentação de idade/intervalo de captura e contadores de descarte separados.
- Preservação dos modelos Leve/Alta, dos pesos treinados, do HUD sintético e do ML online da versão recebida.

## Alterações principais

- Habilitada a proteção do contexto imediato com `ID3D11Multithread::SetMultithreadProtected(TRUE)` antes de compartilhar o dispositivo com a frame pool `CreateFreeThreaded`. D3D11 não protege o contexto imediato entre threads por padrão; a proteção tem algum custo por chamada, mas evita acesso concorrente não sincronizado.
- Gate GPU reduzido a **um único frame pendente** usando `D3D11_QUERY_EVENT` e `D3D11_ASYNC_GETDATA_DONOTFLUSH`. Capturas novas são descartadas se o frame anterior ainda não terminou.
- Swap chain usa `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`; `DXGI_ERROR_WAS_STILL_DRAWING` é contabilizado como descarte, sem espera bloqueante. A fila DXGI é limitada a um frame quando a flag waitable é aceita.
- Loop principal aguarda o evento WGC ou mensagens da UI com watchdog de 50 ms, em vez de polling de 4 ms.
- Profiling GPU reduzido para uma amostra a cada quatro frames. CPU submit continua medido a cada processamento.
- Capturas antigas substituídas durante a drenagem do frame pool, descartes por fila GPU cheia e recusas de `Present` agora têm contadores distintos.
- Mantidas as correções anteriores de foco de janelas pertencentes ao processo do jogo e seleção de recorte conforme dimensões reais da textura WGC.

## Verificações executadas

- `python -m py_compile train.py train_hq.py tools/*.py tests/*.py`: aprovado.
- `python -m unittest discover -s tests -v`: **27 testes aprovados**.
- Testes automatizados verificam a fila GPU limitada a um slot, o caminho não bloqueante de `Present`, proteção multithread WGC/D3D11, espera orientada por eventos, amostragem reduzida do profiler, timestamp WGC, descarte de capturas substituídas, foco de janelas do jogo e documentação das limitações de captura.
- Os pesos e a topologia neural foram preservados; esta revisão é focada em compatibilidade e cadência, não em retreinamento.

## Interpretação dos diagnósticos

- `idade` alta: a captura já chega atrasada do compositor ou a thread do app ficou sem processá-la a tempo.
- `descartes captura` alto: várias capturas chegam entre iterações e as intermediárias são substituídas pela mais recente.
- `descartes GPU` alto e fila `1/1`: o frame anterior ainda não concluiu; a GPU está limitando a taxa do AUA1.
- `descartes Present` alto: DXGI não aceitou algumas atualizações sem espera; pode haver pressão da swap chain/composição.
- `IA` muito abaixo de `Captura`: o AUA1 não está processando na mesma cadência da fonte.
- `Present` é submissão aceita pela swap chain, não contagem de scanout físico do monitor. A idade aqui termina no momento em que o frame é processado; não mede latência total até o pixel.

## Limitações e validação pendente

O uso recomendado continua sendo janela ou janela sem bordas. Windows Graphics Capture pode ser bloqueado ou produzir resultados diferentes em tela cheia exclusiva, conteúdo protegido, alguns anti-cheats, aplicações elevadas com integridade diferente e caminhos específicos de apresentação. Portanto, não é possível garantir literalmente qualquer jogo usando captura externa por janela.

Este ambiente é Linux e não dispõe de MSVC, Windows SDK, FXC nem de sessão DXGI real. Não foi possível compilar o executável Windows, validar bytecode HLSL, reproduzir Watch Dogs 2/Subnautica, ou medir FPS/frame pacing/VRAM na RX 560. O workflow `.github/workflows/build.yml` precisa concluir o build em runner Windows. A eficácia em jogos reais só pode ser confirmada no PC de destino.

A revisão não baixa datasets externos nem altera pesos. O treinamento anterior usou amostras locais e HUD/miras sintéticos; não foram incorporados screenshots reais de jogos.
