# AUA1 — relatório de auditoria desta revisão

Data: 27/12/2026

## Escopo

- Remoção da sincronização VSync própria do overlay e simplificação da apresentação DXGI.
- Aviso da interface para ativar VSync dentro do jogo, em vez de tentar sincronizá-lo pelo AUA1.
- Treinador avançado, amostragem HUD, geração de miras sintéticas e pesos Leve/Alta.
- Suite automatizada, layout HLSL exportado e workflow Windows de compilação.

## Verificações executadas

- `python -m py_compile train.py train_hq.py tools/*.py tests/*.py`: aprovado.
- `python -m unittest discover -s tests -v`: **17 testes aprovados**.
- Testes adicionais verificam que o overlay usa `Present(0, 0)`, não cria nem espera `GetFrameLatencyWaitableObject`, e apresenta o aviso de VSync do jogo.
- Testes de treino verificam a presença da máscara da mira central, a coleção ampliada de imagens locais e o round-trip de pesos Leve/Alta para HLSL.
- Os formatos de exportação e a normalização da Alta continuam cobertos pelos testes existentes.
- A validação interna promoveu os novos pesos Leve e Alta; o relatório com métricas e parâmetros fica em `TRAINING_REPORT.md` e `artifacts/advanced_training_summary.json`.
- A revisão não altera a topologia de inferência nem adiciona novo passe compute por frame.

## Sincronização

O AUA1 não mantém mais um relógio VSync próprio para o overlay. Foram removidos o flag `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, a espera do handle de latência e o `Present(1)`. A apresentação usa `Present(0, 0)`, sem solicitar tearing explicitamente; a janela continua sendo composta pelo Windows. A interface mostra a recomendação para ativar VSync nas opções do jogo. Configurações VSync legadas em `settings.ini` são ignoradas.

## Limites

Este ambiente é Linux e não dispõe de MSVC, Windows SDK, FXC nem uma sessão DXGI real. Portanto, não foi possível compilar o executável Windows, validar o bytecode HLSL gerado, reproduzir WD2/Subnautica, ou medir FPS, pacing, tearing e VRAM na RX 560. O workflow `.github/workflows/build.yml` ainda precisa concluir o build no runner Windows, e a compatibilidade deve ser confirmada no PC/jogo de destino.

A tentativa de baixar quatro referências abertas falhou por indisponibilidade de DNS/rede. O treino efetivo usou amostras `scikit-image` e HUD/miras sintéticos; não houve screenshots reais de jogos. Os resultados numéricos não são benchmarks reais.
