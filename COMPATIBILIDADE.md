# Compatibilidade — revisão do AUA1

Esta revisão prioriza sincronização do WGC/D3D11, baixa latência e diagnóstico. Os modelos e pesos Leve/Alta foram mantidos sem retreinamento nesta etapa.

## O que mudou

- O callback `CreateFreeThreaded` da WGC apenas sinaliza `frameEvent`; cópias, dispatches, queries e desenho usam o contexto imediato na mesma thread principal. A proteção `ID3D11Multithread` foi removida porque não havia chamadas concorrentes ao contexto e ela adicionava uma seção crítica a cada chamada D3D11.
- O loop é orientado pelo evento da captura WGC e mensagens da interface. Um timeout de 50 ms verifica foco/minimização sem polling fixo de 4 ms.
- O AUA1 permite apenas um frame pendente no gate GPU (um slot; a versão anterior tinha dois slots). Se a GPU não concluiu o anterior, a captura mais nova é descartada em vez de aumentar a latência com uma fila.
- O profiler GPU coleta timestamps em 1 de cada 8 frames para diminuir o custo das medições.
- O status separa capturas intermediárias substituídas, descartes porque a GPU ainda está ocupada e recusas de apresentação pelo DXGI.
- O overlay sempre apresenta com intervalo zero e `DXGI_PRESENT_DO_NOT_WAIT`: não cria um segundo relógio de VSync sobre o jogo.
- A opção `Ritmo adaptativo` usa o waitable object da swap chain para limitar a fila a um frame sem esperar o VSync do overlay. Se `Present` for recusado com `DXGI_ERROR_WAS_STILL_DRAWING`, o token local é liberado para aguardar o próximo sinal, em vez de repetir tentativas imediatas. Se um driver entregar um handle que não sinaliza em 250 ms, o AUA1 desativa apenas esse gate e continua com apresentação não bloqueante.

## Como interpretar o status

| Campo | O que indica |
|---|---|
| `Captura` | Frames que o AUA1 retirou do frame pool WGC por segundo. |
| `intervalo` | Intervalo médio suavizado entre os timestamps do compositor. |
| `idade` | Tempo entre o timestamp WGC e o instante em que o AUA1 processa a captura. Não é a latência até a tela. |
| `IA` | Frames de captura que passaram pelo processamento do AUA1 por segundo. |
| `Present` | Submissões aceitas pela swap chain por segundo, não o scanout físico do monitor. |
| `fila GPU 0/1` | Se a consulta do único frame enviado anteriormente já concluiu. |
| `descartes captura` | Capturas antigas substituídas por uma captura mais nova enquanto o pool era drenado. |
| `descartes GPU` | Capturas descartadas porque o frame anterior ainda não havia terminado na GPU. |
| `descartes Present` | Atualizações recusadas pelo DXGI porque não poderia apresentá-las sem espera. |
| `GPU ms` | Tempo aproximado por etapa GPU; amostragem 1/4 de frames. |
| `CPU envio` | Tempo CPU gasto preparando/submetendo o frame atual. |

## Sequência de teste sugerida

1. Use janela sem bordas ou janela normal. Teste primeiro com o VSync do jogo desligado e o `Ritmo adaptativo` ligado; depois compare com o VSync do jogo ligado.
2. Para separar o custo da IA do custo de captura/apresentação, faça uma rodada com IA desligada, Temporal desligado e ML desligado.
3. Depois repita com IA Leve; só então ligue ML e compare. Alta deve ser testada por último.
4. Anote as três linhas de status durante uma cena movimentada e outra parada. Se `descartes GPU` subir continuamente e `IA` ficar bem abaixo de `Captura`, a GPU não está acompanhando o custo de reconstrução. Se `idade` já vier alta mesmo com IA desligada, o gargalo está antes da rede neural (captura/composição/janela).

## Limitações reais

WGC não garante captura de tela cheia exclusiva, conteúdo protegido, alguns anti-cheats, janelas com níveis de integridade diferentes ou todo modo de apresentação. Uma captura externa não recebe vetores de movimento do motor, não controla a fila interna do jogo e não consegue prometer compatibilidade literal com todo título.

Esta revisão foi validada com testes Python e inspeção estática do C++/HLSL, mas não foi compilada com MSVC/FXC nem executada no Windows neste ambiente Linux. O build do GitHub Actions e o teste prático de WD2/Subnautica continuam necessários.
