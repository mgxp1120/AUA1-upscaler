# Compatibilidade e cadência — revisão de sincronização

Esta revisão trata separadamente a frequência das capturas WGC, a conclusão do trabalho GPU e a apresentação da sobreposição. A sincronização com o monitor não deve ser confundida com sincronização direta com o motor do jogo.

## Comportamento de apresentação

- **VSync do monitor ligado (padrão):** o AUA1 chama `Present(1, 0)`. O DXGI agenda o conteúdo do overlay para um VBlank do monitor.
- **VSync desligado:** o AUA1 chama `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`; a atualização é imediata e não espera o VBlank.
- Quando a swap chain suporta o recurso, `SetMaximumFrameLatency(1)` e o waitable object limitam a profundidade de apresentações enfileiradas. O waitable object não é, por si só, um sinal de VBlank.
- A fila de processamento GPU continua limitada a um frame. Capturas antigas são substituídas pela mais recente para não transformar falta de desempenho em latência crescente.

## Sinalização de conclusão GPU

- Em dispositivos que expõem `ID3D11Device5` e `ID3D11DeviceContext4`, o AUA1 cria um `ID3D11Fence`, registra `SetEventOnCompletion` e sinaliza o fence depois de submeter o desenho. O evento Win32 é incluído no loop de mensagens, acordando a thread quando o trabalho GPU termina.
- Se a interface/fence não estiver disponível ou a operação falhar, o código usa o `D3D11_QUERY_EVENT` existente. Nesse fallback, o loop consulta a query a cada 2 ms somente enquanto há trabalho esperando pela GPU.
- A consulta de conclusão não força `Flush` nem espera bloqueante pela GPU. O evento de fence é apenas um sinal de conclusão; o limite de um frame em voo permanece em vigor.

## Captura e sincronização com o jogo

O callback `CreateFreeThreaded` apenas sinaliza `frameEvent`. A thread principal drena o frame pool WGC até a captura mais recente, calcula a idade e intervalo por `SystemRelativeTime`, copia a textura, executa os passes opcionais e apresenta o resultado. O timestamp de WGC é o horário QPC em que o compositor renderizou o frame.

O AUA1 é uma sobreposição externa. Ele **não** intercepta o `Present` do jogo e não recebe os timestamps internos do motor, motion vectors, profundidade ou jitter. Por isso, VSync do monitor alinha a sobreposição ao refresh físico, mas não garante sincronização de fase um a um com a cadência interna do jogo. Quando o jogo produz 50 FPS num monitor de 72 Hz, a imagem mais recente pode ser repetida em alguns refreshes; isso é diferente de criar quadros novos.

## Diagnóstico de captura e orçamento de memória (telemetria nova)

A linha superior separa três medidas que não devem ser confundidas:

- **WGC eventos/s:** callbacks `FrameArrived` observados na thread interna do frame pool.
- **pool/s:** objetos `Direct3D11CaptureFrame` retirados por `TryGetNextFrame`. Pode contar frames intermediários que são substituídos antes do processamento final.
- **novos/s:** estimativa de cadência pelas diferenças entre `SystemRelativeTime` de cada frame drenado do pool WGC (`1000 / intervalo`). Esta é a estimativa da cadência de origem antes de o AUA1 substituir capturas intermediárias; compare com `IA` e `Present`.

A **idade** agora é recalculada continuamente a partir do timestamp QPC da última captura, inclusive enquanto não chega um frame novo. Portanto, deve aumentar quando a imagem capturada fica parada.

A linha final separa `CPU` (tempo total CPU entre iniciar o processamento e terminar a apresentação) de `Present` (tempo gasto dentro da chamada DXGI). `GPU ms` mede apenas os comandos do AUA1, não o trabalho total da GPU usado pelo jogo e pelo compositor.

`VRAM AUA1 proc.` consulta `IDXGIAdapter3::QueryVideoMemoryInfo` e mostra o uso local atribuído ao processo AUA1 e o orçamento local do processo. **Não representa a VRAM total do jogo ou de todos os processos**; compare com o uso total que ferramentas externas mostram.


## Nitidez adaptativa

O estágio de desenho final inclui o pixel shader de saída em toda a resolução do monitor. Quando a nitidez está ligada, o caminho neural lia o texel central e quatro vizinhos por pixel. O shader agora faz retorno antecipado após o texel central quando a nitidez efetiva é zero.

Se o tempo do estágio de desenho chegar a 6 ms, houver pelo menos quatro adiamentos GPU na janela de 500 ms ou a idade do frame ultrapassar 55 ms, o AUA1 zera temporariamente apenas a nitidez adicional. A IA Leve/Alta e o resíduo neural não são desligados. O painel indica “nitidez auto reduzida”. O restauro ocorre depois de seis janelas consecutivas com desenho até 3,5 ms, até um adiamento GPU e idade até 45 ms.

## Resolução adaptativa do backbuffer de saída

A resolução adaptativa altera somente o tamanho do backbuffer DXGI do overlay. O tamanho lógico da captura, as convoluções Leve/Alta e as texturas de histórico hist[0/1] permanecem inalterados. A viewport principal e as viewports do cursor/HUD são escaladas pelo mesmo fator; o pixel shader amostra o histórico por UV normalizada; DXGI_SCALING_STRETCH amplia o backbuffer para o HWND de tamanho monitor.

| Estado | Backbuffer em 1920×1080 | Área de pixels de saída |
|---|---:|---:|
| 100% | 1920×1080 | 100% |
| 85% | 1632×918 | ~72% |
| 70% | 1344×756 | ~49% |

A redução só é solicitada quando desenho GPU >= 8 ms, adiamentos GPU >= 8 na janela de 500 ms ou idade da captura >= 60 ms. Uma etapa é aplicada por vez após a conclusão do fence e quando o waitable object da swap chain estiver disponível (quando suportado). A recuperação exige oito janelas consecutivas com desenho GPU <= 5,5 ms, até um adiamento GPU e idade <= 40 ms, também uma etapa por vez.

A redução do backbuffer não reduz a resolução de entrada do jogo nem a resolução de inferência neural. Ela reduz o número de pixels do último desenho do overlay, e pode suavizar detalhes finos; 70% tem maior impacto visual que 85%. O status saida auto indica o modo atual. Se ResizeBuffers ou a criação da RTV falhar, o código tenta reconstruir a RTV antiga ou fazer rollback às dimensões anteriores e desativa novas tentativas automáticas.

## Diagnóstico do painel

| Campo | Interpretação |
|---|---|
| `Captura` | Frames retirados do frame pool WGC por segundo. |
| `intervalo` | Intervalo suavizado entre timestamps do compositor. |
| `idade` | Diferença entre timestamp WGC e instante em que AUA1 processa a captura; não é latência até o pixel. |
| `IA` | Capturas processadas pelo pipeline AUA1 por segundo. |
| `Present` | Submissões aceitas pela swap chain por segundo; não é medição de scanout nem de frames únicos do jogo. |
| `fila GPU 0/1` | Estado do único trabalho que pode estar em voo. |
| `descartes captura` | Capturas antigas substituídas por uma mais nova durante a drenagem do pool. |
| `adiamentos GPU` | Tentativas de envio adiadas porque o trabalho anterior ainda não concluiu; uma mesma captura pode gerar mais de uma tentativa. |
| `recusas Present` | Chamadas de apresentação recusadas pelo DXGI no modo imediato não bloqueante; a imagem atual é tentada novamente. |
| `GPU ms` | Tempo aproximado por etapa, amostrado em 1 de cada 8 frames. |
| `CPU envio` | Tempo CPU preparando e submetendo o frame. |

## Sequência de validação no PC

1. Use janela sem bordas ou janela normal; confirme que o Windows está configurado no refresh desejado do monitor.
2. Teste VSync do monitor ligado e desligado na mesma cena, com o mesmo limite do jogo.
3. Comece com IA desligada, Temporal desligado e ML desligado. Depois teste Leve, Alta e Temporal separadamente.
4. Compare o frametime do jogo (por exemplo, no overlay de diagnóstico que você já usa), além de `Captura`, `IA`, `Present`, `idade`, fila e descartes.
5. Se `Captura` ficar acima de `IA` e `adiamentos GPU` subir, o pipeline não está acompanhando as capturas. Se `Present` ficar limitado ao refresh mas `Captura` estiver abaixo, o overlay está repetindo a captura mais recente em parte dos refreshes.

## Limites de compatibilidade

WGC pode não capturar tela cheia exclusiva, conteúdo protegido, alguns anti-cheats ou aplicações com diferenças de integridade. O comportamento também depende do driver e da composição do Windows. A sobreposição não pode prometer sincronização exata com qualquer jogo sem integração com o motor ou interceptação de apresentação.

O fallback de query mantém suporte a drivers sem D3D11.4 fence. O VSync de monitor usa a API normal de apresentação DXGI; se o driver ou compositor limitar a taxa, os frames aceitos podem ser menores que o refresh físico.

## Espera do gate GPU versus slot DXGI

O painel detalhado apresenta:
- `gate Xms (pY nZ)`: última latência observada entre `GpuFrameGate::submit` e a primeira consulta que encontra o slot concluído; `p` é o pico da janela e `n` é a quantidade de conclusões observadas. Não é tempo puro de shader: inclui espera de escalonamento/preempção na GPU compartilhada.
- `slot X+Yms xN timeoutM`: última espera concluída do `IDXGISwapChain2::GetFrameLatencyWaitableObject`, espera atual ainda em andamento, número de ciclos de espera iniciados e quantidade de vezes em que o modo fail-open precisou desabilitar o handle após 250 ms.
- `wake F/L/G/T`: despertares observados no loop por frame WGC, slot DXGI, evento GPU/fence e timeout. Eventos da fila de mensagens do Windows não são incluídos nesses quatro contadores.

O tempo de espera do slot começa antes de `MsgWaitForMultipleObjects` bloquear, portanto cobre tanto o caso em que o loop acorda diretamente pelo handle como o caso em que acorda por WGC e encontra o handle ainda indisponível. Isso corrige a lacuna do contador anterior de adiamentos GPU, que só aumentava depois de o slot DXGI já estar livre.
