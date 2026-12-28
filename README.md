# AUA1 — AI Upscaling Anywhere 1

Upscaler externo para jogos em janela, com captura por Windows Graphics Capture e processamento em Direct3D 11.

## Pipeline atual

**Captura WGC → estimativa opcional de movimento 8×8 → rede convolucional residual Leve ou Alta → composição temporal opcional → apresentação DXGI.**

Quando IA e Temporal estão desligados, o aplicativo usa o caminho direto de pixel shader e evita os passes compute de reconstrução e composição.

## Compatibilidade e cadência (revisão atual)

- A opção **VSync do monitor** usa `Present(1, 0)` para sincronizar o overlay ao próximo VBlank. Desativada, a apresentação volta para `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`, imediata e não bloqueante. Isso sincroniza o overlay com o monitor, **não com o Present interno do jogo**.
- Quando suportada, a swap chain usa `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` e `SetMaximumFrameLatency(1)` para limitar o número de apresentações enfileiradas. Esse objeto controla a profundidade da fila; não substitui o VSync de `Present`.
- O gate GPU mantém no máximo um trabalho de renderização em voo e atualiza o estado de conclusão mesmo quando não há uma captura nova pendente. Em dispositivos/driver D3D11.4, `ID3D11Fence` + evento Win32 acordam o loop quando a GPU termina. Se a interface de fence não estiver disponível, o AUA1 usa `D3D11_QUERY_EVENT` e consulta em intervalos curtos (2 ms somente enquanto há trabalho esperando).
- WGC continua a entregar imagens do compositor. O aplicativo mede `SystemRelativeTime`, processa a captura mais recente e descarta capturas antigas quando necessário; não injeta código no jogo nem recebe os timestamps do `Present` do motor. Em cenas com FPS do jogo diferente do refresh do monitor, alguns refreshes podem repetir a imagem mais recente.
- O painel separa eventos `FrameArrived`, frames drenados do pool, estimativa de frames novos por timestamp, idade atualizada continuamente, IA e Present. A contagem do pool pode incluir capturas intermediárias substituídas. `Present/s` significa chamadas aceitas pela swap chain, não scanouts físicos nem quadros únicos do jogo.
- O callback da captura apenas sinaliza `frameEvent`. As chamadas ao contexto imediato D3D11 permanecem na thread principal; não há `ID3D11Multithread` forçado em cada chamada. O profiler é amostrado em 1 de cada 8 frames.


## Nitidez adaptativa sob pressão de GPU

O shader final de saída da reconstrução neural usa uma amostra central da textura composta e, quando a nitidez está ativa, quatro leituras adicionais de vizinhança em resolução de saída. O caminho IA/Temporal agora retorna imediatamente após a amostra central quando a nitidez efetiva é zero, evitando essas quatro leituras e os cálculos de min/max.

O AUA1 reduz automaticamente apenas a nitidez extra quando o tempo GPU do estágio de desenho chega a 6 ms, há pelo menos quatro adiamentos da fila GPU na janela de medição ou a idade da captura passa de 55 ms. A rede neural, os pesos e o resíduo reconstruído continuam ativos. O estado aparece como “nitidez auto reduzida” no painel. A nitidez só volta ao valor selecionado após seis janelas consecutivas com desenho GPU até 3,5 ms, no máximo um adiamento e idade de captura até 45 ms. Essa histerese evita alternância rápida entre estados.

## Resolução adaptativa da saída DXGI

Sob pressão sustentada da GPU, o AUA1 pode reduzir apenas a resolução do backbuffer da sobreposição para 85% ou 70% do tamanho do monitor. A captura WGC, os passes convolucionais e o histórico neural continuam na resolução lógica original; o DXGI estica a imagem final para preencher a janela de overlay, usando DXGI_SCALING_STRETCH. Assim, 85% reduz a área de rasterização final para cerca de 72% da área nativa; 70% reduz para 49%.

O controlador entra em modo econômico quando o estágio GPU de desenho atinge 8 ms, quando há pelo menos oito adiamentos GPU na janela de medição ou quando a idade da captura chega a 60 ms. Ele desce uma etapa por vez (100 → 85 → 70%). Para recuperar a resolução, exige oito janelas consecutivas com desenho até 5,5 ms, no máximo um adiamento e idade até 40 ms; sobe uma etapa por vez. O painel mostra saida auto 100/85/70%.

Reduzir o backbuffer não reduz o custo da captura nem da rede neural. É um compromisso de qualidade da saída: 85% pode suavizar um pouco a imagem; 70% pode suavizar mais, embora a textura neural original permaneça em resolução lógica alta. Se o driver não aceitar a alteração, o AUA1 mantém o tamanho anterior, tenta recuperar a RTV e desativa novas tentativas automáticas nesta sessão. A aplicação não altera os pesos da IA.

## Limites de compatibilidade

Use o jogo em **janela** ou **janela sem bordas**. Tela cheia exclusiva pode não ser capturável pelo WGC; conteúdo protegido, certos anti-cheats, janelas elevadas com permissões diferentes e caminhos específicos do driver também podem bloquear ou limitar a captura. Portanto, compatibilidade com literalmente qualquer jogo não pode ser garantida por uma captura externa por janela. Se o jogo não expuser frames à API de captura, o AUA1 precisa de outro método de integração, não de mais ajustes de VSync.

O gate GPU não torna a IA mais rápida: ele evita que atraso vire uma fila longa. Com IA Alta em uma RX 560, se o painel mostrar adiamentos GPU frequentes, o processamento está acima do orçamento de tempo disponível; use Leve, diminua a resolução interna do jogo ou desligue Temporal/ML durante o diagnóstico.

## Compilar

Requisitos: Windows 10 2004 ou mais recente, Visual Studio 2022 com MSVC, Windows SDK com `fxc.exe` e CMake 3.20+.

```powershell
cmake -B out -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build out --config Release --parallel
```

Também é possível enviar o repositório ao GitHub e baixar o artefato `AUA1` gerado pelo workflow **Actions → build**.

## Usar

1. Abra o jogo em modo janela ou janela sem bordas, em resolução inferior à do monitor (por exemplo, 1280×720 em um monitor 1920×1080). Evite tela cheia exclusiva.
2. Abra `AUA1.exe`, selecione a janela e clique em **Iniciar**.
3. `Ctrl+Alt+A` alterna o modo de IA. `Ctrl+Alt+S` encerra a captura.
4. Para testar o aprendizado, marque **Machine Learning online (beta)** antes de iniciar. Use IA Leve ou Alta para que os controles aprendidos afetem a reconstrução; o controle temporal só tem efeito quando Temporal também está ativado.
5. Deixe **VSync do monitor** ativado no AUA1 (padrão) para sincronizar a sobreposição ao refresh do monitor. Isso não altera o limitador de FPS nem controla a fila interna de renderização do jogo.

O modo Temporal é opcional e consome GPU adicional. Em GPUs modestas, compare com ele desligado antes de ativá-lo.

## Machine Learning online por jogo (opcional / beta)

A caixa **Machine Learning online (beta)** habilita um adaptador que aprende enquanto o jogo está aberto. O shader gera uma pequena observação 32×32 a cada 120 frames processados; uma fila assíncrona de três slots copia essa amostra para leitura, e uma thread de CPU calcula estatísticas de textura, movimento e contornos HUD-like. O micro-modelo atualiza seus coeficientes com SGD de taxa baixa e ajusta gradualmente quatro controles de composição: ganho do resíduo neural, proteção de bordas/HUD-like, confiança temporal e limite do resíduo.

O aprendizado é isolado da thread de renderização. Se a fila estiver ocupada, a amostra é descartada; o AUA1 não espera o treino nem faz readback em resolução completa. A opção vem desligada por padrão. Quando ativada, o perfil é salvo por executável em `%LOCALAPPDATA%\AUA1\profiles\<jogo>.exe.ini` e reutilizado na próxima sessão. Desmarcar a opção encerra a thread e interrompe as amostras.

**Limite importante:** o jogo não fornece ao overlay uma imagem-alvo em resolução nativa. Por isso, este beta aprende um perfil adaptativo de composição a partir de pseudo-rótulos de estrutura visual; ele **não retreina os pesos convolucionais Leve/Alta** e não consegue provar sozinho que cada atualização ficou mais próxima do nativo. A identificação HUD-like é uma heurística baseada em contornos/posição, não um detector semântico. O resultado deve ser comparado visualmente em cada jogo; em caso de artefatos, desligue o aprendizado e remova o arquivo de perfil correspondente para voltar aos controles padrão.

O custo adicional é uma amostragem 32×32 a cada 120 frames e uma pequena thread de CPU. O custo efetivo de GPU/FPS precisa ser medido na máquina de destino; não há benchmark de RX 560 neste pacote.

## Treinamento avançado e referências de jogos

O treinador `tools/train_advanced.py` ajusta **Leve e Alta** preservando exatamente os formatos de pesos que os shaders já consomem. Ele parte dos pesos embarcados e treina com pares HR/LR em escala 2×. As degradações são variadas (BOX, bilinear, bicúbica e Lanczos, blur leve, compressão JPEG ocasional e ruído controlado), com flips/rotações/brilho/contraste e painéis/textos/minimapas HUD sintéticos supervisionados por máscara. Foram adicionadas miras sintéticas centrais variadas — círculos completos e interrompidos, cruzes, pontos e marcas de mira — e amostragem direcionada para que esses detalhes pequenos apareçam com frequência suficiente nos patches de treino. O restante dos patches continua uniforme para evitar abandonar terreno e cenário.

O pacote inclui um downloader opcional de referências com licença aberta, em `tools/fetch_reference_dataset.py`. Ele busca screenshots no Wikimedia Commons de SuperTuxKart, FlightGear, OpenTTD e 0 A.D., em resoluções 1080p, 1440p e alta resolução. As imagens não são redistribuídas dentro do ZIP: são baixadas na máquina do usuário e registradas em `training_data/external/dataset_manifest.json`. Veja `training_data/SOURCES.md` para páginas de origem, criadores e licenças.

Instale as dependências de treino (não são necessárias para executar/compilar o aplicativo) e baixe as referências:

```powershell
python -m pip install numpy pillow scikit-image torch
python tools/fetch_reference_dataset.py
```

Adicione capturas suas de outras cenas/jogos em `training_data/external` para diversificar o conjunto. Para treinar os dois modelos:

```powershell
python tools/train_advanced.py --dataset training_data/external --include-builtin --model both --steps 2500 --samples-per-image 5000 --batch-size 128 --hud-probability 0.82 --hud-patch-fraction 0.35 --device auto --promote
```

`--device auto` usa CUDA quando o PyTorch encontra suporte; caso contrário, usa CPU. O treinador separa treino/validação por arquivo/cena, gera pesos candidatos e só substitui os pesos de produção com `--promote` quando o PSNR ponderado de HUD/arestas melhora pelo menos 0,03 dB, a regressão do PSNR geral não passa de 0,02 dB e o proxy de HUD não regride mais de 0,25 dB. Para datasets pequenos, não interprete o PSNR como garantia para todos os jogos.

`tools/train_game_dataset.py` é o treinador legado, restrito ao modelo Leve. Para treino atual, prefira `tools/train_advanced.py`.

### Ajuste já aplicado neste pacote

O ajuste local foi feito em CPU usando 20 imagens fotográficas/texturais de `scikit-image` e HUD/miras sintéticos (não houve download de screenshots reais de jogos neste ambiente). A validação interna final registrou para Leve +1,644 dB ponderado, +1,863 dB no proxy de HUD e +0,498 dB geral; para Alta, +0,106 dB ponderado, +0,130 dB HUD e +0,028 dB geral. Os pesos foram promovidos após passarem pelos critérios internos. Esses números **não são benchmarks de jogos** nem comprovam qualidade nativa em 1080p/1440p/4K. Consulte `TRAINING_REPORT.md` para detalhes e limites.

### Princípios inspirados em super-resolução temporal

O fluxo de treino usa referências HR, degradações variadas e validação separada. Isso segue princípios gerais usados em super-resolução moderna. Uma integração nativa como DLSS também pode receber vetores de movimento reais, jitter subpixel, histórico de frames e outras informações internas do motor; um overlay externo que captura apenas a janela não tem acesso garantido a esses dados. O AUA1 estima movimento a partir dos pixels capturados, então não é uma implementação equivalente ao DLSS. Referências técnicas: [NVIDIA — DLSS 2.0 Under the Hood](https://www.nvidia.com/en-us/geforce/news/dlss2-ai-game-performance/), [NVIDIA — How DLSS works](https://www.nvidia.com/en-us/geforce/technologies/dlss/), [ICCV — Efficient Neural Supersampling on a Novel Gaming Dataset](https://openaccess.thecvf.com/content/ICCV2023/papers/Mercier_Efficient_Neural_Supersampling_on_a_Novel_Gaming_Dataset_ICCV_2023_paper.pdf).


## Limitações conhecidas

- A rede embarcada reconstrói resíduos de luminância; mira e HUD recebem maior atenção no treinamento por padrões locais sintéticos, mas ela não é uma rede de segmentação ou classificação semântica de HUD/personagens/cenários.
- Não há vetores de movimento fornecidos pelos jogos. A estimativa temporal é aproximada e pode falhar em cortes, movimentos rápidos e mudanças fortes de iluminação.
- O dataset baixado não é embutido no repositório por questões de licença/tamanho. O ajuste aplicado neste pacote usou imagens fotográficas de demonstração e HUD sintético; a validação em screenshots de jogos reais ainda é necessária.
- O FPS e a fluidez reais precisam ser medidos no Windows, no jogo e na GPU de destino. `Present` conta submissões aceitas pela swap chain, não scanout físico. O painel mede idade/intervalo de captura e GPU por etapa, mas não mede latência total até o pixel do monitor.
- HDR e tela cheia exclusiva não são suportados.

## Validação

A validação automática do GitHub Actions compila os shaders com FXC e o executável com MSVC em Windows. Este pacote teve testes Python locais e round-trip de exportação HLSL dos dois modelos. O build Windows/FXC, a renderização DXGI e os testes de FPS precisam ser confirmados no runner Windows e no PC de destino; este ambiente não dispõe de MSVC/FXC nem de sessão DXGI.

## Diagnóstico da espera GPU × DXGI

O painel também separa o tempo de conclusão do gate GPU e a espera do frame-latency waitable object da swap chain. `gate` mede o intervalo entre a submissão do trabalho do AUA1 e a observação de que a GPU concluiu a query/fence; inclui escalonamento e contenção da GPU compartilhada, não somente tempo de execução dos shaders. `slot` mede quanto o AUA1 aguarda o objeto de latência liberar o próximo quadro. `wake F/L/G/T` conta despertares do loop por evento de captura WGC, objeto de latência DXGI, evento de conclusão do fence e timeout. Isso permite distinguir espera de captura, fila GPU e sincronização do overlay; os contadores são janelas de diagnóstico e não são FPS do jogo.
