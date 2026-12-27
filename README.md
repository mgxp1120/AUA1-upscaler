# AUA1 — AI Upscaling Anywhere 1

Upscaler externo para jogos em janela, com captura por Windows Graphics Capture e processamento em Direct3D 11.

## Pipeline atual

**Captura WGC → estimativa opcional de movimento 8×8 → rede convolucional residual Leve ou Alta → composição temporal opcional → apresentação DXGI.**

Quando IA e Temporal estão desligados, o aplicativo usa o caminho direto de pixel shader e evita os passes compute de reconstrução e composição.

## Compatibilidade e cadência (revisão atual)

- O overlay não força um VSync separado. Usa `Present(0, DXGI_PRESENT_DO_NOT_WAIT)` e não bloqueia a thread principal esperando a GPU; `DXGI_ERROR_WAS_STILL_DRAWING` é tratado como frame descartado.
- Quando suportado pelo driver, a swap chain flip-model usa `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` e limite de latência de 1 frame. Se a criação com esse sinalizador falhar, o aplicativo tenta a swap chain sem ele.
- Um gate de uma consulta `D3D11_QUERY_EVENT` limita a um único frame pendente o trabalho do AUA1 na GPU. Quando a GPU está atrasada, o app descarta capturas novas em vez de enfileirar quadros antigos. Isso prioriza baixa latência e cadência previsível; em uma GPU lenta, a taxa de frames processados pode ficar abaixo da taxa de captura.
- O painel mostra intervalo dos frames do compositor, idade da captura, fila GPU ocupada, descartes por captura substituída/pressão GPU/Present e tempo CPU de submissão. O contador `Present` conta submissões aceitas, não mede quantos quadros o monitor realmente exibiu.
- A leitura de timestamp usa `Direct3D11CaptureFrame.SystemRelativeTime`; a captura continua baseada em Windows Graphics Capture (WGC). A detecção de foco também aceita popups/janelas do mesmo processo do jogo.
- Como a frame pool usa `CreateFreeThreaded`, o callback de captura apenas sinaliza `frameEvent`; todas as chamadas ao contexto imediato D3D11 (cópia, dispatch, queries e desenho) permanecem na thread principal de renderização. Assim, não há bloqueio crítico multithread em cada chamada D3D11. O loop principal aguarda o evento de captura ou mensagens da UI (watchdog de 50 ms), usa espera de 8 ms apenas quando precisa consultar novamente a conclusão da GPU, e o profiler GPU é amostrado em 1 de cada 8 frames.
- A interface mostra o aviso **“⚠️ Recomendado: ativar o VSync dentro do jogo.”** O overlay não altera o VSync do jogo.

## Limites de compatibilidade

Use o jogo em **janela** ou **janela sem bordas**. Tela cheia exclusiva pode não ser capturável pelo WGC; conteúdo protegido, certos anti-cheats, janelas elevadas com permissões diferentes e caminhos específicos do driver também podem bloquear ou limitar a captura. Portanto, compatibilidade com literalmente qualquer jogo não pode ser garantida por uma captura externa por janela. Se o jogo não expuser frames à API de captura, o AUA1 precisa de outro método de integração, não de mais ajustes de VSync.

O gate GPU não torna a IA mais rápida: ele evita que atraso vire uma fila longa. Com IA Alta em uma RX 560, se o painel mostrar descartes GPU frequentes, o processamento está acima do orçamento de tempo disponível; use Leve, diminua a resolução interna do jogo ou desligue Temporal/ML durante o diagnóstico.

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
5. Para a cadência mais consistente, ative o VSync nas opções do próprio jogo quando isso funcionar bem com seu monitor. O AUA1 não aplica uma segunda sincronização no overlay.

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


- Como a captura usa `CreateFreeThreaded`, o contexto imediato D3D11 recebe `ID3D11Multithread::SetMultithreadProtected(TRUE)` antes de ser compartilhado com o Windows Graphics Capture. O custo extra de proteção é intencional para evitar acessos concorrentes sem sincronização.
- O loop principal aguarda o evento de frame WGC e mensagens da interface, com watchdog de 50 ms para foco, em vez de ficar repetindo espera de 4 ms. O profiling GPU é amostrado em 1 de cada 4 frames.

## Limitações conhecidas

- A rede embarcada reconstrói resíduos de luminância; mira e HUD recebem maior atenção no treinamento por padrões locais sintéticos, mas ela não é uma rede de segmentação ou classificação semântica de HUD/personagens/cenários.
- Não há vetores de movimento fornecidos pelos jogos. A estimativa temporal é aproximada e pode falhar em cortes, movimentos rápidos e mudanças fortes de iluminação.
- O dataset baixado não é embutido no repositório por questões de licença/tamanho. O ajuste aplicado neste pacote usou imagens fotográficas de demonstração e HUD sintético; a validação em screenshots de jogos reais ainda é necessária.
- O FPS e a fluidez reais precisam ser medidos no Windows, no jogo e na GPU de destino. `Present` conta submissões aceitas pela swap chain, não scanout físico. O painel mede idade/intervalo de captura e GPU por etapa, mas não mede latência total até o pixel do monitor.
- HDR e tela cheia exclusiva não são suportados.

## Validação

A validação automática do GitHub Actions compila os shaders com FXC e o executável com MSVC em Windows. Este pacote teve testes Python locais e round-trip de exportação HLSL dos dois modelos. O build Windows/FXC, a renderização DXGI e os testes de FPS precisam ser confirmados no runner Windows e no PC de destino; este ambiente não dispõe de MSVC/FXC nem de sessão DXGI.
