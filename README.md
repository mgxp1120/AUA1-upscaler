# AUA1 — AI Upscaling Anywhere 1

Upscaler externo para jogos em janela, com captura por Windows Graphics Capture e processamento em Direct3D 11.

## Pipeline atual

**Captura WGC → estimativa opcional de movimento 8×8 → rede convolucional residual Leve ou Alta → composição temporal opcional → apresentação DXGI.**

Quando IA e Temporal estão desligados, o aplicativo usa o caminho direto de pixel shader e evita os passes compute de reconstrução e composição.

## Alterações desta revisão

- A captura é obtida primeiro; depois, quando o VSync do AUA1 está ligado, o aplicativo aguarda o objeto de latência da swap chain antes de iniciar a cópia, os passes compute e o desenho daquele frame. Não há uma segunda espera antes de `Present`.
- A espera pelo objeto de latência usa `MsgWaitForMultipleObjects` com timeout e bombeamento de mensagens, evitando manter a interface bloqueada indefinidamente quando a fila DXGI não avança. O modo VSync desligado não espera pelo objeto de latência. Quando o driver/Windows informa suporte, o aplicativo cria a swap chain com `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` e usa `DXGI_PRESENT_ALLOW_TEARING` somente com intervalo de sincronização zero.
- A frequência do monitor é consultada pela API de configuração de displays do Windows (taxa racional, por exemplo 71,928 Hz) com fallback para `EnumDisplaySettingsW`; o painel usa temporização QPC para FPS, evitando a resolução limitada de `GetTickCount64`.
- O mapa de movimento temporal passou a transportar vetor, confiança fotométrica e erro de correspondência por bloco. A confiança considera diferença entre o frame atual e o histórico, quantidade de textura local e evidência de deslocamento, sem alegar que sejam vetores de movimento fornecidos pelo jogo.
- A composição temporal usa reprojeção, rejeição por confiança, recorte de histórico em YCoCg e comparação do erro antes do recorte. Isso reduz a influência de amostras antigas/disocluídas. O residual neural de luminância também é aplicado no eixo YCoCg, mantendo os componentes de crominância antes do clamp de gamut. O histórico passou de UNORM8 para RGBA16F para reduzir quantização acumulada.
- O contador separa frames retirados da fila de captura, frames processados, chamadas `Present` concluídas e frames descartados/substituídos para manter a latência baixa. Esta última taxa é de submissões bem-sucedidas à swap chain, não uma leitura de scanout físico do monitor. Consultas timestamp assíncronas mostram o custo GPU de cópia, movimento, inferência, composição e desenho do overlay sem bloquear o caminho normal. A etapa de desenho termina antes de `Present`: não representa o tempo de scanout nem o atraso total de exibição.
- A interface ganhou tema escuro/claro e salva as principais preferências em `%LOCALAPPDATA%\\AUA1\\settings.ini`.
- O CMake procura o FXC no Windows SDK e apresenta uma mensagem explícita quando o compilador HLSL não está instalado.
- Foi adicionado um treinador opcional para gerar **pesos candidatos** do modelo Leve a partir de capturas de jogos. Ele não substitui os pesos oficiais automaticamente.

## Compilar

Requisitos: Windows 10 2004 ou mais recente, Visual Studio 2022 com MSVC, Windows SDK com `fxc.exe` e CMake 3.20+.

```powershell
cmake -B out -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build out --config Release --parallel
```

Também é possível enviar o repositório ao GitHub e baixar o artefato `AUA1` gerado pelo workflow **Actions → build**.

## Usar

1. Abra o jogo em modo janela, em resolução inferior à do monitor (por exemplo, 1280×720 em um monitor 1920×1080).
2. Abra `AUA1.exe`, selecione a janela e clique em **Iniciar**.
3. `Ctrl+Alt+A` alterna o modo de IA. `Ctrl+Alt+S` encerra a captura.
4. O VSync do AUA1 controla somente a apresentação do overlay. Ele não altera o VSync do jogo.

O modo Temporal é opcional e consome GPU adicional. A nova reprojeção é uma estimativa baseada somente na imagem capturada; sem profundidade, vetores reais por objeto, máscaras reativas e jitter fornecidos pelo jogo, não equivale a DLSS/FSR 4. Em GPUs modestas, compare com ele desligado antes de ativá-lo.

## Treinar com capturas de jogos

O script `tools/train_game_dataset.py` treina um candidato compatível com a rede **Leve**. Ele recebe screenshots de referência em resolução alta, gera a entrada LR por redução 2× com média de área e separa treino/validação por pasta de captura quando existem múltiplas pastas; em datasets planos, separa por arquivo. Organize sequências de frames em pastas distintas para evitar vazamento entre treino e validação.

Organize uma pasta com pelo menos duas imagens de cenas diferentes, preferencialmente várias dezenas:

```text
game_captures/
  captura_01/
    frame_0001.png
    frame_0002.png
  captura_02/
    frame_0001.png
    frame_0002.png
  captura_03/
    frame_0001.png
  ...
```

Instale as dependências e execute:

```powershell
python -m pip install numpy scikit-image
python tools/train_game_dataset.py --dataset game_captures --steps 12000 --samples-per-image 12000
```

O resultado padrão é gravado em `artifacts/weights_game_candidate.hlsli`, acompanhado de um relatório JSON. O script mede o erro de reconstrução no conjunto de validação e compara o candidato ao baseline bilinear.

**Os pesos oficiais `src/weights.hlsli` não são alterados.** O PSNR de validação, sozinho, não prova que o candidato supera o modelo atual em todos os jogos. Antes de promover pesos, compare as duas versões com as mesmas cenas, resoluções e configurações. O treinador atual cobre somente o modelo Leve, não treina o modelo Alta e não produz reconhecimento semântico.

## Limitações conhecidas

- A rede embarcada reconstrói resíduos de luminância; ela não é uma rede de segmentação ou classificação de HUD/personagens/cenários.
- Não há profundidade, vetores de movimento fornecidos pelos jogos, máscaras reativas ou jitter de câmera. A estimativa temporal por bloco é aproximada e pode falhar em cortes, movimentos rápidos, objetos parcialmente oclusos e mudanças fortes de iluminação. A confiança reduz a acumulação nesses casos, mas não elimina todos os artefatos.
- O dataset de jogos não está incluído. Nenhum peso oficial foi retreinado nesta revisão.
- O FPS e a fluidez reais precisam ser medidos no Windows, no jogo e na GPU de destino. A taxa de atualização agora é consultada como valor racional do display quando disponível e os intervalos de FPS usam QPC. A taxa `Present` conta chamadas bem-sucedidas à swap chain. As consultas timestamp medem tempo de execução GPU por etapa (a etapa Captura mede a cópia de textura, não a espera WGC; Desenho termina antes de `Present`), mas o painel não calcula latência total de ponta a ponta nem tempo físico de scanout. Não foram inventados benchmarks.
- HDR e tela cheia exclusiva não são suportados.

## Validação

A validação automática do GitHub Actions compila os shaders com FXC e o executável com MSVC em Windows. Este pacote foi inspecionado e teve o treinador Python executado em um dataset sintético pequeno neste ambiente, mas o build Windows, a renderização DXGI e os testes de FPS precisam ser confirmados no runner Windows e no PC de destino.

## Referências técnicas (inspiração, não integração direta)

- [NVIDIA DLSS 4.5 — Super Resolution](https://developer.nvidia.com/blog/nvidia-dlss-4-5-delivers-super-resolution-upgrades-and-new-dynamic-multi-frame-generation/): referência para reconstrução temporal e uso de contexto/motion data. O AUA1 não reproduz o transformer proprietário nem seu treinamento.
- [AMD FSR Upscaling 4.1.2 — GPUOpen](https://gpuopen.com/manuals/fsr_sdk/techniques/super-resolution-ml/): referência para entradas temporais, vetores de movimento, exposição e integração. O SDK atual requer HLSL CS 6.6 em DirectX 12 ou SPIR-V 1.5 em Vulkan e distribuição binária assinada; o AUA1 permanece em Direct3D 11 / Shader Model 5 para preservar compatibilidade com GPUs mais antigas, portanto implementa princípios próprios e não incorpora o runtime FSR 4.
