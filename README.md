# AUA1 - AI Upscaling Anywhere 1 (protótipo)

Captura um jogo em janela, reconstrói detalhes com uma rede neural minúscula e exibe em tela cheia.

**Pipeline (GPU, DirectX 11):** captura WGC → movimento 8x8 → rede 3 camadas (~700 pesos) → acúmulo temporal → nitidez CAS.

## Compilar
Envie os arquivos ao GitHub, crie `.github/workflows/build.yml` e baixe o artefato **AUA1** na aba Actions.

## Usar
1. Abra o jogo em **modo janela**, em resolução menor que a do monitor (ex.: 1280x720).
2. Abra `AUA1.exe`, escolha a janela e clique em **Iniciar**.
3. `Ctrl+Alt+A` liga/desliga a IA (para comparar). `Ctrl+Alt+S` para. `Alt+Tab` solta o mouse.

Requer Windows 10 2004+ e GPU DirectX 11. Se o jogo roda como administrador, execute o AUA1 também como administrador.

## Limitações
- Sem vetores de movimento do jogo: o movimento é estimado, e o ganho temporal é sobretudo de estabilidade.
- A rede foi treinada com fotos e formas sintéticas (+1,7 dB de PSNR sobre bilinear em imagens fora do treino, a 2x), não com jogos.
- Sem HDR; tela cheia exclusiva não é suportada.

## Retreinar
`pip install numpy scikit-image` e `python train.py`.
