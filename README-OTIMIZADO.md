# AUA1 — otimizações do pipeline

Este pacote foi pensado para ser aplicado sobre o repositório existente, sem modificar `.github`, a configuração do Actions ou os pesos treinados.

## O que muda

O principal ajuste é eliminar a composição compute em resolução de saída quando a IA e o modo Temporal estão desligados. Nessa condição, o aplicativo passa a apresentar o frame capturado diretamente pelo pixel shader, com amostragem linear e nitidez opcional. Os recursos de rede neural, movimento e histórico passam a ser criados somente quando necessários.

O modo Temporal fica desativado por padrão. Quando ativado, o estimador de movimento usa uma busca coarse-to-fine mais leve; a composição usa uma vizinhança menor e reduz o peso temporal em bordas de alto contraste. O resíduo neural também é limitado em bordas fortes para reduzir artefatos em caracteres e HUD.

## Instalação

Extraia o arquivo ZIP na raiz do repositório e substitua apenas `src/main.cpp` e `src/shaders.hlsl`. Não substitua `.github`, `CMakeLists.txt` nem os arquivos `src/weights*.hlsli`. Envie os dois arquivos ao GitHub; o workflow existente deve compilar e publicar o artefato `AUA1` em Actions.

## O que não foi feito

Os pesos não foram retreinados. Sem um dataset de jogos e comparação objetiva em imagens-alvo, alterar pesos seria especulativo e poderia reduzir a qualidade já validada pelo usuário. O pacote altera a inferência e o pipeline, não a aprendizagem da rede. Também não foi incluído AA adicional na saída, pois FXAA pode borrar fontes e HUDs. O anti-aliasing do próprio jogo é a alternativa mais segura.

## Validação pendente

A validação final de compilação deve ocorrer no runner Windows do GitHub Actions. O ambiente de edição não dispõe de MSVC, Windows SDK ou FXC; por isso, não há alegação de build aprovado nem de benchmark de FPS. O ganho deve ser medido no mesmo jogo, cena e preset, comparando IA desligada/Temporal desligado antes e depois.
