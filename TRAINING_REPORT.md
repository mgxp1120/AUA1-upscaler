# AUA1 — relatório de treinamento focado em HUD e miras

Data: 27/12/2026. Ambiente: CPU (`torch`), sem CUDA.

## Conjunto usado

O conjunto local foi ampliado para **20 imagens de referência** disponíveis no `scikit-image`: 16 cenas/texuras para treino e 4 para validação, separadas por arquivo. Além de fotografias e cenas já usadas anteriormente, entraram referências de tijolo, cascalho, células, retina, relógio, silhuetas binárias e padrões quadriculados. Elas aumentam a variedade de contornos, texturas e frequências espaciais, mas **não são screenshots reais de jogos**.

O downloader de imagens abertas continua incluído para SuperTuxKart, FlightGear, OpenTTD e 0 A.D. A tentativa de baixá-las neste ambiente falhou por indisponibilidade de DNS/rede; portanto, nenhuma screenshot externa foi usada ou empacotada.

## Mudanças no treino de HUD

- Geração sintética de mira central com 6 famílias: anel segmentado, círculo aberto, cruz, ponto central, colchetes/cantos e marcas nos eixos.
- Variação de raio, espessura, cor/contraste, abertura e pequeno deslocamento para não treinar apenas uma única mira fixa.
- Máscara de supervisão marca os traços artificiais da mira e do HUD.
- 35% dos patches de treino/validação do modelo Leve e 20% da Alta são amostrados diretamente de células com HUD; o restante continua uniforme para preservar detalhes de cenário.
- Peso da perda foi aumentado moderadamente em pixels HUD e bordas finas.
- O conjunto continua com degradações 2× (BOX, bilinear, bicúbica e Lanczos), blur leve, ruído/compressão ocasionais e augmentation.

A rede continua sendo convolucional local de luminância, compartilhada espacialmente. Portanto, o treinamento melhora a preservação de traços circulares/finos, mas **não cria reconhecimento semântico de “mira”, texto, minimapa ou HUD**, nem sabe que o centro da tela tem significado especial fora do padrão visual local.

## Resultados finais aceitos

| Modelo | Treino | Ganho PSNR geral | Ganho proxy HUD | Ganho ponderado HUD/arestas | Pesos promovidos |
|---|---:|---:|---:|---:|---|
| Leve | 800 passos; 35% patches HUD | +0,498 dB | +1,863 dB | +1,644 dB | Sim |
| Alta | 350 passos; LR 0,000006; 20% patches HUD | +0,028 dB | +0,130 dB | +0,106 dB | Sim |

Os valores comparam o modelo anterior e o candidato nos mesmos patches retidos da respectiva execução. Como os parâmetros de amostragem diferem entre Leve e Alta, não compare os valores absolutos de PSNR dos dois modelos entre si.

A primeira tentativa de ajuste mais agressiva da Alta regrediu na validação geral e foi descartada. A segunda tentativa, com taxa de aprendizado menor e menos amostragem focada, passou pelos critérios; os pesos finais da Alta foram promovidos. Backups pré-treino estão em `artifacts/backups/weights_leve_before_advanced.hlsli` e `artifacts/backups/weights_alta_before_advanced.hlsli`.

## Impacto no desempenho do jogo

O treino ocorre offline no PC de desenvolvimento e não roda durante o jogo. As duas redes mantêm a mesma topologia, quantidade de canais, formatos HLSL e passes de inferência; não foi adicionado um classificador ou novo passe GPU para reconhecer miras. Assim, esta alteração de treino não aumenta intencionalmente o trabalho de inferência por frame. O custo real e eventual diferença de FPS ainda precisam ser medidos em Windows na GPU de destino.

## Limites e validação necessária

Os ganhos acima são métricas internas sobre fotografias/texturas e overlays sintéticos; **não provam melhoria em todos os jogos** e não substituem screenshots reais pareadas de jogos. Para melhorar reconhecimento de elementos particulares, ainda serão necessários frames próprios alinhados em baixa/alta resolução, com permissão para uso, de vários gêneros e estilos de HUD. O modelo não é DLSS nem reconstrói conteúdo oculto com garantia.
