# AUA1 — otimização do fluxo temporal e plano de reconstrução

## Otimização implementada

O estimador de movimento grava um vetor por bloco de 8×8 pixels. Antes, ele usava a rotina genérica de dispatch dimensionada pela resolução completa; o shader descartava quase todas as threads por meio do bounds check. Agora `runMotion()` calcula a grade em blocos e despacha somente a quantidade necessária de grupos. O número de threads úteis permanece o mesmo, mas o excesso de threads lançadas é eliminado (aproximadamente 64× menos threads lançadas nessa etapa, dependendo das dimensões e do arredondamento). Isso reduz overhead de dispatch e evita trabalho ocioso; não significa ganho de FPS de 64×.

## Reconstrução: estado atual

O caminho de IA atual continua sendo uma rede residual de luminância 2× com pesos fixos (`weights.hlsli` e `weights_hq.hlsli`). A composição temporal usa reprojeção aproximada por blocos, confiança fotométrica e clipping em YCoCg. Isso é uma base experimental, não equivale a um upscaler moderno treinado com vetores de movimento e profundidade do motor do jogo.

Não alterei os pesos nem aumentei a rede nesta etapa: sem pares reais de imagens de jogos (entrada reduzida e referência nítida correspondente), aumentar canais/camadas poderia elevar muito o custo na RX 560 sem demonstrar ganho visual. A próxima evolução de qualidade deve ser validada com um conjunto de cenas reais, incluindo HUD/texto, vegetação, movimento de câmera, partículas e cenas com desoclusão.

## Validação pendente

- Testes Python do pipeline de dataset.
- Compilação Windows com MSVC e FXC.
- Comparação de tempo GPU do estágio Motion antes/depois em resolução igual.
- Inspeção visual com Temporal ligado e desligado, em jogos reais.
- Medição de FPS e frametime na RX 560.

O ambiente atual não executa D3D11/FXC, portanto esta alteração ainda precisa passar pelo build Windows e pelo teste na máquina-alvo.

## Etapa adicional — treinamento candidato mais robusto

O treinador do modelo Leve agora usa uma perda Charbonnier moderadamente ponderada por estrutura local. A ponderação vem apenas do gradiente de luminância no patch; ela prioriza bordas, mas **não** é classificador semântico e não identifica HUD, vegetação ou objetos.

Também foram adicionados:

- clipping da norma global dos gradientes para limitar atualizações instáveis;
- validação periódica com retenção dos melhores pesos observados;
- parada antecipada configurável (`--patience`, padrão 4 verificações);
- registro da melhor etapa e da política de promoção no JSON de avaliação.

Os pesos gerados continuam sendo candidatos separados. Só devem substituir os pesos de produção se vencerem a referência em cenas retidas e passarem por inspeção visual e teste no jogo. O treino ainda é de luminância e continua limitado à arquitetura Leve existente; não é uma nova rede semântica nem reconstrução cromática.
