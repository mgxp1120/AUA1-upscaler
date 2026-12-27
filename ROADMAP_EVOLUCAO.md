# AUA1 — roteiro de evolução em três etapas

Este roteiro prioriza qualidade percebida por milissegundo de GPU, estabilidade e compatibilidade com D3D11. As mudanças são graduais: os pesos atuais continuam preservados até existir validação com capturas reais de jogos.

## Etapa 1 — Reconstrução inteligente

### Implementado nesta branch
- O controle `hudProtection` do aprendizado online agora chega à composição neural. O shader usa uma heurística espacial barata para proteger linhas finas, estruturas próximas ao centro (mira) e estruturas próximas às bordas (HUD).
- A proteção é aplicada ao residual da rede, não desfoca nem substitui diretamente a imagem original.
- A heurística não é OCR nem reconhecimento semântico. Ela não sabe distinguir com certeza uma mira de uma grade, galho ou texto.

### Ainda depende de dados reais
- Retreinar Leve e Alta com screenshots de jogos variados, incluindo vegetação, estruturas distantes, texto pequeno, miras, sombras e cenas de alto contraste.
- Avaliar reconstrução de detalhe distante e luminância/sombras em cenas não vistas durante o treino.
- Só promover novos pesos depois de comparação holdout e inspeção visual.

Os pesos de produção não foram modificados nesta revisão. O conjunto anterior contém imagens naturais e HUD sintético, não screenshots de jogos reais.

## Etapa 2 — Desempenho, VRAM e fluidez

### Implementado nesta branch
- A apresentação da sobreposição passa a usar sempre intervalo zero e `DXGI_PRESENT_DO_NOT_WAIT`.
- O waitable object continua limitando a fila da swap chain, mas não cria um segundo VSync sobre o jogo.
- Se o handle do driver não sinalizar dentro de 250 ms, somente o gate waitable é desabilitado; a apresentação continua não bloqueante.

### Próximas otimizações
- Reduzir o custo do modelo Alta, hoje composto por três estágios convolucionais e dois intermediários de 4 slices.
- Medir o impacto real de Leve, Alta, Temporal e ML separadamente, com profiler por estágio.
- Ajustar a reprojeção temporal para descartar mais cedo regiões incertas/desocluídas.
- Medir memória alocada por resolução e liberar buffers quando recursos estiverem desligados.

## Etapa 3 — Recursos visuais e interface

- Anti-aliasing opcional, com filtro edge-aware e controle de preservação de UI.
- Suavização de movimento leve e opcional, sem multiplicação obrigatória de quadros, com limite explícito de latência.
- Interface visual moderna, hierarquia clara, controles com estados, animações discretas e painel de diagnóstico.

## Critérios para considerar cada etapa pronta

1. Build Windows com MSVC/FXC concluído.
2. Testes automatizados aprovados.
3. Nenhum crash nem regressão de captura em janelas normais e sem bordas.
4. Testes em pelo menos dois jogos e uma cena movimentada, comparando frametime, FPS, GPU, VRAM e qualidade.
5. Recursos que aumentem custo permanecem opcionais até provarem benefício mensurável.

## Limites técnicos

O AUA1 usa captura externa via Windows Graphics Capture. Ele não recebe vetores de movimento, profundidade, exposição ou máscaras de transparência do motor de jogo. Portanto, detalhes ocultos por baixa resolução não podem ser recuperados com certeza; a IA estima padrões plausíveis a partir dos pixels disponíveis. Não prometa equivalência a DLSS/FSR temporal integrado ao motor.
