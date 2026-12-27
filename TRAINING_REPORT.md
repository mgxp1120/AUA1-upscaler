# AUA1 — relatório de ajuste dos pesos

Data do ajuste: 27/12/2026. Ambiente de treino: CPU (`torch`), conjunto local de amostras do `scikit-image` e HUD genérico sintético. **Não foi um treino com screenshots reais de jogos**: o ambiente de execução não permitiu baixar os arquivos externos. Os pesos originais foram recuperados diretamente do ZIP enviado e guardados em `artifacts/backups/weights_*_original_from_upload.hlsli`. O projeto inclui `tools/fetch_reference_dataset.py` para buscar referências com licença aberta no PC do usuário.

## Resultados de validação interna

| Modelo | Passos | Ganho PSNR residual global | Ganho proxy HUD | Ganho PSNR ponderado (HUD/arestas) | Pesos promovidos |
|---|---:|---:|---:|---:|---|
| Leve | 700 | -0,009 dB | +0,108 dB | +0,083 dB | Sim, regressão global abaixo do limite de 0,02 dB |
| Alta | 120 | +0,037 dB | +0,075 dB | +0,065 dB | Sim |

Os números medem apenas as amostras retidas do conjunto sintético/fotográfico deste ajuste. Não são um benchmark de jogos nem prova de equivalência a 1080p/1440p/4K nativo. A promoção usa um critério multiobjetivo: ganho ponderado de pelo menos 0,03 dB, PSNR geral sem queda superior a 0,02 dB e proxy HUD sem regressão maior que 0,25 dB. O Leve troca uma perda geral desprezível por ganho no objetivo ponderado e no proxy HUD.

## O que mudou

- `src/weights.hlsli` e `src/weights_hq.hlsli`: fine-tuning dos pesos já existentes, sem mudar o formato ou a topologia consumida pelos shaders.
- `tools/train_advanced.py`: treino Leve/Alta a partir de imagens HR, degradações 2× variáveis (BOX, bilinear, bicúbica e Lanczos), blur leve, ruído/compressão ocasionais, augmentations e HUD sintético supervisionado por máscara.
- O caminho Alta foi corrigido para aplicar exatamente a normalização de luminância `[-1, 1]` que o shader `cs_h1` usa antes da primeira convolução; uma regressão automatizada verifica esse contrato.
- Validação separada por arquivo/cena; o candidato só substitui os pesos do app com `--promote` se a validação superar os critérios configurados.
- `src/shaders.hlsl`: composição mais conservadora contra overshoot, com heurística de contorno fino orientado para preservar texto e elementos de HUD. É uma heurística visual, **não** um detector semântico de HUD.
- `tools/fetch_reference_dataset.py`: download opcional de referências abertas 1080p, 1440p e alta resolução, com manifesto, fonte e atribuição por imagem.

## Limites técnicos importantes

O AUA1 recebe os pixels da janela, não os buffers internos do motor do jogo. Portanto, normalmente não recebe vetores de movimento verdadeiros, jitter subpixel do TAA, profundidade, exposição ou histórico de renderização que uma integração nativa pode fornecer. O motion matching do AUA1 é estimado a partir dos frames capturados e pode falhar em cortes, partículas, HUD em movimento e mudanças bruscas.

A arquitetura embarcada continua sendo uma rede residual pequena de luminância e escala 2×. O treino melhora seus pesos e a proteção de contornos, mas não transforma a rede em um transformer temporal, classificador de objetos ou modelo de reconstrução 4K. Para uma avaliação séria, é necessário um dataset maior (idealmente dezenas/centenas de cenas de múltiplos jogos), pares HR/LR alinhados e testes visuais/performance em Windows na GPU de destino.

## Próximo treino recomendado

```powershell
python -m pip install numpy pillow scikit-image torch
python tools/fetch_reference_dataset.py
# Adicione mais capturas nativas de jogos em training_data/external.
python tools/train_advanced.py --dataset training_data/external --model both --steps 2500 --samples-per-image 5000 --batch-size 128 --device auto --promote
```

`--device auto` usa CUDA quando PyTorch a encontra e, caso contrário, CPU. Comece com poucas iterações e compare os relatórios em `artifacts/`; para datasets maiores, aumente os passos gradualmente. O treino offline é opcional: compilar/usar o AUA1 não exige instalar PyTorch.
