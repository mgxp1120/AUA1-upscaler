# Dataset de treinamento do AUA1

Coloque aqui capturas originais de jogos em resolução nativa, sem redimensionamento adicional ou compressão destrutiva. O treinador gera degradações 2× a partir dessas imagens para formar os exemplos de entrada e referência.

## Estrutura

```
training_data/
  external/
    jogo_a/
      cena_01.png
      cena_02.png
    jogo_b/
      ...
```

## O que incluir

- Cenas com objetos pequenos e distantes: árvores, folhagem, cercas, telhados, grades e cabos.
- HUDs reais variados: texto, minimapa, barras, ícones, legendas e miras de diferentes estilos.
- Condições de iluminação: sombras profundas, penumbra, áreas claras, neblina e transições de exposição.
- Câmera parada e em movimento, além de vegetação/partículas em movimento.
- Mais de um gênero e mais de um jogo. Evite milhares de quadros quase idênticos da mesma cena.

Use screenshots próprias ou que você tenha permissão para usar. Não inclua dados pessoais, mensagens privadas ou conteúdo protegido que você não possa redistribuir.

## Treinamento candidato

O script `tools/train_advanced.py` gera pesos candidatos separados para Leve e Alta. Ele faz split por arquivo para reduzir vazamento entre treino e validação. Os pesos atuais só são substituídos com a opção `--promote`, quando os critérios numéricos internos são aprovados.

Exemplo no ambiente de desenvolvimento com `torch`, `numpy`, `Pillow` e `scikit-image` instalados:

```bash
python tools/train_advanced.py --dataset training_data/external --model both --steps 1200 --device auto
```

Inspecione `artifacts/advanced_training_summary.json`, compare as imagens resultantes e teste em jogos reais antes de promover candidatos. Para uma primeira validação, não use `--promote`.

## Importante

O relatório de treinamento atualmente versionado usa imagens de amostra do scikit-image e HUD/miras sintéticos. Isso ajuda a validar o pipeline, mas não demonstra melhoria em jogos reais. PSNR de patches artificiais não substitui comparação visual e métricas de cenas de gameplay retidas.
