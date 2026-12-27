# Artefatos de treino

- `backups/weights_leve_original_from_upload.hlsli` e `backups/weights_alta_original_from_upload.hlsli` são cópias byte a byte dos pesos que vieram no ZIP recebido.
- `weights_leve_candidate.json` e `weights_alta_candidate.json` guardam os parâmetros de treino e as métricas de validação.
- `advanced_training_summary.json` resume o ajuste dos dois modelos.
- Os `.hlsli` candidatos são cópias dos pesos promovidos em `src/`; ficam no pacote para comparação e podem ser regenerados pelo treinador.

As screenshots reais de jogos não são embutidas aqui. Consulte `../training_data/SOURCES.md` e execute o downloader quando houver conexão com a internet.
