# AUA1 — AI Upscaling Anywhere 1

Upscaler de jogos em janela para Windows, com captura via Windows Graphics Capture e processamento GPU-resident em Direct3D 11. Inclui duas redes convolucionais pequenas que predizem resíduo de luminância para reconstrução 2×, composição adaptativa e um modo de apresentação rápido.

## Pipeline

`Windows Graphics Capture → cópia GPU local → CNN (opcional) → composição adaptativa/HUD-aware → swap chain`. Não há readback de pixels para a CPU no caminho normal.

## Requisitos

- Windows 10 2004 ou superior.
- GPU e driver compatíveis com Direct3D 11 (feature level 11_0).
- Jogo em modo janela; tela cheia exclusiva e HDR não são suportados.
- Se o jogo for executado como administrador, execute o AUA1 no mesmo nível.

## Controles

1. Abra o jogo em modo janela, preferencialmente em resolução inferior à do monitor.
2. Abra `AUA1.exe`, selecione a janela e clique em **Iniciar**.
3. Escolha IA **Desligada**, **Leve** ou **Alta**. O modo Alta tem maior custo de GPU.
4. Ajuste **Detalhe IA**: Conservadora (65%), Equilibrada (85%) ou Intensa (100%).
5. **Proteger HUD/texto** reduz a injeção neural sobre estruturas finas e bordas orientadas; é uma heurística visual, não um classificador semântico treinado.
6. O modo **Temporal** é opcional e usa estimação de movimento 8×8; pode reduzir instabilidade, mas aumenta o custo de GPU.
7. `Ctrl+Alt+A` alterna o modo IA; `Ctrl+Alt+S` para a captura. `Alt+Tab` oculta a saída e libera o cursor.

As resoluções Qualidade/Balanceado/Desempenho redimensionam a janela do jogo para aproximadamente 66,7%/60%/50% da área do monitor. Alguns jogos ignoram o redimensionamento; nesse caso, ajuste a resolução dentro do próprio jogo.

## Reconstrução adaptativa

O shader de composição estima atividade local, orientação de bordas, saturação e estabilidade após compensação de movimento. A força do resíduo é modulada para usar mais a rede em regiões texturizadas e proteger traços finos, texto e elementos de interface. Quando o modo Temporal está ativo, o pixel atual é comparado com o quadro anterior já compensado para evitar acumular histórico em regiões divergentes.

Isso não equivale a reconhecimento semântico de HUD, mira, terreno ou vegetação. O projeto ainda não contém um detector treinado para essas classes nem vetores de movimento fornecidos pelo jogo. A rede opera em luminância e pode produzir detalhes plausíveis, mas não recupera informação original que não esteja nos frames.

## Compilar

O projeto usa CMake, MSVC, Windows SDK e FXC (`fxc.exe`). Em um Developer PowerShell para Visual Studio:

```powershell
cmake -S . -B out -A x64
cmake --build out --config Release
```

O workflow do GitHub Actions existente também compila em `windows-latest` e publica o artefato `AUA1.exe`.

## Retreino opcional

O modelo Alta pode incorporar capturas próprias de jogos. Coloque imagens HR lossless em `training_data/hr` e execute:

```powershell
pip install numpy scikit-image pillow
python train_hq.py
```

O script combina imagens genéricas/sintéticas com as capturas fornecidas, gerando entradas LR por downsampling. O novo arquivo `src/weights_hq.hlsli` substitui os pesos atuais. Faça backup e avalie cenas não usadas no treino antes de adotar os pesos: um conjunto pequeno ou repetitivo pode causar overfitting. Para usar outra pasta, defina `AUA1_TRAINING_DATA`.

## Limitações e validação

- Os pesos entregues permanecem iguais aos da versão recebida: este pacote não inventa pesos sem dataset e validação real.
- O estimador de movimento é aproximado, não usa motion vectors nativos do motor e pode falhar em cenas rápidas, partículas ou cortes.
- O impacto no FPS varia conforme jogo, resolução, GPU e modo selecionado; não há promessa de perda zero.
- Não há benchmark A/B de qualidade ou FPS executado neste ambiente. Confirme o build no GitHub Actions e compare no mesmo jogo/cena/preset.
