# AUA1 — relatório de auditoria da sincronização

Data: 27/12/2026

## Escopo da revisão

Foram examinados o executável C++/D3D11, shaders HLSL, controlador de ML online, pesos embarcados e backups, scripts e testes de treinamento, workflow CI, CMake, documentação e inventário de dados/artefatos.

## Achados confirmados no código

1. **A opção de sincronização não sincronizava com VBlank.** O controle chamado “Ritmo adaptativo” habilitava a espera no waitable object e limitava a fila, mas a chamada de apresentação permanecia `Present(0, DXGI_PRESENT_DO_NOT_WAIT)`. No modelo flip, esse intervalo zero não sincroniza a apresentação ao VBlank. Agora o modo ligado chama `Present(1, 0)`; o modo desligado conserva a apresentação imediata.
2. **A fila de apresentação e a cadência do jogo eram conceitos misturados.** `SetMaximumFrameLatency(1)` e o waitable object limitam quantos frames podem ficar enfileirados; não são um relógio de VBlank. A interface passou a se chamar “VSync do monitor” e a documentação separa esses papéis.
3. **O gate de GPU tinha uma leitura fora do array.** Após reduzir os slots para `std::array<Slot, 1>`, `pendingCount()` continuava a acessar `slots_[1]`. A função agora percorre o array e há teste específico para impedir regressão.
4. **A thread descobria a conclusão da GPU por polling.** Com uma única query em voo, a verificação a cada 8 ms poderia atrasar a retomada em até quase esse intervalo. Foi introduzido sinal por D3D11.4 fence + evento Win32, que acorda o loop; drivers sem essa interface continuam usando `D3D11_QUERY_EVENT` e polling de 2 ms apenas quando há trabalho à espera.
5. **O timestamp WGC não participava do agendamento.** `SystemRelativeTime` era calculado para idade/intervalo, mas não era usado para sincronizar apresentação. O novo modo usa VBlank do monitor, enquanto a captura continua dirigida por eventos WGC e drenada para a mais recente.

## Outras áreas revisadas

- Pipeline de runtime: WGC, cópia de textura, resize e alocação lazy, compute shaders, profiler GPU, apresentação DXGI, cursor/HUD, loop de mensagens, foco da janela, início/parada, perda de dispositivo e persistência de configurações.
- HLSL: busca de movimento, convoluções Leve/Alta, composição/resíduo, proteção heurística HUD-like e shader de nitidez.
- ML online: captura 32×32, readback assíncrono limitado, worker CPU, pseudo-rótulos e persistência por jogo.
- Treinamento: scripts PyTorch/NumPy, dataset e validação holdout por arquivo; artefatos candidatos e pesos originais/backups.
- Automação: CMake, FXC, workflow Windows, testes de frame pacing, shader e integração de treinamento.

Os pesos e as topologias da IA não foram alterados: não havia evidência de que retreinar a rede resolveria o defeito de sincronização.

## Limites importantes

O AUA1 usa Windows Graphics Capture. Ele recebe imagens do compositor, não os eventos internos de `Present` do jogo, motion vectors reais, profundidade ou jitter. Portanto, `Present(1,0)` sincroniza o overlay com o monitor, mas não faz o AUA1 conhecer a cadência exata do motor. Em taxas como 50 FPS num monitor de 72 Hz, a imagem mais recente pode ser repetida em alguns refreshes. Isso não é criação de frames adicionais.

`Present/s` conta chamadas de apresentação aceitas, não frames únicos do jogo nem scanout físico. O timestamp WGC é o QPC em que o compositor renderizou a captura; a idade exibida não é latência total até o pixel.

## Validação e próximos critérios

O workflow Actions deve compilar em Windows com MSVC/FXC e rodar os testes automáticos. Isso comprova compilação e invariantes de código, não comportamento visual ou ganhos de FPS na RX 560. Não foi possível medir Watch Dogs 2/Subnautica, frametime real, tearing, VRAM ou latência final nesta sessão.

No PC de destino, compare a mesma cena com VSync do monitor ligado/desligado, IA desligada/Leve/Alta e Temporal isolado. Registre frametime do jogo, Captura, IA, Present, idade, fila, capturas substituídas, adiamentos GPU e recusas Present. Só atribuir a melhora à correção depois desse teste.
