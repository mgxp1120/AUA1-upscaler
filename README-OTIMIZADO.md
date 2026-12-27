# AUA1 — evolução da inferência adaptativa

Este pacote atualiza o código-fonte do AUA1 sem alterar os pesos da rede nem a configuração existente do GitHub Actions.

## Alterações

- Mantém o caminho direto pelo pixel shader quando IA e Temporal estão desligados, evitando o dispatch de composição em resolução de saída.
- Mantém alocação sob demanda dos buffers de IA, movimento e histórico.
- Adiciona controle em tempo real de intensidade neural (65%, 85%, 100%).
- Adiciona proteção HUD/texto, ligada por padrão, baseada em contraste local, orientação de borda, atividade e saturação. É uma heurística leve, não um detector semântico.
- Modula o resíduo neural por atividade de textura e reduz sua influência em traços finos e pixels muito saturados.
- Com Temporal ativo, compara luminância atual e anterior após compensação de movimento por bloco 8×8; usa essa estabilidade para decidir quanto histórico pode ser reutilizado.
- Mantém o sampler linear/clamp explícito e os limites dos shaders compute.
- Expande o constant buffer para transportar intensidade neural e flags de composição, alinhado em 48 bytes.
- Permite retreinar o modelo Alta com capturas próprias em `training_data/hr` (opt-in; os pesos incluídos não foram modificados).

## Instalação

Este é um pacote completo do repositório, exceto a pasta `.github`. Extraia na raiz do clone existente e aceite substituir os arquivos correspondentes. Preserve o `.github/workflows/build.yml` já presente no repositório.

## Limites técnicos

Não foi adicionado classificador semântico treinado para reconhecer cada HUD/mira/texto/terreno/vegetação. A proteção atual usa características espaciais e estabilidade temporal baratas, apropriadas para preservar detalhes finos, mas não identifica a semântica de um objeto. Também não há motion vectors do motor do jogo.

Os pesos foram preservados porque o ZIP original não contém capturas de jogos nem validação objetiva que sustente um retreino melhor. O novo caminho de treinamento aceita capturas HR próprias para um retreino posterior e controlado.

## Validação

Os scripts Python podem ser verificados localmente; o build nativo depende de MSVC, Windows SDK e FXC no Windows. O runner GitHub Actions do repositório compilou a versão recebida, mas as alterações deste pacote ainda precisam passar pelo workflow Windows. Não foram executados benchmarks de FPS ou comparações visuais num PC de jogo neste ambiente.
