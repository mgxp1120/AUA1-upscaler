# AUA1 — Machine Learning online (beta)

## Ativar

1. Abra o AUA1.
2. Marque **Machine Learning online (beta)**.
3. Selecione o jogo e clique em **Iniciar**.
4. Use IA **Leve** ou **Alta** para que os parâmetros aprendidos influenciem a composição. A confiança temporal só influencia o resultado quando **Temporal** também está ligado.
5. A linha abaixo da caixa mostra o número de amostras e os indicadores de textura, HUD-like e movimento.

A função fica desligada por padrão. Desmarcar a caixa durante a sessão interrompe a thread de aprendizado e deixa de coletar amostras.

## Pipeline

- A cada 120 frames processados, `cs_learn` gera uma observação 32×32 na GPU com filtragem espacial de 4×4 taps por texel de saída.
- Três texturas staging e queries `D3D11_QUERY_EVENT` formam uma fila curta de readback. O caminho de renderização consulta a conclusão sem flush e mapeia apenas uma amostra pequena já concluída.
- Se os três slots estiverem ocupados, o AUA1 descarta a amostra. O render nunca aguarda o worker.
- Uma thread de CPU extrai estatísticas de luminância, densidade de bordas, contornos nos limites e diferença entre amostras consecutivas.
- Um micro-regressor linear é atualizado por SGD com taxa 0,012 usando pseudo-rótulos conservadores. Os quatro resultados ajustam gradualmente o ganho neural, a proteção HUD-like, a confiança temporal e o limite do resíduo.
- O perfil aprendido é salvo ao encerrar o aprendizado em `%LOCALAPPDATA%\AUA1\profiles\<executável>.ini` e reutilizado na próxima sessão desse executável.

Nenhum frame ou screenshot é gravado em disco pelo aprendizado online. Só os coeficientes do pequeno modelo são persistidos.

## Limites

Este recurso é um **adaptador online experimental**, não um DLSS independente. O overlay não recebe a imagem nativa HR, jitter subpixel ou vetores de movimento verdadeiros do motor do jogo. Portanto, os pseudo-rótulos descrevem estrutura de imagem e consistência, não erro contra uma referência nativa. O sistema não modifica os pesos convolucionais Leve/Alta e não pode garantir melhoria visual em todo jogo. A heurística HUD-like não é uma classificação semântica de texto, mira, minimapa ou barras.

O custo real da amostragem e a qualidade perceptual precisam ser testados no Windows com jogos reais e a GPU de destino. Em caso de artefatos, desative a opção; para apagar o aprendizado de um jogo, remova o arquivo `.ini` correspondente na pasta `profiles`.
