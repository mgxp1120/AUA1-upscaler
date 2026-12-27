AUA1 — dataset opcional para retreino do modelo Alta

Coloque aqui capturas próprias de jogos em resolução alta (PNG/JPG/BMP/WebP).
As imagens são usadas como alvos HR e o train_hq.py gera entradas LR por
downsampling sintético. Não coloque imagens privadas ou material sem direito
de uso. Use pelo menos algumas dezenas de cenas variadas (terreno, vegetação,
construções, interfaces e texto) para evitar especialização excessiva.

Para usar outra pasta, defina a variável de ambiente AUA1_TRAINING_DATA antes
de executar train_hq.py. Requer: pip install numpy scikit-image pillow.

Aviso: retreinar substitui src/weights_hq.hlsli. Faça backup, avalie imagens
que não entraram no treino e compare PSNR/SSIM e cenas reais antes de usar.
