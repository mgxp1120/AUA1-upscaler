# Referências de treino abertas (baixadas sob demanda)

O repositório **não redistribui** screenshots de terceiros. O script `tools/fetch_reference_dataset.py` os baixa diretamente do Wikimedia Commons na máquina do usuário e grava um manifesto com tamanho e SHA-256. Verifique sempre a página de origem e cumpra a atribuição/licença antes de compartilhar qualquer dataset derivado.

| ID | Jogo/simulador | Classe de resolução | Página de origem | Licença indicada na página |
|---|---|---:|---|---|
| `supertuxkart-1080` | SuperTuxKart 0.9 | 1920×1031 (1080p-class) | https://commons.wikimedia.org/wiki/File:Supertuxkart-0.9-screenshot-1.jpg | CC BY 3.0 |
| `flightgear-1080` | FlightGear | 1920×1021 (1080p-class) | https://commons.wikimedia.org/wiki/File:Fgfs-screen.jpg | GPL-2.0-or-later |
| `openttd-1080` | OpenTTD 1.11 | 1920×1080 (1080p) | https://commons.wikimedia.org/wiki/File:OpenTTD-1.11.0-nl.png | GPL-2.0 (autoria indicada via créditos OpenTTD/OpenGFX) |
| `0ad-1440` | 0 A.D. Alpha 23 | 2560×1440 (1440p) | https://commons.wikimedia.org/wiki/File:0ad-alpha23.jpg | GPL-2.0-or-later e CC BY-SA 3.0 (consulte a página) |
| `0ad-4k-class` | 0 A.D. | 6400×4800 (imagem fonte de alta resolução, classe 4K+) | https://commons.wikimedia.org/wiki/File:Screenshot0003_0_A.D._15052019.png | GFDL 1.2+ e CC BY-SA 4.0/3.0/2.5/2.0/1.0 (consulte a página) |

A imagem 6400×4800 não é um frame UHD 16:9; é uma referência grande de alta resolução (82,14 MB no original). As imagens 1080p/1440p não substituem um conjunto amplo: adicione capturas próprias de diferentes jogos, mapas, cenas, condições de iluminação e escalas, mantendo sempre o mesmo frame nativo como alvo HR. Antes de redistribuir dataset ou pesos treinados com esses arquivos, verifique as obrigações de atribuição e compartilhamento indicadas nas páginas de origem.

## Baixar

```powershell
python -m pip install pillow
python tools/fetch_reference_dataset.py
```

Para excluir o arquivo de alta resolução: `python tools/fetch_reference_dataset.py --skip-large`.
