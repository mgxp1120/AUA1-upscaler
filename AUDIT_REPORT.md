# AUA1 — relatório de auditoria final

Data: 2026-12-27

## Escopo verificado

- Código C++ principal (`src/main.cpp`) e adaptador online (`src/online_learning.h`).
- Todos os shaders HLSL (`src/shaders.hlsl`) e os arquivos de pesos HLSL.
- Configuração CMake e workflow Windows do GitHub Actions.
- Scripts de treinamento, obtenção de referências e preparação de dataset.
- Suíte de testes automatizados e documentação do projeto.

## Verificações executadas

- `python -m py_compile train.py train_hq.py tools/*.py tests/*.py`: aprovado.
- `python -m unittest discover -s tests -v`: 14 testes aprovados.
- Conferência dos 11 entrypoints de shader declarados no CMake: todos encontrados uma única vez no HLSL.
- Conferência de layout do constant buffer: `CB` no C++ tem 48 bytes e corresponde aos três blocos de 16 bytes declarados no HLSL.
- Conferência do fluxo de ML: amostragem GPU 32×32, três slots staging, consulta assíncrona, mapeamento `DO_NOT_WAIT`, fila limitada e thread separada.
- Conferência do desligamento: o worker é encerrado e unido antes de persistir o perfil; os recursos auxiliares são liberados.

## Resultado e correções

Não foi reproduzido nenhum defeito adicional que justificasse uma alteração funcional arriscada no C++/HLSL. Os caminhos examinados estão coerentes entre si e os testes existentes passam. Por segurança, os pesos da rede e os shaders de reconstrução foram mantidos sem alterações nesta auditoria.

## Limitação importante

Este ambiente é Linux e não dispõe de MSVC, Windows SDK nem FXC/D3D11. Portanto, não foi possível compilar o executável Windows nem validar o bytecode HLSL gerado, a captura real de janelas, o overlay ou o comportamento em jogos. O workflow `.github/workflows/build.yml` executa essa compilação em `windows-latest`; o resultado do GitHub Actions continua sendo a validação final necessária.

O ML online permanece experimental: usa pseudo-rótulos derivados de estatísticas de imagem, não uma referência nativa de alta resolução. A auditoria não certifica ganho de qualidade visual nem ausência de custo perceptível em todas as GPUs.
