# Ensemble, figuras e comparação das bandas

Scripts comuns às quatro versões. Só leem classificações e CSV já produzidos pelos 30.

| Script | O que faz | Saídas |
|---|---|---|
| `31_ensemble_ocupacao.py` | ensembles (maioria, ponderado, especialista, maioria + especialista) e concordância dos 4 modelos de 4 bandas, sem TTA | `D:\DL\Avaliacao\126_ocupacao` (sufixo `_ensemble`); cópia em `ensemble_4bandas/` |
| `31_ensemble_ocupacao_ndsm.py` | ensaios de ensemble com os modelos nDSM e os de 4 bandas com TTA | `D:\DL\Avaliacao\126_ocupacao_ensemble_nDSM` |
| `32_figuras_ocupacao.py` | as 13 figuras do capítulo (matplotlib + arcpy) | `D:\DL\Avaliacao\126_ocupacao_figuras` |
| `33_comparar_bandas.py` | RGB × RGB + nDSM × 4 bandas × 5 bandas, por modelo; `INCLUIR_SEM_TTA` mostra também as avaliações antigas sem TTA | `D:\DL\Avaliacao\126_ocupacao_comparacao_bandas` |

Os 31 importam as funções do `../1_4bandas_NIR/30_avaliar_ocupacao_TTA.py` por caminho relativo.
