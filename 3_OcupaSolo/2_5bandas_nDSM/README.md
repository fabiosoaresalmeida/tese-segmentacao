# Ocupação do solo com 5 bandas (R, G, B, NIR, nDSM)

Ortomosaico `D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126_ndsm\126_nDSM_5bandas_v2.tif` (nDSM DGT 2025, 0–40 m em 8 bits), rótulos de `0_Preparacao/` (sem representação = 9).

| Passo | Script | Notas |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` | chips em `126_OcupacaoSolo\33_Training_nDSM` |
| 24 | `24_verificar_chips_sem_rotulo.py` | diagnóstico |
| 25 | `25_treinar_ocupacao.py` | DeepLabV3 (ResNet-50) e SAMLoRA (ViT-B) → `D:\DL\Modelos\126_ocupacao_nDSM` |
| 30 | `30_avaliar_ocupacao_TTA.py` | → `D:\DL\Avaliacao\126_ocupacao_nDSM_TTA` (nomes sem o sufixo `_tta`) |

## Treino (`1_Resultados_Treino/`)

13–15/11/2026, chips `33_Training_nDSM`, `ignore_classes [0,8]`, lote 8, as 5 bandas usadas (`ExtractBands [0, 1, 2, 3, 4]`):

| Modelo | Tempo | Exatidão de validação |
|---|---|---|
| DeepLabV3 | 1340,7 min (22,3 h) | 0,780 |
| SAMLoRA | 1933,9 min (32,2 h) | 0,782 |

Tempo total: 54,6 h. Os modelos foram gravados em `D:\DL\Modelos\126_modelos_ocupacao_nDSM`, que depois passou a chamar-se `126_ocupacao_nDSM`.

Só se treinaram os dois melhores modelos de 4 bandas. O ensemble com estes modelos é o `5_Avaliacao_Figuras/31_ensemble_ocupacao_ndsm.py`.

`2_Avaliacao/` tem os resultados com TTA; `2_Avaliacao/sem_TTA/` os da avaliação antiga (script em `_arquivo/30_sem_TTA/30_avaliar_ocupacao_5bandas_nDSM.py`).
