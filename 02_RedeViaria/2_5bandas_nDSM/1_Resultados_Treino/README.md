# Registos dos treinos – 5 bandas (R, G, B, NIR, nDSM)

Registos gravados pelo `43_Treino_RViaria_ndsm.py`. Cada pasta `<modelo>_registo` tem:

- `parametros.json`: configuração do treino, número de chips, número de bandas, modelo de
  4 bandas equivalente e versões do software;
- `mensagens.txt`: mensagens do `TrainDeepLearningModel`, com a perda e as métricas por época;
- `resumo.json`: início, fim, duração, estado, lote e taxa de aprendizagem usada.

`resumo_treinos.csv` é o resumo de todas as experiências de `D:\DL\Modelos\126_RViaria_nDSM`:

| Experiência | Estado | Nota |
|---|---|---|
| `mtre_rede_viaria_ndsm_resnet50_b8_lrauto_teste_20261126_1133` | concluído | teste de 1 época (54 min): confirmou que o MTRE aceita as 5 bandas |
| `mtre_ferrovia_ndsm_resnet50_b8_lrauto_treino_20261126_1547` | erro | arrancou ao mesmo tempo que o treino da rede viária e foi interrompido; não usado |
| `mtre_rede_viaria_ndsm_resnet50_b8_lrauto_treino_20261126_1339` | concluído | **modelo usado** |
| `mtre_ferrovia_ndsm_resnet50_b8_lrauto_treino_20261127_0634` | concluído | **modelo usado** |

`epocas_treinos.csv` junta as épocas dos dois modelos usados, extraídas dos `mensagens.txt`
(mesmo formato do `1_4bandas_NIR/1_Resultados_Treino/epocas_treinos.csv`).
