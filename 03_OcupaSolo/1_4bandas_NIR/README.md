# Ocupação do solo com 4 bandas (R, G, B, NIR)

Versão de referência: ortomosaico `D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif`, rótulos de `0_Preparacao/`.

| Passo | Script | Notas |
|---|---|---|
| 23 | `23_exportar_chips_ocupacao.py` | chips em `126_OcupacaoSolo\33_Training_unet` |
| 24 | `24_verificar_chips_sem_rotulo.py` | diagnóstico |
| 25 | `25_treinar_fase1_ocupacao.py` | U-Net, DeepLabV3 e PSPNet (ResNet-50) → `D:\DL\Modelos\126_ocupacao_2v` |
| 30 | `30_avaliar_ocupacao_TTA.py` | U-Net, DeepLabV3, PSPNet e o SAMLoRA (`D:\DL\Modelos\126_ocupacao_samlora`, previsões 0 → 9) → `D:\DL\Avaliacao\126_ocupacao_TTA` |

## Treinos (`1_Resultados_Treino/`)

| Treino | Data | Modelos (lote, tempo) | Paragem | Exatidão de validação |
|---|---|---|---|---|
| 1.º – sem representação = 0 (`ignore_classes [8]`, chips `23_Training`) | 03–08/11/2026 | SAMLoRA (8, 30,3 h), U-Net (8, 27,9 h; o lote 16 esgotou a memória), DeepLabV3 (16, 21,2 h), PSPNet (16, 30,6 h) | — | SAMLoRA 0,764; U-Net 0,766; DeepLabV3 0,915; PSPNet 0,896 |
| 2.º – sem representação = 9 (`ignore_classes [0,8]`, chips `33_Training_unet`) | 09–12/11/2026 | U-Net (8, 54,6 h), DeepLabV3 (8, 21,6 h), PSPNet (8, 9,2 h) | U-Net na época 44, DeepLabV3 nas 50 épocas, PSPNet na época 13 | U-Net 0,707; DeepLabV3 0,791; PSPNet 0,658 |

Os rótulos são os mesmos nos dois treinos; muda só o código do sem representação. Do 1.º treino só o SAMLoRA continua em uso. A exatidão de validação das redes ResNet no 1.º treino não é comparável com a do 2.º. O sem representação era 0, que estas redes tratam como NoData, e por isso deve ter ficado fora das contas. No 2.º treino é a classe 9 e entra nas contas. Em `2_treino_sem_repr_9/`, `treino_consola.txt` tem a saída da consola, com as perdas e a exatidão de cada época e as métricas por classe no fim.

Os dois 31 (`5_Avaliacao_Figuras/`) importam as funções deste 30, por isso o ficheiro tem de manter o nome e a pasta.

`2_Avaliacao/` tem os resultados com TTA; `2_Avaliacao/sem_TTA/` os da avaliação antiga sem TTA (script em `_arquivo/30_sem_TTA/30_avaliar_ocupacao_4bandas_NIR.py`, reconstruído a partir deste com a lista de modelos sem TTA). Os nomes `samlora_v1` e `*_v2` nas avaliações querem dizer sem representação = 0 e = 9.
