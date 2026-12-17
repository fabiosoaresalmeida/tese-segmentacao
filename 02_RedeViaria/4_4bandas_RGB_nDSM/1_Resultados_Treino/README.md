# Registos dos treinos – 4 bandas (R, G, B, nDSM)

- `resumo_treinos.csv`: resumo das experiências de `D:\DL\Modelos\126_RViaria_RGB_nDSM`, gravado
  pelo `43_Treino_RViaria_rgb_ndsm.py` (os dois treinos, ambos concluídos e usados).
- `epocas_treinos.csv`: épocas dos dois modelos, extraídas do log da consola do 43 (mesmo formato
  das outras variantes).

| Modelo | Épocas | Melhor época (valid_loss) | valid_loss | mIoU | Dice | Taxa de aprendizagem | Duração |
|---|---|---|---|---|---|---|---|
| `mtre_rede_viaria_rgb_ndsm_resnet50_b8_lrauto_treino_20261209_0324` | 30 | 23 | 0,1051 | 0,952 | 0,951 | 2,71e-4 | 1072 min |
| `mtre_ferrovia_rgb_ndsm_resnet50_b8_lrauto_treino_20261209_2115` | 72 | 65 | 0,0320 | 0,967 | 0,968 | 1,30e-4 | 53 min |

Na ferrovia, o Dice fica abaixo de 0,1 até à época 11 (o modelo prevê só fundo) e só depois
converge, como nas outras variantes.

Ainda faltam as pastas `<modelo>_registo` (`parametros.json`, `mensagens.txt`, `resumo.json`), que
estão em `D:\DL\Modelos\126_RViaria_RGB_nDSM`.
