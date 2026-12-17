# Todas as classes – folha 126

Segmentação semântica de **todas as classes de polígonos da carta num só modelo** (construções, rede viária, água, vegetação e sem representação), por deep learning no ArcGIS Pro 3.6. São comparados três modelos (SAMLoRA, DeepLabV3 e U-Net) e três combinações de bandas de entrada (RGB + NIR, RGB e RGB + nDSM).

| Experiência | Imagem de entrada | Modelos | Estado |
|---|---|---|---|
| **4 bandas** | Ortofotografia R, G, B, NIR (0,5 m) | SAMLoRA (ViT-B); DeepLabV3 e U-Net (ResNet-50) | treinado e avaliado |
| **3 bandas (RGB)** | Ortofotografia R, G, B (sem o NIR) | os mesmos 3 | treinado e avaliado |
| **RGB + nDSM** | Ortofotografia R, G, B + nDSM (sem o NIR) | os mesmos 3 | por treinar |

Não há modelo de 5 bandas (RGB + NIR + nDSM) com todas as classes. Por isso, a numeração das pastas salta o 2, para ficar igual à de `01_Construcoes`, `02_RedeViaria` e `03_OcupaSolo`.

## Classes

Os rótulos vêm da edição cartográfica da série M888 (shapefiles de 2018); a ortofotografia é de 2013.

| Código | Classe | Origem | Notas |
|---|---|---|---|
| 1 | Vinha | `a_vegetacao` (`A_Vinha`) | |
| 2 | Pomar e vinha | `a_vegetacao` (`A_Pomar_vinha`) | junta-se à Vinha no agrupamento "generalizada" |
| 3 | Pomar | `a_vegetacao` (`A_Pomar`) | |
| 4 | Arvoredo denso | `a_vegetacao` (`A_Arvoredo_denso`) | |
| 5 | Arvoredo esparso | `a_vegetacao` (`A_Arvoredo_esparso`) | |
| 6 | Mato denso ou arbustos | `a_vegetacao` (`A_Mato_denso_ou_arbustos`) | |
| 7 | Água | `a_hidro` (albufeira, rio de duas margens, lagoa) | |
| 9 | Sem representação | área da folha sem nenhum outro rótulo (sobretudo solo nu) | polígonos explícitos |
| 10 | Construção | `a_constr` completa | inclui piscinas e campos de jogos |
| 11 | Via pavimentada | `l_vias`: auto-estrada, estrada larga e estreita, arruamento | buffer de meia largura |
| 12 | Via não pavimentada | `l_vias`: acesso auto, caminho carreteiro, caminho de pé posto | buffer de meia largura |
| 13 | Ferrovia | `l_vias`: caminho de ferro | buffer de meia largura |
| 0 | NoData / sem polígono | – | ignorado no treino e na avaliação |

O código 8 (Ignorar) não é usado: no modelo de ocupação do solo era a classe das construções e das vias. Nas sobreposições, a precedência é **Construção > Via pavimentada > Ferrovia > Via não pavimentada > Água > Vegetação > Sem representação**; nas pontes fica a via.

## Estrutura

```
04_TodasClasses/
├── README.md
├── 0_Preparacao/                               comum às três combinações de bandas
│   ├── 51_rotulos_todas_classes.py             rótulos sem sobreposições, 12 classes
│   └── 52_separar_treino_teste_todas_classes.py zona de teste, máscara de treino, rótulos recortados
├── 1_4bandas_NIR/                              R, G, B, NIR
│   ├── 53_exportar_chips_todas_classes.py      chips 256 × 256, passo 128 (Classified Tiles)
│   ├── 54_treinar_todas_classes.py             SAMLoRA, DeepLabV3, U-Net
│   ├── 55_avaliar_todas_classes_TTA.py         avaliação com TTA e agrupamentos
│   ├── 1_Resultados_Treino/                    relatório, resumo e consola do 54
│   └── 2_Avaliacao/                            log, metricas_classe.csv, metricas_globais.csv, tabela_comparativa.txt
├── 3_3bandas_RGB/                              R, G, B (sem o NIR)
│   ├── comum_todas_rgb.py · 1 … 4 · 9_cadeia_todas_rgb.py · README.md
│   ├── 1_Resultados_Treino/
│   └── 2_Avaliacao/
├── 4_4bandas_RGB_nDSM/                         R, G, B, nDSM (sem o NIR)
│   ├── comum_todas_rgb_ndsm.py · 1 … 4 · 9_cadeia_todas_rgb_ndsm.py · README.md
│   ├── 1_Resultados_Treino/                    (vazio até ao treino)
│   └── 2_Avaliacao/                            (vazio até à avaliação)
├── 5_Avaliacao_Figuras/
│   ├── 56_comparar_bandas.py                   RGB + NIR × RGB × RGB + nDSM, a partir das 2_Avaliacao
│   └── comparacao_bandas/                      resultados do 56
└── _arquivo/
    └── 5_comparar_4bandas_rgb.py               comparação antiga só 4 bandas × RGB (substituída pelo 56)
```

As pastas `3_3bandas_RGB` e `4_4bandas_RGB_nDSM` não copiam o 53, o 54 e o 55: importam-nos de `1_4bandas_NIR` e mudam só o ortomosaico, as pastas e os nomes dos modelos. Por isso, as pastas têm de manter estes nomes umas em relação às outras. Os caminhos dos dados no `D:\` (chips, modelos e avaliações) não dependem desta organização.

## Cadeia de processamento

| N.º | Script | Entradas | Saídas |
|---|---|---|---|
| 51 | `0_Preparacao/51_rotulos_todas_classes.py` | `a_vegetacao.shp`, `a_hidro.shp`, `a_constr.shp`, `l_vias.shp`, ortomosaico | `rotulos_todas_classes.shp` (campo `classe`), `resumo_rotulos.csv` |
| 52 | `0_Preparacao/52_separar_treino_teste_todas_classes.py` | ortofotos individuais, rótulos do 51 | `zona_teste.shp`, `mascara_treino.shp`, `rotulos_treino.shp`, `rotulos_teste.shp`, relatório |
| 53 | `1_4bandas_NIR/53_exportar_chips_todas_classes.py` | ortomosaico, rótulos de treino, máscara | 30 892 chips 256 × 256 (passo 128), relatório com píxeis por classe |
| 54 | `1_4bandas_NIR/54_treinar_todas_classes.py` | chips | um modelo por pasta em `D:\DL\Modelos\126_modelos_todas_classes`, relatório e resumo |
| 55 | `1_4bandas_NIR/55_avaliar_todas_classes_TTA.py` | modelos, ortomosaico, rótulos e zona de teste | classificações, métricas por classe e globais, matrizes de confusão, tabela comparativa |
| 1–4, 9 | `3_3bandas_RGB/`, `4_4bandas_RGB_nDSM/` | o mesmo, com outro ortomosaico | ver o README de cada pasta |
| 56 | `5_Avaliacao_Figuras/56_comparar_bandas.py` | CSV das pastas `2_Avaliacao` | `comparacao_bandas.txt` e dois CSV |

**Parâmetros comuns:** ortos de teste 126-I-3, 126-II-4 e 126-IV-3 (as da ocupação do solo); 13 ortos de treino; lote 8; até 50 épocas com paragem antecipada pela perda de validação; taxa de aprendizagem 2 × 10⁻⁴; 10 % de validação; `FREEZE_MODEL`; `class_balancing True;ignore_classes [0]`. A avaliação usa contexto de 256 m e TTA.

## Resultados no teste

Total das 3 ortos de teste, agrupamento completo (12 classes), com TTA. Pormenores por classe e por agrupamento em `5_Avaliacao_Figuras/comparacao_bandas/comparacao_bandas.txt`.

| Modelo | Bandas | OA | kappa | mIoU | F1 macro |
|---|---|---|---|---|---|
| SAMLoRA | RGB + NIR | 0,771 | 0,714 | 0,460 | 0,582 |
| SAMLoRA | RGB | **0,787** | **0,734** | **0,485** | **0,604** |
| DeepLabV3 | RGB + NIR | 0,732 | 0,674 | 0,439 | 0,565 |
| DeepLabV3 | RGB | 0,744 | 0,687 | 0,453 | 0,581 |
| U-Net | RGB + NIR | 0,666 | 0,598 | 0,424 | 0,567 |
| U-Net | RGB | 0,722 | 0,664 | 0,458 | 0,597 |

Sem o NIR, os três modelos melhoraram em todas as métricas globais. Com 4 bandas, os pesos da 4.ª banda começam aleatórios e o backbone está congelado, o que pode explicar parte da diferença. A U-Net de 4 bandas parou na época 23 sem convergir; a de RGB treinou até à época 47.
