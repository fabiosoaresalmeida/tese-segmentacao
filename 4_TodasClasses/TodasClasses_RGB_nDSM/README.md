# Todas as classes com RGB + nDSM

Treino e avaliação do modelo com **todas as classes** (vegetação, água, sem representação, construções, vias e ferrovia) usando o ortomosaico **RGB + nDSM de 4 bandas**. O objetivo é comparar com os mesmos modelos de 4 bandas RGB + NIR (pasta de cima, `4_TodasClasses`) e só com RGB (`TodasClasses_RGB`).

O ortomosaico é `D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126_ndsm\126_RGB_nDSM.tif`, feito pelo `0_Ortomosaico\04b_Adiciona_nDSM_RGB.py`:

- bandas 1-3: o RGB do `Ortomosaico_RGB\126.tif`;
- banda 4: a banda 5 do `126_nDSM_5bandas_v2.tif`, ou seja, o nDSM em 8 bits (0-40 m escalados para 0-255, 0,157 m por nível).

## Equivalência com os outros modelos de todas as classes

Os scripts desta pasta não alteram os originais. Importam o **53**, o **54** e o **55** da pasta de cima, mudam só a configuração (ortomosaico, pastas e nomes dos modelos) e correm o `main()` de cada um. Tudo o resto é igual:

- rótulos de treino e de teste, e máscara das 13 ortos de treino (do 52);
- chips de 256 × 256 com passo de 128 (`ALL_TILES`, *Classified Tiles*);
- modelos SAMLoRA (ViT-B), DeepLabV3 e U-Net (ResNet-50);
- lote 8 (4 e 2 se faltar memória), até 50 épocas com paragem pela perda de validação, taxa de aprendizagem de 2 × 10⁻⁴, 10 % de validação, `FREEZE_MODEL`, `class_balancing True;ignore_classes [0]`;
- ortos de teste 126-I-3, 126-II-4 e 126-IV-3, com contexto de 256 m e TTA;
- métricas e agrupamentos do 55 (completa, generalizada, rede viária, ocupação sem construções e vias…).

Tal como no modelo RGB + NIR, há 4 bandas: os pesos da 4.ª banda começam aleatórios. Os dois modelos só diferem no conteúdo dessa banda (nDSM ou NIR), o que faz desta a comparação mais direta.

## Ordem de execução

| Passo | Script | O que faz | Tempo | Saída |
|---|---|---|---|---|
| 1 | `1_verificar_orto_rgb_ndsm.py` | Confirma o `126_RGB_nDSM.tif`: 4 bandas de 8 bits, grelha igual à do 126 RGB, bandas 1-3 iguais ao RGB e banda 4 igual ao nDSM do ficheiro de 5 bandas numa amostra; não o cria | minutos | — |
| 2 | `2_exportar_chips_rgb_ndsm.py` | Exporta os chips com o 53; confirma que têm 4 bandas e o mesmo número de chips da versão RGB + NIR | horas (CPU) | `126_TodasClasses\53_Training\chips_todas_rgb_ndsm_256_128` |
| 3 | `3_treinar_rgb_ndsm.py` | Treina os 3 modelos com o 54 (salta os já treinados) | ~20–32 h por modelo (GPU) | `D:\DL\Modelos\126_todas_classes_rgb_ndsm\<modelo>` |
| 4 | `4_avaliar_rgb_ndsm_TTA.py` | Avalia com TTA com o 55 (salta os modelos sem `.emd`) | ~2–3 h | `D:\DL\Avaliacao\126_todas_classes_rgb_ndsm_TTA` |
| 5 | `5_comparar_variantes.py` | Compara RGB + NIR, RGB e RGB + nDSM por agrupamento: métricas globais e F1 por classe, com as diferenças do RGB + nDSM contra o RGB e contra o RGB + NIR | segundos | `comparacao_variantes.txt` e dois CSV na pasta da avaliação RGB + nDSM |
| — | `9_cadeia_todas_rgb_ndsm.py` | Corre os passos 1 a 5 sem vigilância, com verificações no arranque, nova tentativa em caso de erro e o Windows mantido acordado | — | `log_cadeia_todas_rgb_ndsm.txt` |

A exportação dos chips corre no CPU e pode ser feita com outro treino a decorrer. O treino só deve começar com a GPU livre: na cadeia, indicar o PID desse treino em `ESPERAR_PID`.

## Configuração

Os caminhos estão todos no `comum_todas_rgb_ndsm.py`. Esta pasta fica dentro de `4_TodasClasses` (`Python\4_TodasClasses\TodasClasses_RGB_nDSM`). Os scripts originais 53, 54 e 55 são procurados na pasta de cima, depois em `Python\4_TodasClasses`, nesta pasta e em `Python`.

O 5 lê as avaliações em `D:\DL\Avaliacao\126_todas_classes_TTA` (RGB + NIR) e `D:\DL\Avaliacao\126_todas_classes_rgb_TTA` (RGB). Se uma delas ainda não existir, essa variante é saltada com um aviso.

O 55 confirma que o modelo tem o mesmo número de bandas do ortomosaico. Como os modelos RGB + NIR também têm 4 bandas, essa verificação não distingue os dois ortomosaicos: o caminho certo é garantido pelo `comum_todas_rgb_ndsm.py`.
