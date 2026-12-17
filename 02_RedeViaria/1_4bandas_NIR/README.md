# Modelos de 4 bandas (R, G, B, NIR) – rede viária e ferrovia

Modelos de referência da rede viária, treinados com o ortomosaico de 4 bandas da folha 126
(`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico\126.tif`: R, G, B, NIR, 0,5 m). As outras
variantes (`2_5bandas_nDSM`, `3_3bandas_RGB`, `4_4bandas_RGB_nDSM`) usam os mesmos
parâmetros e são comparadas com estes modelos.

| Modelo | Tarefa | Chips | Pasta dos modelos |
|---|---|---|---|
| Multi-Task Road Extractor (MTRE), LinkNet + ResNet-50 | rede viária (binário) | 6694 × 512 | `D:\DL\Modelos\126_RViaria` |
| Multi-Task Road Extractor (MTRE), LinkNet + ResNet-50 | ferrovia (binário) | 226 × 512 | `D:\DL\Modelos\126_RViaria` |
| U-Net, ResNet-50 | rede viária (binário) | 24 616 × 256 | `D:\DL\Modelos\126_RViaria_Resnet50` |

O MTRE só aceita duas classes, por isso há um MTRE para a rede viária (via pavimentada e não
pavimentada juntas) e outro para a ferrovia. O U-Net multiclasse (pavimentada / não pavimentada /
ferrovia) não aprendeu em três tentativas e foi abandonado; ficou o U-Net binário da rede viária,
para comparar com o MTRE.

## Conteúdo

```
1_4bandas_NIR/
├── MTRE/
│   ├── 42_Export_RViaria.py          chips 512 × 512 (passo 256) da rede viária e da ferrovia
│   └── 43_Treino_RViaria.py          treino dos dois MTRE
├── UNet/
│   ├── 42_Export_RViaria_unet.py     chips 256 × 256 (passo 128) da rede viária
│   └── 43_Treino_RViaria_LR_fixo.py  treino do U-Net binário (LR do LR Finder limitado)
├── 44_avaliar_4bandas.py             avaliação dos três modelos
├── 46_uniao_MTRE_Unet_RViaria.py     avaliação da união das máscaras MTRE + U-Net
├── 1_Resultados_Treino/              registos dos treinos (ver o README da pasta)
└── 2_Avaliacao/                      CSV das corridas oficiais do 44 e do 46
```

## Ordem de execução

Pré-requisito: os scripts de `0_Preparacao` (40a, 40b, 41 e 41b), que criam a área de treino
(`area_treino.shp`) e as etiquetas binárias (`etiquetas_rede_viaria_binario.shp`,
`etiquetas_ferrovia_binario.shp`).

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `MTRE/42_Export_RViaria.py` | Exporta os chips (Classified Tiles, 512 × 512, passo 256, só chips com vias, dentro da área de treino) | `Training\rede_viaria_chip512_binario`, `Training\ferrovia_chip512_binario` |
| 2 | `MTRE/43_Treino_RViaria.py` | Treina os dois MTRE, um a seguir ao outro | `mtre_rede_viaria_resnet50_b8_lrauto_treino_20261016_1137`, `mtre_ferrovia_resnet50_b8_lrauto_treino_20261017_0209` |
| 3 | `UNet/42_Export_RViaria_unet.py` | Exporta os chips do U-Net (256 × 256, passo 128; só CPU, sem processamento paralelo) | `Training\rede_viaria_chip256_unet_binario` |
| 4 | `UNet/43_Treino_RViaria_LR_fixo.py` | Estima o LR com o LR Finder, limita-o a 1e-4–1e-3 e treina o U-Net com esse valor fixo | `unet_resnet50_rede_binario_b8_binario_lrlim_treino_20261102_1429` |
| 5 | `44_avaliar_4bandas.py` | Inferência nas 3 ortos de teste, vetorização em 3 versões e métricas | CSV em `D:\DL\Avaliacao\126_RViaria` |
| 6 | `46_uniao_MTRE_Unet_RViaria.py` | União das máscaras do MTRE e do U-Net, avaliada como no 44 | `uniao_*_<corrida>.csv` em `D:\DL\Avaliacao\126_RViaria` |

Os passos 1–2 (MTRE) e 3–4 (U-Net) são independentes. O 46 usa as inferências do 44 (os
`<modelo>\<folha>_classificado.tif` de `D:\DL\Avaliacao\126_RViaria`); se faltar alguma, o 46 fá-la.

Os scripts executam-se na linha de comandos (`arcgispro-py3`). O 44 só tem a configuração da
avaliação; o código está em `5_Avaliacao_Figuras/comum_avaliacao.py`.

## Treino

Parâmetros comuns: ResNet-50, lote 8, 10 % de validação, até 50 épocas (100 na ferrovia, que tem
poucos chips) e paragem automática pela perda de validação.

| Modelo | Argumentos | Taxa de aprendizagem | Épocas | Melhor época | valid_loss | Dice | Duração |
|---|---|---|---|---|---|---|---|
| MTRE rede viária | `gaussian_thresh 0.76;orient_bin_size 20;mtl_model linknet` | 2,71e-4 (automática) | 25 | 18 | 0,1152 | 0,934 | 872 min |
| MTRE ferrovia | igual | 1,30e-4 (automática) | 53 | 46 | 0,0471 | 0,962 | 39 min |
| U-Net rede viária | `class_balancing True` | 5,01e-4 (LR Finder limitado) | 19 | 12 | 0,0488 | 0,198 | 1120 min |

O U-Net nunca passou de um Dice de cerca de 0,2 na validação (precisão 0,75 e recall 0,30 da
rede viária no fim do treino). Os registos completos estão em `1_Resultados_Treino`.

## Avaliação

Ortos de teste: 126-I-2, 126-III-4 e 126-IV-1. A inferência é feita sobre cada orto com 32 m
espelhados à volta e recortada à extensão original. Cada máscara prevista é vetorizada em três
versões (`bruto`, `pos` e `centerline`) e avaliada por píxel, por píxel com tolerância e sobre
os eixos (completeness, correctness e quality de Wiedemann, com 2, 3 e 5 m). O processo está
descrito no README da pasta `02_RedeViaria`.

Corridas oficiais em `2_Avaliacao/`:

- `*_20261103_101943.*`: 44, com os três modelos;
- `uniao_*_20261103_150702.*`: 46, com o MTRE, o U-Net e a união (o MTRE e o U-Net têm os mesmos
  valores da corrida do 44).

Eixos, TOTAL das 3 ortos de teste, tolerância de 3 m:

| Modelo | Versão | Completeness | Correctness | Quality |
|---|---|---|---|---|
| MTRE rede viária | bruto | 0,617 | 0,829 | 0,545 |
| MTRE rede viária | pos | 0,611 | 0,835 | 0,540 |
| MTRE rede viária | centerline | 0,598 | 0,828 | 0,528 |
| U-Net rede viária | bruto | 0,209 | 0,936 | 0,199 |
| U-Net rede viária | pos | 0,198 | 0,933 | 0,187 |
| U-Net rede viária | centerline | 0,197 | 0,929 | 0,187 |
| União MTRE + U-Net | bruto | 0,618 | 0,829 | 0,546 |
| União MTRE + U-Net | pos | 0,613 | 0,834 | 0,541 |
| União MTRE + U-Net | centerline | 0,594 | 0,832 | 0,526 |
| MTRE ferrovia ¹ | bruto | 0,564 | 0,161 | 0,143 |
| MTRE ferrovia ¹ | pos | 0,559 | 0,179 | 0,157 |
| MTRE ferrovia ¹ | centerline | 0,572 | 0,152 | 0,137 |

¹ Valores da corrida `20261127_111650` (em `2_5bandas_nDSM/2_Avaliacao`), já com a correção do
recorte das linhas extraídas. Na corrida `20261103_101943` a correctness da ferrovia em `bruto` e
`pos` está subestimada (0,077 e 0,069). A rede viária não foi afetada.

- O MTRE é claramente o melhor modelo da rede viária: deteta cerca de 60 % da rede com uma
  correctness de cerca de 0,83.
- O U-Net é muito conservador: o que deteta está quase sempre certo (correctness 0,93), mas só
  encontra cerca de 20 % da rede.
- A união quase não acrescenta ao MTRE (+0,001 de quality em `bruto` e `pos`): o que o U-Net
  deteta, o MTRE já detetava.
- Na rede viária, o pós-processamento quase não melhora a correctness (+0,006 em `pos`) e perde
  alguma completeness, por isso a versão `bruto` tem a melhor quality. Na ferrovia, que
  tem muitos fragmentos falsos, a versão `pos` é a melhor.
- A ferrovia tem uma correctness muito baixa: a maior parte do que é extraído são outros
  elementos lineares (estradas, caminhos), incluindo 2,5 km na 126-IV-1, que não tem ferrovia.
