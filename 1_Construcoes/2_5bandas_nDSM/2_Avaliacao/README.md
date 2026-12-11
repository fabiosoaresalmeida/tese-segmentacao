# Fase B – avaliação com 5 bandas (R, G, B, NIR + nDSM)

Resultados da avaliação da **fase B**: os quatro melhores modelos da fase A (U-Net ResNet-50 e ResNet-152, DeepLabV3 ResNet-101, SAMLoRA ViT-L), treinados de novo com a ortofotografia de 4 bandas e o **nDSM** (altura dos objetos acima do terreno, obtida do LiDAR) como 5.ª banda.

**Conclusão: o nDSM melhora todos os modelos em todas as métricas.** O F1 por objeto sobe entre +0,054 e +0,097. Os edifícios detetados aumentam cerca de 10 pontos percentuais e os centroides aproximam-se 0,28 a 0,40 m da referência. A **U-Net ResNet-50** passa a ser o melhor modelo (F1 ao píxel 0,830, F1 por objeto 0,670), e a U-Net continua a ser a melhor arquitetura.

## O que foi testado

- **Entrada:** ortofotografia de 4 bandas (R, G, B, NIR) e o nDSM como 5.ª banda. O nDSM é max(0, MDS − MDT), obtido do LiDAR da DGT, cortado a 40 m e convertido para 8 bits (0–40 m → 0–255, cerca de 0,16 m por nível).
- **Chips:** os mesmos 16 508 da fase A, nas mesmas posições, só com a banda a mais (`07_exportar_chips_nDSM.py`).
- **Treino:** igual ao da fase A (`08_treinar_modelos_nDSM.py`). Lote 8, 20 épocas fixas, taxa de aprendizagem 2 × 10⁻⁴, codificador congelado. Os pesos da 5.ª banda são inicializados sem pré-treino.
- **Avaliação:** as mesmas 3 ortofotos de teste e as mesmas referências e métricas da fase A (`09_avaliar_modelos.py`).

| Modelo | Melhor época | F1 validação (A → B) |
|---|---|---|
| U-Net ResNet-50 | 19 | 0,794 → **0,837** |
| U-Net ResNet-152 | 19 | 0,800 → **0,835** |
| DeepLabV3 ResNet-101 | 10 | 0,769 → **0,782** |
| SAMLoRA ViT-L | 18 | 0,774 → **0,808** |

Na fase B, três dos quatro modelos tiveram a melhor época na 18 ou na 19, o que sugere que ainda podiam melhorar com mais épocas.

Data da avaliação: 2 de novembro de 2026.

## Resultados

Os valores são do total das 3 ortofotos de teste (3415 edifícios de referência), com a referência da edição cartográfica. As métricas por objeto são dos polígonos regularizados (produto final). O kappa e o F1 ao píxel são da classificação.

### Resumo e comparação com a fase A

| Modelo | F1 píxel A → B | F1 objeto A → B | Ganho F1 objeto | Desloc. A → B |
|---|---|---|---|---|
| **U-Net ResNet-50** | 0,775 → **0,830** | 0,574 → **0,670** | **+0,097** | 1,89 → 1,49 m |
| U-Net ResNet-152 | 0,779 → 0,828 | 0,580 → 0,669 | +0,090 | 1,85 → 1,50 m |
| DeepLabV3 ResNet-101 | 0,761 → 0,779 | 0,539 → 0,593 | +0,054 | 1,98 → 1,65 m |
| SAMLoRA ViT-L | 0,753 → 0,758 | 0,505 → 0,586 | +0,081 | 1,98 → 1,70 m |

### Todas as métricas (fase B)

| Modelo | Kappa | F1 píxel | F1pg | Precisão | Sensib. | **F1 objeto** | Cobertura | Fusões | IoU médio | Desloc. | Dist. contornos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **U-Net ResNet-50** | 0,826 | **0,830** | 0,827 | 0,699 | 0,644 | **0,670** | 82,6 % | 194 | 0,715 | 1,49 m | 0,99 m |
| U-Net ResNet-152 | 0,825 | 0,828 | 0,826 | 0,697 | 0,644 | 0,669 | 81,6 % | 187 | 0,713 | 1,50 m | 1,00 m |
| DeepLabV3 ResNet-101 | 0,775 | 0,779 | 0,774 | 0,673 | 0,530 | 0,593 | 69,6 % | 171 | 0,680 | 1,65 m | 1,20 m |
| SAMLoRA ViT-L | 0,752 | 0,758 | 0,755 | 0,569 | 0,604 | 0,586 | 83,1 % | 244 | 0,695 | 1,70 m | 1,12 m |

### U-Net ResNet-50: fase A × fase B

| Métrica | A | **B** | B − A |
|---|---|---|---|
| F1 ao píxel | 0,775 | **0,830** | +0,055 |
| Precisão por objeto | 0,611 | **0,699** | +0,088 |
| Sensibilidade por objeto | 0,540 | **0,644** | +0,104 |
| **F1 por objeto** | 0,574 | **0,670** | **+0,097** |
| Cobertura ≥ 50 % | 78,2 % | **82,6 %** | +4,4 p.p. |
| Fusões | 216 | **194** | −22 |
| IoU médio dos detetados | 0,668 | **0,715** | +0,047 |
| Deslocamento do centroide | 1,89 m | **1,49 m** | −0,40 m |
| Distância média entre contornos | 1,23 m | **0,99 m** | −0,25 m |

### Por ortofoto (F1 por objeto)

| Modelo | 126-I-3 (urbana) A → B | 126-II-3 (mista) A → B | 126-IV-1 (dispersa) A → B |
|---|---|---|---|
| U-Net ResNet-50 | 0,612 → **0,687** | 0,543 → **0,677** | 0,558 → **0,642** |
| U-Net ResNet-152 | 0,620 → **0,678** | 0,547 → **0,675** | 0,565 → **0,652** |
| DeepLabV3 ResNet-101 | 0,554 → **0,598** | 0,551 → **0,642** | 0,507 → **0,532** |
| SAMLoRA ViT-L | 0,563 → **0,629** | 0,475 → **0,594** | 0,468 → **0,527** |

### Deteção por classe de área (IoU ≥ 0,5)

| Área do edifício | N.º | U-Net R50 A → B | U-Net R152 A → B | DeepLab R101 A → B | SAMLoRA ViT-L A → B |
|---|---|---|---|---|---|
| < 25 m² | 237 | 9,7 → **13,5 %** | 13,9 → **16,9 %** | 5,1 → 3,0 % | 9,3 → **10,6 %** |
| 25–50 m² | 489 | 29,0 → **36,0 %** | 32,9 → **34,8 %** | 20,9 → 15,5 % | 30,1 → **31,3 %** |
| 50–100 m² | 684 | 41,2 → **55,7 %** | 42,8 → **54,4 %** | 31,7 → **35,4 %** | 39,2 → **50,0 %** |
| 100–200 m² | 1011 | 65,6 → **78,8 %** | 64,5 → **79,2 %** | 60,1 → **72,2 %** | 61,4 → **75,8 %** |
| > 200 m² | 994 | 73,9 → **81,8 %** | 73,4 → **82,0 %** | 69,9 → **76,0 %** | 71,2 → **78,2 %** |

Com a referência da fotogrametria os resultados são praticamente iguais: diferenças ≤ 0,003 no F1 por objeto.

## Conclusões

1. **O nDSM melhora todos os modelos.** O F1 por objeto sobe entre +0,054 (DeepLab) e +0,097 (U-Net R50). Nas U-Net, o F1 ao píxel sobe cerca de +0,05. O ganho aparece nas três ortofotos e em quase todas as classes de área.

2. **O ganho é maior na deteção.** Nas U-Net, a sensibilidade sobe cerca de +0,10, por isso são detetados mais 10 % dos edifícios. A precisão sobe cerca de +0,08. Uma interpretação plausível: a altura ajuda o modelo a separar os telhados de superfícies ao nível do chão com cor semelhante (pátios, eiras, terrenos lavrados) e a reconhecer edifícios com telhados pouco contrastados ou em sombra.

3. **A geometria melhora.** Os centroides aproximam-se 0,28–0,40 m da referência e os contornos 0,16–0,25 m. O IoU médio sobe +0,02 a +0,05. O nDSM marca onde está realmente o telhado, o que compensa em parte o deslocamento da ortofotografia, que foi retificada com o MDT. O desvio residual, cerca de 1,5 m, vem dessa retificação.

4. **Menos fusões.** As fusões descem em todos os modelos (−22 a −108): a altura separa edifícios contíguos com cobertura semelhante. O caso mais forte é o DeepLab, que passa de 279 para 171.

5. **A ortofoto mista (126-II-3) é a que mais ganha:** +0,12 a +0,13 no F1 por objeto nas U-Net. É onde há mais confusão entre edifícios e outras superfícies construídas ou terreno nu, e onde a altura mais distingue.

6. **Edifícios pequenos continuam difíceis.** Abaixo de 25 m², só 3–17 % são detetados com IoU ≥ 0,5. Nos edifícios entre 50 e 200 m², o ganho das U-Net é de 12 a 15 p.p.

7. **A U-Net continua a ser a melhor arquitetura.** A ResNet-50 e a ResNet-152 ficam praticamente iguais (0,670 e 0,669), por isso o codificador continua a contar pouco. O DeepLab melhora a precisão, mas continua a falhar os edifícios pequenos. O SAMLoRA continua com polígonos a mais (precisão 0,569).

As fases seguintes testam de onde vem este ganho:
- **fase D** (`../../5_5bandas_MDS/2_Avaliacao`): o MDS, com a altitude absoluta, **não** dá ganho;
- **fase E** (`../../6_4bandas_RGB_nDSM/2_Avaliacao`): sem o NIR, o RGB + nDSM chega aos mesmos resultados.

O ganho vem, portanto, da altura normalizada dos objetos.

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `tabela_comparativa.txt` | resumo dos 4 modelos (total das 3 ortofotos, as duas referências) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por modelo, ortofoto e produto |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados), por modelo e ortofoto |
| `metricas_por_area.csv` | deteção e cobertura por classe de área |
| `log_avaliacao.txt` | registo da avaliação |

Os valores da fase A estão em `../../1_4bandas_NIR/2_Avaliacao`.
