# Fase D – avaliação só com RGB (3 bandas)

Resultados da avaliação da **fase D**: os quatro modelos da fase C (U-Net ResNet-50 e ResNet-152, DeepLabV3 ResNet-101, SAMLoRA ViT-L) treinados **só com R, G e B**, sem NIR e sem nDSM.

**Conclusão: o NIR quase não contribui.** O modelo bem treinado, a U-Net ResNet-50, obtém só com RGB o mesmo F1 ao píxel da fase A (RGB + NIR) e um F1 por objeto até ligeiramente superior (0,596 contra 0,574). As diferenças entre os outros modelos explicam-se sobretudo pelo regime de treino, não pelas bandas. Juntar o nDSM ao RGB (fase E) dá +0,09 no F1 por objeto, por isso a informação que falta ao RGB é a altura, não o infravermelho.

## O que foi testado

| Fase | Bandas | Regime de treino |
|---|---|---|
| A | R, G, B, NIR | 20 épocas fixas |
| C | R, G, B, NIR + nDSM | 20 épocas fixas |
| **D** | **R, G, B** | **até 50 épocas com paragem antecipada** |
| E | R, G, B + nDSM | até 50 épocas com paragem antecipada |

Mantêm-se os chips (os mesmos 16 508, de 256 × 256 px com passo 128, nas mesmas posições), a avaliação (as mesmas 3 ortofotos de teste, com as mesmas referências e métricas) e os parâmetros de treino: lote 8, taxa de aprendizagem 2 × 10⁻⁴, codificador congelado. O ortomosaico RGB são as bandas 1–3 do ortomosaico de 4 bandas (`07_exportar_chips_RGB.py`).

**Diferença de regime:** a fase D usou até 50 épocas com paragem antecipada (`EPOCAS` e `PARAGEM` no `comum_RGB.py`). As fases A e C usaram 20 épocas fixas. O número de épocas efetivo variou muito entre modelos, por isso **as comparações A × D misturam o efeito das bandas com o do treino**.

| Modelo (fase D) | Épocas feitas | Melhor época | F1 validação |
|---|---|---|---|
| U-Net ResNet-50 (`unet_resnet50_b8_20261127_182626`) | 25 | 18 | 0,788 |
| U-Net ResNet-152 (`unet_resnet152_b8_20261129_121435`) | **12** | 6 | 0,758 |
| DeepLabV3 ResNet-101 (`deeplab_resnet101_b8_20261127_150815`) | **12** | 7 | 0,756 |
| SAMLoRA ViT-L (`samlora_vit_l_b8_20261128_103246`) | 34 | 33 | 0,804 |

A U-Net ResNet-152 e o DeepLab pararam na época 11, por causa das oscilações da perda de validação. Para comparação: uma U-Net ResNet-152 RGB treinada com 20 épocas fixas (`126_construcoes_rgb/unet_resnet152_b8_20261120_185829`) teve F1 de validação de 0,794 e a melhor época na 17. Esse modelo não foi avaliado nas ortofotos de teste; o registo do treino está em `../1_Resultados_Treino/unet_resnet152_20epocas/`.

Data da avaliação: 10 de dezembro de 2026.

## Resultados

Os valores são do total das 3 ortofotos de teste (3415 edifícios de referência), com a referência da edição cartográfica. As métricas por objeto são dos polígonos regularizados (produto final). O kappa e o F1 ao píxel são da classificação.

### Resumo dos quatro modelos (F1 por objeto)

| Modelo | A (RGB+NIR) | C (RGB+NIR+nDSM) | **D (RGB)** | E (RGB+nDSM) | D − A | E − D |
|---|---|---|---|---|---|---|
| U-Net ResNet-50 | 0,574 | 0,670 | **0,596** | 0,687 | +0,022 | +0,091 |
| U-Net ResNet-152 | 0,580 | 0,669 | **0,524** | 0,679 | −0,055 * | +0,154 * |
| DeepLabV3 ResNet-101 | 0,539 | 0,593 | **0,497** | 0,576 | −0,042 | +0,079 |
| SAMLoRA ViT-L | 0,505 | 0,586 | **0,558** | 0,544 | +0,053 † | −0,013 † |

\* A U-Net R152 da fase D parou na época 11 e ficou subtreinada.
† O SAMLoRA treinou 34 épocas na fase D, contra 20 na fase A e 14 na fase E.

### U-Net ResNet-50 (o modelo com treino comparável)

| Métrica | A (RGB+NIR) | **D (RGB)** | E (RGB+nDSM) | D − A | E − D |
|---|---|---|---|---|---|
| F1 ao píxel | 0,775 | **0,779** | 0,826 | +0,004 | +0,048 |
| Kappa | 0,770 | **0,774** | 0,822 | +0,004 | +0,049 |
| Precisão por objeto | 0,611 | **0,637** | 0,740 | +0,026 | +0,103 |
| Sensibilidade por objeto | 0,540 | **0,560** | 0,641 | +0,019 | +0,081 |
| **F1 por objeto** | 0,574 | **0,596** | 0,687 | **+0,022** | **+0,091** |
| Cobertura ≥ 50 % | 78,2 % | **77,4 %** | 80,2 % | −0,8 p.p. | +2,8 p.p. |
| Fusões | 216 | **215** | 194 | −1 | −21 |
| IoU médio dos detetados | 0,668 | **0,674** | 0,713 | +0,006 | +0,040 |
| Deslocamento do centroide | 1,89 m | **1,80 m** | 1,52 m | −0,09 m | −0,28 m |
| Distância média entre contornos | 1,23 m | **1,20 m** | 1,01 m | −0,03 m | −0,20 m |

### Por ortofoto (F1 por objeto, U-Net ResNet-50)

| Ortofoto | Tipo | A | **D** | E |
|---|---|---|---|---|
| 126-I-3 | urbana | 0,612 | **0,634** | 0,686 |
| 126-II-3 | mista | 0,543 | **0,566** | 0,703 |
| 126-IV-1 | dispersa | 0,558 | **0,580** | 0,670 |

### Deteção por classe de área (IoU ≥ 0,5, U-Net ResNet-50)

| Área do edifício | N.º | A | **D** | E |
|---|---|---|---|---|
| < 25 m² | 237 | 9,7 % | **10,6 %** | 13,9 % |
| 25–50 m² | 489 | 29,0 % | **30,3 %** | 35,2 % |
| 50–100 m² | 684 | 41,2 % | **43,4 %** | 53,8 % |
| 100–200 m² | 1011 | 65,6 % | **68,8 %** | 79,0 % |
| > 200 m² | 994 | 73,9 % | **75,0 %** | 82,1 % |

### Todas as métricas (fase D)

| Modelo | Kappa | F1 píxel | Precisão | Sensib. | **F1 objeto** | Cobertura | Fusões | IoU médio | Desloc. | Dist. contornos |
|---|---|---|---|---|---|---|---|---|---|---|
| **U-Net ResNet-50** | 0,774 | 0,779 | 0,637 | 0,560 | **0,596** | 77,4 % | 215 | 0,674 | 1,80 m | 1,20 m |
| SAMLoRA ViT-L | 0,780 | **0,786** | 0,566 | 0,550 | 0,558 | 86,4 % | 307 | 0,669 | 1,94 m | 1,26 m |
| U-Net ResNet-152 | 0,740 | 0,746 | 0,559 | 0,494 | 0,524 | 73,8 % | 200 | 0,655 | 1,98 m | 1,31 m |
| DeepLabV3 ResNet-101 | 0,742 | 0,747 | 0,554 | 0,451 | 0,497 | 74,6 % | 278 | 0,646 | 2,12 m | 1,42 m |

Com a referência da fotogrametria os resultados são praticamente iguais: diferenças ≤ 0,006 no F1 por objeto.

## Conclusões

1. **Sem o NIR, a U-Net não perde nada.** Na U-Net ResNet-50, o único modelo com treino de duração comparável à fase A (25 épocas, contra 20), o RGB dá o mesmo F1 ao píxel (0,779 contra 0,775). O F1 por objeto fica até ligeiramente acima (+0,022), nas três ortofotos e em todas as classes de área. Esta diferença é pequena e pode vir das 5 épocas a mais. A conclusão segura é que **o NIR não é necessário para extrair edifícios**. Uma explicação plausível: o NIR destaca sobretudo a vegetação, que o RGB já separa bem dos telhados, e não traz uma assinatura própria dos edifícios.

2. **As outras diferenças vêm do regime de treino:**
   - **U-Net R152 (−0,055):** a paragem antecipada cortou o treino na época 11, com a melhor época na 6. O mesmo modelo, treinado com 20 épocas, teve um F1 de validação muito superior (0,794 contra 0,758). O resultado reflete um modelo subtreinado, não a falta do NIR.
   - **SAMLoRA (+0,053):** treinou 34 épocas, contra 20 na fase A, onde a melhor época foi a última (19). Continuava a melhorar, por isso o ganho vem sobretudo do treino mais longo. Tem também o maior F1 ao píxel da fase D (0,786), mas continua com polígonos a mais e com 307 fusões.
   - **DeepLab (−0,042):** também parou cedo (época 11), mas na fase A a melhor época já tinha sido a 6. Pode haver uma perda real do NIR neste modelo, mas com um só treino não é possível separá-la do efeito da paragem antecipada. O DeepLab continua a ser o modelo mais fraco nos edifícios pequenos (3,8 % abaixo de 25 m²).

3. **O que falta ao RGB é a altura.** Na U-Net R50, juntar o nDSM ao RGB (E − D) dá **+0,091 no F1 por objeto**, +0,048 no F1 ao píxel, −0,28 m no deslocamento do centroide e −21 fusões. É a mesma ordem de grandeza do ganho do nDSM sobre as 4 bandas (C − A = +0,097). O nDSM traz informação que a imagem não tem, com ou sem NIR. O NIR não acrescenta.

4. **A geometria só com RGB é igual à das 4 bandas.** Os centroides ficam a cerca de 1,8 m e os contornos a cerca de 1,2 m da referência. Só o nDSM baixa estes valores para cerca de 1,5 m e 1,0 m.

5. **Implicação prática:**
   - **com LiDAR:** RGB + nDSM é suficiente (fase E);
   - **só com imagem:** o RGB chega, porque a ortofotografia de 4 bandas não traz ganho;
   - **para o treino:** a paragem antecipada, com lote 8 e taxa de aprendizagem fixa, prejudica alguns modelos (U-Net R152, DeepLab). Para comparações justas convém um número fixo de épocas, ou uma paciência maior.

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `tabela_comparativa.txt` | resumo dos 4 modelos (total das 3 ortofotos, as duas referências) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por modelo, ortofoto e produto |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados), por modelo e ortofoto |
| `metricas_por_area.csv` | deteção e cobertura por classe de área |
| `log_avaliacao.txt` | registo da avaliação |

Os valores das outras fases estão em:
- `../../1_4bandas_NIR/2_Avaliacao` (A);
- `../../3_5bandas_nDSM/2_Avaliacao` (C);
- `../../5_4bandas_RGB_nDSM/2_Avaliacao` (E).

A tabela A × C × D × E também pode ser gerada pelo `6_Avaliacao_Figuras/15_comparar_RGB_nDSM.py`.
