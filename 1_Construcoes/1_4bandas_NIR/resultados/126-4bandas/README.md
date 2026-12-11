# Fase A – avaliação com 4 bandas (R, G, B, NIR)

Resultados da avaliação da **fase A**: nove modelos de três arquiteturas, U-Net, DeepLabV3 e SAMLoRA, treinados com a ortofotografia de **4 bandas (R, G, B, NIR)** a 0,5 m. É a fase de referência: as outras fases mudam só as bandas de entrada.

**Conclusão: a U-Net é a melhor arquitetura, e o codificador tem pouca influência.** As quatro U-Net ficam entre 0,560 e 0,580 de F1 por objeto, os DeepLabV3 entre 0,512 e 0,539 e os SAMLoRA entre 0,474 e 0,505. O melhor modelo é a **U-Net ResNet-152** (F1 ao píxel 0,779, F1 por objeto 0,580). Com só a imagem, cerca de metade dos edifícios é detetada com IoU ≥ 0,5, e os centroides ficam a cerca de 1,9 m da referência.

## O que foi testado

- **Entrada:** ortofotografia de 4 bandas (R, G, B, NIR), 8 bits, 0,5 m, folha 126 (Peso da Régua).
- **Chips:** 16 508, de 256 × 256 px com passo 128, só com edifícios, fora da zona de teste (`07_exportar_chips.py`).
- **Treino:** igual para todos os modelos (`08_treinar_modelos.py`). Lote 8, 20 épocas fixas sem paragem antecipada, 10 % de validação, taxa de aprendizagem fixa de 2 × 10⁻⁴, codificador pré-treinado e congelado, `class_balancing`.
- **Avaliação:** 3 ortofotos de teste (126-I-3 urbana, 126-II-3 mista, 126-IV-1 dispersa), 3415 edifícios de referência na posição original, ao nível do telhado (`09_avaliar_modelos.py`). Cada ortofoto é classificada com 256 m de contexto, vetorizada, limpa e regularizada.

| Modelo | Melhor época | F1 validação |
|---|---|---|
| U-Net ResNet-34 | 17 | 0,787 |
| U-Net ResNet-50 | 13 | 0,794 |
| U-Net ResNet-101 | 19 | 0,796 |
| U-Net ResNet-152 | 17 | 0,800 |
| DeepLabV3 ResNet-34 | 16 | 0,765 |
| DeepLabV3 ResNet-50 | 19 | 0,785 |
| DeepLabV3 ResNet-101 | 6 | 0,769 |
| SAMLoRA ViT-B | 19 | 0,756 |
| SAMLoRA ViT-L | 19 | 0,774 |

Data da avaliação: 24 de outubro de 2026.

## Resultados

Os valores são do total das 3 ortofotos de teste, com a referência da edição cartográfica. As métricas por objeto e o F1pg (F1 ao píxel) são dos polígonos regularizados, o produto final. O kappa e o F1 ao píxel são da classificação. Os modelos estão ordenados pelo F1 por objeto.

| Modelo | Kappa | F1 píxel | F1pg | Precisão | Sensib. | **F1 objeto** | Cobertura | Fusões | IoU médio | Desloc. | Dist. contornos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **U-Net ResNet-152** | 0,774 | **0,779** | 0,776 | 0,616 | 0,547 | **0,580** | 79,9 % | 232 | 0,670 | 1,85 m | 1,22 m |
| U-Net ResNet-50 | 0,770 | 0,775 | 0,772 | 0,611 | 0,540 | 0,574 | 78,2 % | 216 | 0,668 | 1,89 m | 1,23 m |
| U-Net ResNet-101 | 0,771 | 0,776 | 0,773 | 0,601 | 0,534 | 0,566 | 78,4 % | 219 | 0,665 | 1,96 m | 1,25 m |
| U-Net ResNet-34 | 0,765 | 0,770 | 0,767 | 0,603 | 0,523 | 0,560 | 76,9 % | 233 | 0,664 | 1,94 m | 1,26 m |
| DeepLabV3 ResNet-101 | 0,755 | 0,761 | 0,756 | 0,617 | 0,479 | 0,539 | 73,9 % | 279 | 0,657 | 1,98 m | 1,37 m |
| DeepLabV3 ResNet-50 | 0,768 | 0,773 | 0,768 | 0,600 | 0,481 | 0,534 | 74,6 % | 237 | 0,654 | 2,00 m | 1,34 m |
| DeepLabV3 ResNet-34 | 0,755 | 0,760 | 0,756 | 0,576 | 0,461 | 0,512 | 72,6 % | 232 | 0,650 | 2,06 m | 1,40 m |
| SAMLoRA ViT-L | 0,747 | 0,753 | 0,751 | 0,493 | 0,517 | 0,505 | 82,4 % | 296 | 0,663 | 1,98 m | 1,30 m |
| SAMLoRA ViT-B | 0,706 | 0,713 | 0,711 | 0,456 | 0,493 | 0,474 | 80,4 % | 297 | 0,657 | 2,03 m | 1,35 m |

### Por ortofoto (F1 por objeto)

| Modelo | 126-I-3 (urbana) | 126-II-3 (mista) | 126-IV-1 (dispersa) |
|---|---|---|---|
| U-Net ResNet-152 | 0,620 | 0,547 | 0,565 |
| U-Net ResNet-50 | 0,612 | 0,543 | 0,558 |
| U-Net ResNet-101 | 0,614 | 0,527 | 0,548 |
| U-Net ResNet-34 | 0,602 | 0,529 | 0,542 |
| DeepLabV3 ResNet-101 | 0,554 | 0,551 | 0,507 |
| DeepLabV3 ResNet-50 | 0,577 | 0,512 | 0,503 |
| DeepLabV3 ResNet-34 | 0,538 | 0,528 | 0,462 |
| SAMLoRA ViT-L | 0,563 | 0,475 | 0,468 |
| SAMLoRA ViT-B | 0,528 | 0,462 | 0,423 |

### Deteção por classe de área (IoU ≥ 0,5)

| Área do edifício | N.º | U-Net R152 | U-Net R50 | DeepLab R101 | SAMLoRA ViT-L |
|---|---|---|---|---|---|
| < 25 m² | 237 | 13,9 % | 9,7 % | 5,1 % | 9,3 % |
| 25–50 m² | 489 | 32,9 % | 29,0 % | 20,9 % | 30,1 % |
| 50–100 m² | 684 | 42,8 % | 41,2 % | 31,7 % | 39,2 % |
| 100–200 m² | 1011 | 64,5 % | 65,6 % | 60,1 % | 61,4 % |
| > 200 m² | 994 | 73,4 % | 73,9 % | 69,9 % | 71,2 % |

Com a referência da fotogrametria os resultados são praticamente iguais: diferenças ≤ 0,003 no F1 por objeto.

## Conclusões

1. **A U-Net é a melhor arquitetura.** As quatro U-Net ocupam os quatro primeiros lugares em F1 por objeto (0,560–0,580) e na geometria. Ao píxel, as diferenças entre arquiteturas são menores: o DeepLabV3 ResNet-50 (0,773) fica ao nível das U-Net. Os contornos ficam a 1,22–1,26 m da referência, contra 1,30–1,40 m nos outros modelos. A ligação direta entre codificador e descodificador da U-Net preserva melhor os contornos dos edifícios.

2. **O codificador conta pouco.** Entre a U-Net ResNet-34 e a ResNet-152 a diferença é de apenas 0,020 no F1 por objeto. A ResNet-50 fica a 0,006 da ResNet-152 com menos de metade dos parâmetros do codificador. Por isso, nas fases seguintes usaram-se a ResNet-50 e a ResNet-152.

3. **O DeepLabV3 deteta menos edifícios.** A precisão é semelhante à da U-Net (0,58–0,62), mas a sensibilidade é mais baixa (0,46–0,48). Falha sobretudo os edifícios pequenos: o DeepLab R101 deteta 5 % dos edifícios com menos de 25 m², contra 14 % da U-Net R152. O DeepLab R101 faz também mais fusões (279), porque a convolução dilatada suaviza os limites entre edifícios contíguos.

4. **O SAMLoRA gera polígonos a mais.** Produz 3633–3738 polígonos para 3415 edifícios, por isso tem a precisão mais baixa (0,46–0,49) e o maior número de fusões (~297). Ao mesmo tempo tem a maior cobertura (80–82 %): encontra os edifícios, mas com muitos falsos positivos e contornos menos precisos.

5. **Limitações com só a imagem:**
   - **Deslocamento:** os centroides ficam a cerca de 1,9 m da referência. A ortofotografia foi retificada com o MDT, por isso os telhados aparecem deslocados até cerca de 2 m em relação à posição dos vetores.
   - **Edifícios pequenos:** abaixo de 50 m², só 5–33 % são detetados com IoU ≥ 0,5.
   - **Por ortofoto:** a urbana (126-I-3) é a mais fácil, com F1 até 0,620; a dispersa (126-IV-1) é a mais difícil, com 0,42–0,57.

   Foi por estas limitações que se testou o nDSM na fase B (`2_5bandas_nDSM/resultados/126-5bandas`).

## Ficheiros

| Ficheiro | Conteúdo |
|---|---|
| `tabela_comparativa.txt` | resumo dos 9 modelos (total das 3 ortofotos, as duas referências) |
| `metricas_pixel.csv` | matriz de confusão e métricas ao píxel, por modelo, ortofoto e produto (classificação, polígonos regularizados) |
| `metricas_objeto.csv` | métricas por objeto (polígonos limpos e regularizados), por modelo e ortofoto |
| `metricas_por_area.csv` | deteção e cobertura por classe de área |
| `log_avaliacao.txt` | registo da avaliação |
