# Rede viária — extração com deep learning (folha 126, Sertã)

Scripts, resultados e figuras da extração da rede viária e da ferrovia a partir das
ortofotos da folha 126 (Sertã), com redes neuronais convolucionais no ArcGIS Pro 3.6.
São comparados dois modelos: o **Multi-Task Road Extractor** (MTRE) e o **U-Net**,
ambos com backbone ResNet-50.

## Estrutura

A organização segue a de `01_Construcoes`: preparação, uma pasta por combinação de bandas
(com os scripts de exportação, treino e avaliação e os resultados em `2_Avaliacao/`) e uma
pasta com o código comum da avaliação e as figuras. A numeração dos scripts (40 a 47) é a
mesma de antes.

```
02_RedeViaria/
├── README.md
├── 0_Preparacao/                       eixos, áreas de treino e teste, etiquetas
│   ├── 40a_Sondagem_RViaria.py
│   ├── 40b_Area_Treino_Teste.py
│   ├── 41_Classificar_RViaria.py
│   ├── 41b_Binario_RViaria.py
│   └── verificar_chips.py              verifica uma exportação de chips (pares, map.txt, pares trocados)
├── 1_4bandas_NIR/                      R, G, B, NIR (modelos de referência; ver o README da pasta)
│   ├── MTRE/
│   │   ├── 42_Export_RViaria.py
│   │   └── 43_Treino_RViaria.py
│   ├── UNet/
│   │   ├── 42_Export_RViaria_unet.py
│   │   └── 43_Treino_RViaria_LR_fixo.py
│   ├── 44_avaliar_4bandas.py           MTRE e U-Net -> D:\DL\Avaliacao\126_RViaria
│   ├── 46_uniao_MTRE_Unet_RViaria.py   união MTRE + U-Net
│   ├── 1_Resultados_Treino/            registos dos treinos (parâmetros, mensagens, resumo, épocas)
│   └── 2_Avaliacao/                    corridas 20261103_101943 (44) e 20261103_150702 (46)
├── 2_5bandas_nDSM/                     R, G, B, NIR, nDSM
│   ├── 42_Export_RViaria_ndsm.py, 43_Treino_RViaria_ndsm.py, README.md
│   ├── 44_avaliar_nDSM.py              4 bandas vs nDSM -> 126_RViaria
│   ├── 1_Resultados_Treino/            registos dos treinos
│   └── 2_Avaliacao/                    corrida 20261127_111650
├── 3_3bandas_RGB/                      R, G, B
│   ├── 42_Export_RViaria_rgb.py, 43_Treino_RViaria_rgb.py, README.md
│   ├── 44_avaliar_RGB.py               4 bandas vs RGB -> 126_RViaria_RGB
│   ├── 1_Resultados_Treino/            registos dos treinos
│   └── 2_Avaliacao/                    corrida 20261210_012235
├── 4_4bandas_RGB_nDSM/                 R, G, B, nDSM (sem NIR)
│   ├── 42_Export_RViaria_rgb_ndsm.py, 43_Treino_RViaria_rgb_ndsm.py, README.md
│   ├── 44_avaliar_RGB_nDSM.py          4 bandas e RGB vs RGB + nDSM -> 126_RViaria_RGB_nDSM
│   ├── 1_Resultados_Treino/            resumo e épocas dos treinos
│   └── 2_Avaliacao/
├── 5_Avaliacao_Figuras/
│   ├── comum_avaliacao.py              código da avaliação usado por todos os 44 (antigo 44_avaliar_RViaria.py)
│   ├── 45_figuras_RViaria.py           figuras de comparação visual
│   ├── 47_ilustracoes_RViaria.py       ilustrações do texto da tese
│   └── figuras/                        figuras geradas pelo 45
└── _arquivo/                           versões antigas, guardadas só como histórico
    ├── 44_Avaliacao_MTRE_RViaria.py, _v2, _v3, _v4   avaliações anteriores ao 44
    ├── 43_Treino_RViaria_unet_LRauto.py              1.ª tentativa do U-Net (não aprendeu)
    └── 99_esperar_e_correr_ferrovia.py               encadeou o treino da ferrovia com nDSM
```

## Ordem de execução

| Passo | Script | O que faz | Cria |
|---|---|---|---|
| 1 | `0_Preparacao/40a_Sondagem_RViaria.py` | Projeta os eixos (Datum Lisboa → sistema das ortos, `Lisbon_Lisbon_To_WGS_1984_2`), mede os km por classe em cada orto e ordena as combinações de 3 ortos de teste pela diversidade | `l_vias_IGeoE.shp`, `folhas_ortos.shp`, `sondagem_vias.csv` |
| 2 | `0_Preparacao/40b_Area_Treino_Teste.py` | Separa as áreas de treino e de teste | `area_treino.shp`, `area_teste.shp` |
| 3 | `0_Preparacao/41_Classificar_RViaria.py` | Etiquetas de 3 classes: buffer dos eixos com a largura de cada tipo de via, recortado à área de treino | `etiquetas_vias.shp` |
| 4 | `0_Preparacao/41b_Binario_RViaria.py` | Etiquetas binárias (rede viária; ferrovia) | `etiquetas_rede_viaria_binario.shp`, `etiquetas_ferrovia_binario.shp` |
| 5 | `1_4bandas_NIR/MTRE/42_Export_RViaria.py` | Chips 512 × 512 (stride 256) para o MTRE | `rede_viaria_chip512_binario`, `ferrovia_chip512_binario` |
| 6 | `1_4bandas_NIR/MTRE/43_Treino_RViaria.py` | Treino dos dois MTRE | modelos `mtre_rede_viaria_…`, `mtre_ferrovia_…` |
| 7 | `1_4bandas_NIR/UNet/42_Export_RViaria_unet.py` | Chips 256 × 256 (stride 128) para o U-Net (só CPU) | `rede_viaria_chip256_unet_binario` |
| 8 | `1_4bandas_NIR/UNet/43_Treino_RViaria_LR_fixo.py` | Treino do U-Net binário | modelo `unet_resnet50_rede_binario_…` |
| 9 | `1_4bandas_NIR/44_avaliar_4bandas.py` | Inferência nas ortos de teste, vetorização em 3 versões e métricas | CSV em `D:\DL\Avaliacao\126_RViaria` |
| 10 | `1_4bandas_NIR/46_uniao_MTRE_Unet_RViaria.py` | União das máscaras do MTRE e do U-Net, avaliada como no 44 | `uniao_*_<corrida>.csv` |
| 11 | `2_5bandas_nDSM/42…`, `43…`, `44_avaliar_nDSM.py` | MTRE com nDSM (ver o README da pasta) | `126_RViaria` |
| 12 | `3_3bandas_RGB/42…`, `43…`, `44_avaliar_RGB.py` | MTRE só com RGB (ver o README da pasta) | `126_RViaria_RGB` |
| 13 | `4_4bandas_RGB_nDSM/42…`, `43…`, `44_avaliar_RGB_nDSM.py` | MTRE com RGB + nDSM (ver o README da pasta) | `126_RViaria_RGB_nDSM` |
| 14 | `5_Avaliacao_Figuras/45_figuras_RViaria.py` | Figuras A, B, B2 e C | `figuras/*.png` |
| 15 | `5_Avaliacao_Figuras/47_ilustracoes_RViaria.py` | Ilustrações do texto da tese: esquemas das métricas, gráficos a partir dos CSV e mapas (estes com arcpy). `python 47_ilustracoes_RViaria.py 2.4 2.6` gera só as figuras indicadas | `D:\DL\Avaliacao\126_RViaria_figuras` |

Os passos 5–6 e 7–8 são independentes, e as variantes 11 a 13 também. Os caminhos (`D:\...`)
estão na secção CONFIGURAÇÃO no início de cada script. Os scripts 44 só têm a configuração
de cada avaliação (pasta, modelos e pares a comparar); o código está no
`5_Avaliacao_Figuras/comum_avaliacao.py`, por isso uma correção é feita num só sítio.

## Dados e classes

- **Imagem:** 16 ortofotos (0,5 m) da folha 126, em WGS84 militar IGeoE.
- **Referência:** eixos da restituição IGeoE (`l_vias.shp`, campo `source`), em Datum Lisboa.
- **Ortos de teste:** 126-I-2, 126-III-4 e 126-IV-1. A combinação foi escolhida no 40a
  (2.ª de 560 combinações válidas). As restantes 13 ortos são de treino.
- **Classes de treino:** 1 Via pavimentada (autoestrada, estradas, arruamentos),
  2 Via não pavimentada (acessos, caminhos carreteiros e de pé posto), 3 Ferrovia.
- **Largura das etiquetas:** largura típica de cada tipo de via menos 2 × 0,75 m (desvio
  do eixo), com o mínimo de 1 m. Na autoestrada há um eixo por sentido, com 11 m cada.
- **Modelos:** o MTRE só aceita duas classes. Por isso há dois MTRE (rede viária;
  ferrovia) e um U-Net binário (rede viária). O U-Net multiclasse não aprendeu em
  3 tentativas e foi abandonado.

## Avaliação (44 e 46; código em `5_Avaliacao_Figuras/comum_avaliacao.py`)

Para evitar o ruído nas margens, a inferência é feita sobre a orto com 32 m espelhados
à volta e depois recortada à extensão original. O padding da inferência é 1/4 do chip
de cada modelo. Cada máscara prevista é vetorizada em três versões:

| Versão | Processo |
|---|---|
| `bruto` | máscara → Thin → Raster to Polyline → remoção dos troços < 10 m |
| `pos` | limpeza do raster (fase A) → Thin → Raster to Polyline → fase B |
| `centerline` | fase A → polígonos → Simplify Polygon → Polygon to Centerline → Trim Line → fase B |

- **Fase A (raster):**
  - média focal 3 × 3;
  - abertura de 1 píxel;
  - remoção das manchas com menos de 50 m²;
  - preenchimento dos buracos até 8 m².
- **Fase B (vetor):**
  - remoção das travessas entre faixas paralelas (≤ 20 m, ângulo ≥ 30°);
  - Smooth Line PAEK com 12 m;
  - Extend Line até 20 m;
  - remoção dos troços com menos de 10 m.

Métricas, calculadas por orto e no TOTAL (soma das contagens e dos comprimentos):

- **por píxel:** matriz de confusão, OA, Kappa, F1, IoU e mIoU, contra o buffer dos eixos
  de referência (`matriz_confusao_*.csv`);
- **por píxel com tolerância:** precisão e recall relaxados (`pixel_tolerancia_*.csv`);
- **sobre os eixos (Wiedemann):** completeness, correctness e quality, com tolerâncias de
  2, 3 e 5 m (`metricas_eixos_*.csv`);
- **completeness por classe de origem** (`completeness_classes_*.csv`).

A versão `centerline` precisa da licença do Polygon to Centerline. O script pede-a com
`CheckOutExtension`.

## Resultados

Corridas oficiais:

- `1_4bandas_NIR/2_Avaliacao/*_20261103_101943.*`: 44, com os três modelos;
- `1_4bandas_NIR/2_Avaliacao/uniao_*_20261103_150702.*`: 46, com o MTRE, o U-Net e a união.

Na corrida da união, o MTRE e o U-Net têm exatamente os mesmos valores da corrida do 44.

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

¹ Valores da corrida corrigida `2_5bandas_nDSM/2_Avaliacao/*_20261127_111650.*` (ver abaixo). Na corrida
`20261103_101943` a correctness da ferrovia em `bruto` e `pos` estava subestimada (0,077 e
0,069), por causa da falha do `PairwiseClip` corrigida no 44. A rede viária não foi afetada:
os valores do MTRE são iguais nas duas corridas.

### MTRE com nDSM (`2_5bandas_nDSM/2_Avaliacao/*_20261127_111650.*`)

Corrida do 44 com os MTRE de 4 bandas e os MTRE com nDSM (5 bandas), para a rede viária e
para a ferrovia, já com a correção do recorte em `medir()`. `comparacao_<corrida>.csv` tem a
diferença nDSM − 4 bandas.

Eixos, TOTAL das 3 ortos de teste, tolerância de 3 m:

| Modelo | Versão | Completeness | Correctness | Quality |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | bruto | 0,617 | 0,829 | 0,545 |
| MTRE rede viária (nDSM) | bruto | 0,663 | 0,807 | 0,570 |
| MTRE rede viária (4 bandas) | pos | 0,611 | 0,835 | 0,540 |
| MTRE rede viária (nDSM) | pos | 0,659 | 0,814 | 0,568 |
| MTRE rede viária (4 bandas) | centerline | 0,598 | 0,828 | 0,528 |
| MTRE rede viária (nDSM) | centerline | 0,657 | 0,807 | 0,564 |
| MTRE ferrovia (4 bandas) | bruto | 0,564 | 0,161 | 0,143 |
| MTRE ferrovia (nDSM) | bruto | 0,564 | 0,171 | 0,151 |
| MTRE ferrovia (4 bandas) | pos | 0,559 | 0,179 | 0,157 |
| MTRE ferrovia (nDSM) | pos | 0,562 | 0,184 | 0,161 |
| MTRE ferrovia (4 bandas) | centerline | 0,572 | 0,152 | 0,137 |
| MTRE ferrovia (nDSM) | centerline | 0,581 | 0,159 | 0,143 |

- Rede viária: com o nDSM, a quality sobe em todas as folhas, versões e tolerâncias
  (+2,5 a +3,6 pp a 3 m). O ganho vem sobretudo dos caminhos carreteiros e dos caminhos a pé
  (cerca de +8 pp de completeness). As métricas por pixel descem ligeiramente (IoU da via de
  0,180 para 0,168 em `pos`), porque as máscaras ficam mais largas.
- Ferrovia: sem diferença relevante (+0,4 a +0,8 pp de quality). A melhor versão é `pos`.
- Correção do recorte: o `PairwiseClip` da extração perdia, sem erro, parte das linhas do
  Raster to Polyline (`bruto` e `pos`), o que dava correctness = 0 ou subestimada na
  ferrovia. Com `RepairGeometry` antes do recorte (`recortar_linhas()` no `comum_avaliacao.py`, no 46 e nas
  avaliações das cartas 113 e 235), os valores ficam corretos. A rede viária não mudou.
  Pequenas diferenças no `centerline` entre corridas (≤ 0,002) vêm do Polygon to Centerline.

### MTRE só com RGB (`3_3bandas_RGB/2_Avaliacao/*_20261210_012235.*`)

Corrida do 44 com os MTRE de 4 bandas e os MTRE só com RGB (3 bandas). Eixos, TOTAL das 3 ortos de
teste, tolerância de 3 m:

| Modelo | Versão | Completeness | Correctness | Quality |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | bruto | 0,617 | 0,829 | 0,545 |
| MTRE rede viária (RGB) | bruto | 0,626 | 0,838 | 0,555 |
| MTRE rede viária (4 bandas) | pos | 0,611 | 0,835 | 0,540 |
| MTRE rede viária (RGB) | pos | 0,620 | 0,847 | 0,552 |
| MTRE rede viária (4 bandas) | centerline | 0,598 | 0,828 | 0,528 |
| MTRE rede viária (RGB) | centerline | 0,617 | 0,836 | 0,546 |
| MTRE ferrovia (4 bandas) | pos | 0,559 | 0,179 | 0,157 |
| MTRE ferrovia (RGB) | pos | 0,601 | 0,219 | 0,191 |

- Rede viária: sem o NIR, a quality é igual ou ligeiramente melhor (+1,1 a +1,8 pp), nas três
  ortofotos e versões. O NIR não traz ganho; um ortomosaico RGB chega.
- Ferrovia: o modelo RGB é melhor (+3,1 a +3,5 pp de quality), mas a correctness continua baixa.
- Análise completa no README de `3_3bandas_RGB`.

## Figuras (`5_Avaliacao_Figuras/45_figuras_RViaria.py`)

As figuras são feitas com a corrida `20261103_101943` e os eixos da versão `bruto`, com
uma tolerância de 3 m. Há cinco recortes: zona urbana, zona mista, zona dispersa,
autoestrada e ferrovia.

- `fig_A_<recorte>`: do modelo ao resultado final. Mostra a referência, a máscara prevista,
  os erros da área e os eixos extraídos (correto / falso positivo / omitido).
- `fig_B_rede_<recorte>`: a mesma comparação numa área duas vezes maior.
- `fig_B2_classes_<recorte>`: igual, sem os falsos positivos e com as vias omitidas
  coloridas pela classe.
- `fig_C_etapas_<modelo>_<recorte>`: os eixos bruto, pos e centerline sobre a referência.
  A ciano está o que cada versão removeu em relação ao bruto.

Cores: amarelo = referência, magenta = previsão, verde = correto, vermelho = falso
positivo, azul = omitido.

## Requisitos

- ArcGIS Pro 3.6 com Image Analyst e Spatial Analyst. A versão centerline precisa também
  da licença do Polygon to Centerline (Topographic Production).
- Ambiente `arcgispro-py3` com as bibliotecas de deep learning (testado com Python 3.13.7,
  PyTorch 2.5.1, CUDA 12.6 e ArcGIS API for Python 2.4.2).
- GPU usada: NVIDIA RTX A4000.
- Os scripts de treino e de avaliação devem ser corridos na linha de comandos
  (`arcgispro-py3`).
