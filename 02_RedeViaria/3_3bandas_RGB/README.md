# MTRE só com RGB (3 bandas: R, G, B) – rede viária e ferrovia

Treino e avaliação do Multi-Task Road Extractor (MTRE) com o ortomosaico RGB de 3 bandas
(`D:\Users\Cap_Almeida\Projeto\126\Ortomosaico_RGB\126.tif`, bandas 1-3 do `126.tif`, criado pelo
`99_RGB_vs_NIR/1_preparar_ortos.py`), para medir o contributo do NIR em relação aos MTRE de 4 bandas
(`1_4bandas_NIR`):

| Modelo RGB | Modelo de 4 bandas equivalente |
|---|---|
| `mtre_rede_viaria_rgb_resnet50_b8_lrauto_treino_20261129_2012` | `mtre_rede_viaria_resnet50_b8_lrauto_treino_20261016_1137` |
| `mtre_ferrovia_rgb_resnet50_b8_lrauto_treino_20261130_1308` | `mtre_ferrovia_resnet50_b8_lrauto_treino_20261017_0209` |

A única diferença em relação aos MTRE de 4 bandas é a falta do NIR. Tudo o resto é igual:

- etiquetas (`etiquetas_rede_viaria_binario.shp`, `etiquetas_ferrovia_binario.shp`) e área de treino;
- chips de 512 × 512 com passo de 256 (6694 na rede viária, 226 na ferrovia);
- ResNet-50 com LinkNet e os mesmos argumentos do MTRE
  (`gaussian_thresh 0.76;orient_bin_size 20;mtl_model linknet`);
- lote 8, 10 % de validação, paragem pela perda de validação e taxa de aprendizagem automática;
- até 50 épocas na rede viária e até 100 na ferrovia (poucos chips);
- ortos de teste e métricas.

Com 3 bandas, os pesos pré-treinados do ResNet-50 (RGB) são usados sem adaptação da primeira
camada.

Os scripts confirmam a equivalência a partir do `parametros.json` do registo de treino de cada
MTRE de 4 bandas: o **42** compara o número de chips no fim da exportação e o **43** compara o
número de chips e os parâmetros antes do treino.

## Conteúdo

```
3_3bandas_RGB/
├── 42_Export_RViaria_rgb.py      verificação do ortomosaico RGB e exportação dos chips
├── 43_Treino_RViaria_rgb.py      treino dos dois MTRE
├── 44_avaliar_RGB.py             avaliação: 4 bandas vs RGB
├── 1_Resultados_Treino/          registos dos treinos (ver o README da pasta)
└── 2_Avaliacao/                  CSV da corrida oficial do 44 (20261210_012235)
```

## Ordem de execução

| Passo | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `42_Export_RViaria_rgb.py` | Verifica o ortomosaico RGB contra o `126.tif` (bandas, célula, sistema, grelha e bandas 1-3 iguais numa amostra) e exporta os chips dos dois conjuntos | `Training\rede_viaria_chip512_binario_rgb`, `Training\ferrovia_chip512_binario_rgb` |
| 2 | `43_Treino_RViaria_rgb.py` | Treino dos dois modelos, um a seguir ao outro (`MODO_TESTE = True` para 1 época de teste) | `D:\DL\Modelos\126_RViaria_RGB\mtre_*_rgb_resnet50_b8_lrauto_treino_*` |
| 3 | `44_avaliar_RGB.py` | Avalia os MTRE de 4 bandas e RGB e compara-os | CSV em `D:\DL\Avaliacao\126_RViaria_RGB`, incluindo `comparacao_<corrida>.csv` |

A exportação corre no processador e pode ser feita com outro treino a decorrer; o treino só deve
começar com a GPU livre. Os scripts executam-se na linha de comandos (`arcgispro-py3`).

## Treino

| Modelo | Épocas | Melhor época (valid_loss) | valid_loss | mIoU | Dice | Taxa de aprendizagem | Duração |
|---|---|---|---|---|---|---|---|
| MTRE rede viária RGB | 29 | 22 | 0,1076 | 0,947 | 0,945 | 2,71e-4 | 1016 min |
| MTRE rede viária 4 bandas | 25 | 18 | 0,1152 | 0,936 | 0,934 | 2,71e-4 | 872 min |
| MTRE ferrovia RGB | 52 | 51 | 0,0345 | 0,966 | 0,962 | 1,30e-4 | 39 min |
| MTRE ferrovia 4 bandas | 53 | 46 | 0,0471 | 0,962 | 0,962 | 1,30e-4 | 39 min |

O LR Finder encontrou a mesma taxa de aprendizagem que nos modelos de 4 bandas. Na ferrovia, o
Dice fica abaixo de 0,1 até à época 14 (o modelo prevê só fundo) e só depois converge, como nas
outras variantes. Os registos completos estão em `1_Resultados_Treino`.

## Avaliação

No `44_avaliar_RGB.py` (código em `5_Avaliacao_Figuras/comum_avaliacao.py`), a entrada da
inferência dos modelos RGB é um recorte do ortomosaico RGB com a extensão e a grelha exatas de
cada ortofoto de teste, criado uma vez em `D:\DL\Avaliacao\126_RViaria_RGB\ortos_mosaicos`. As
avaliações RGB ficam todas em `D:\DL\Avaliacao\126_RViaria_RGB`; as inferências dos modelos de 4
bandas já feitas em `126_RViaria` são reutilizadas de lá (`PASTAS_REUTILIZAR`). O resto do
processo é igual: espelhamento das margens, três versões de vetorização (`bruto`, `pos`,
`centerline`) e as mesmas métricas.

Corrida oficial em `2_Avaliacao/`: `*_20261210_012235.*`. Os valores dos modelos de 4 bandas são
iguais aos das corridas anteriores.

### Eixos, TOTAL das 3 ortos de teste, tolerância de 3 m

| Modelo | Versão | Completeness | Correctness | Quality |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | bruto | 0,617 | 0,829 | 0,545 |
| MTRE rede viária (RGB) | bruto | 0,626 | 0,838 | 0,555 |
| MTRE rede viária (4 bandas) | pos | 0,611 | 0,835 | 0,540 |
| MTRE rede viária (RGB) | pos | 0,620 | 0,847 | 0,552 |
| MTRE rede viária (4 bandas) | centerline | 0,598 | 0,828 | 0,528 |
| MTRE rede viária (RGB) | centerline | 0,617 | 0,836 | 0,546 |
| MTRE ferrovia (4 bandas) | bruto | 0,564 | 0,161 | 0,143 |
| MTRE ferrovia (RGB) | bruto | 0,609 | 0,201 | 0,178 |
| MTRE ferrovia (4 bandas) | pos | 0,559 | 0,179 | 0,157 |
| MTRE ferrovia (RGB) | pos | 0,601 | 0,219 | 0,191 |
| MTRE ferrovia (4 bandas) | centerline | 0,572 | 0,152 | 0,137 |
| MTRE ferrovia (RGB) | centerline | 0,620 | 0,187 | 0,168 |

Quality da rede viária por ortofoto (`bruto`, 3 m):

| Ortofoto | 4 bandas | RGB |
|---|---|---|
| 126-I-2 | 0,526 | 0,535 |
| 126-III-4 | 0,554 | 0,568 |
| 126-IV-1 | 0,569 | 0,579 |

### Completeness por tipo de via (rede viária, `bruto`, 3 m)

| Classe | 4 bandas | RGB | Diferença |
|---|---|---|---|
| Caminho carreteiro | 0,513 | 0,535 | +0,022 |
| Caminho a pé / posto | 0,187 | 0,198 | +0,011 |
| Estrada larga | 0,872 | 0,878 | +0,005 |
| Estrada estreita | 0,900 | 0,901 | +0,001 |
| Acesso auto | 0,796 | 0,792 | −0,004 |
| Arruamento | 0,671 | 0,655 | −0,015 |
| Autoestrada | 0,547 | 0,499 | −0,048 |

### Por píxel (`pos`, TOTAL)

| Modelo | F1 via | IoU via | Kappa | F1 com 3 m de tolerância |
|---|---|---|---|---|
| MTRE rede viária (4 bandas) | 0,305 | 0,180 | 0,280 | 0,712 |
| MTRE rede viária (RGB) | 0,301 | 0,177 | 0,277 | 0,710 |
| MTRE ferrovia (4 bandas) | 0,075 | 0,039 | 0,074 | 0,237 |
| MTRE ferrovia (RGB) | 0,091 | 0,048 | 0,091 | 0,284 |

### Conclusões

- **O NIR não melhora a extração da rede viária.** Sem o NIR, a quality dos eixos é igual ou
  ligeiramente melhor: +1,1 a +1,8 pp a 3 m, com a completeness e a correctness a subirem as duas,
  nas três ortofotos e nas três versões. Por píxel, os dois modelos são praticamente iguais.
- Por tipo de via, as diferenças são pequenas e em sentidos opostos (caminhos carreteiros +2,2 pp,
  arruamentos −1,5 pp). A autoestrada desce cerca de 5 pp, como no modelo com nDSM, mas tem só
  7,7 km numa ortofoto.
- **Ferrovia:** o modelo RGB é melhor (+3,1 a +3,5 pp de quality; completeness +4,2 a +4,8 pp e
  correctness +3,5 a +4,0 pp), mas a correctness continua muito baixa (0,19 a 0,22).
- Cada variante foi treinada uma só vez, por isso não se mediu quanto variam os resultados entre
  dois treinos com a mesma configuração; diferenças de 1 a 2 pp podem estar dentro dessa variação.
  O que se pode concluir com segurança é que o NIR não traz ganho na rede viária: um ortomosaico
  RGB chega. O nDSM (`2_5bandas_nDSM`) dá um ganho maior e concentrado nos caminhos de terra.
