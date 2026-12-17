# Ortomosaico – folha 126 (Peso da Régua)

Scripts de construção, verificação e análise do ortomosaico da folha 126 da Carta Militar de Portugal 1:25 000 (série M888), no ArcGIS Pro 3.6. O ortomosaico é a imagem de entrada de todos os modelos de segmentação (edifícios, rede viária e ocupação do solo), e a análise das ortofotos define as áreas de teste.

## Estrutura

```
ortomosaico/
├── 01_Cria_ortomosaico.py      fusão das 16 ortofotos num único raster
├── 01b_Prepara_ortomosaico_178_05m.py  só folha 178: recorte à folha e reamostragem de 1 m para 0,5 m
├── 02_Verifica_ortomosaico.py  verificação do mosaico e identificação da 4.ª banda
├── 04_Adiciona_MDS.py          MDS (8 bits) como 5.ª banda do ortomosaico
├── 04b_Adiciona_nDSM_RGB.py    ortomosaico RGB + nDSM (4 bandas, sem o NIR)
├── 04c_Adiciona_nDSM_DGT.py    nDSM calculado do MDS/MDT da DGT como última banda (qualquer folha)
└── 05_analisar_ortos.py        estatísticas por ortofoto e sugestão das áreas de teste
```

A numeração segue a cadeia de processamento do repositório: o script 03 está em `01_Construcoes/0_Preparacao/` e os scripts 06 e seguintes usam os resultados destes.

### Ortomosaicos usados nas fases das construções

| Fase | Bandas | Ficheiro | Criado por |
|---|---|---|---|
| A | R, G, B, NIR | `Ortomosaico/126.tif` | `01_Cria_ortomosaico.py` |
| B | R, G, B, NIR + MDS | `Ortomosaico/126_mds/126_MDS.tif` | `04_Adiciona_MDS.py` |
| C | R, G, B, NIR + nDSM | `Ortomosaico/126_ndsm/126_nDSM_5bandas_v2.tif` | ArcGIS Pro, sem script (ver abaixo) |
| D | R, G, B | `Ortomosaico_RGB/126.tif` | `01_Construcoes/4_3bandas_RGB/07_exportar_chips_RGB.py` (bandas 1–3 do `126.tif`) |
| E | R, G, B + nDSM | `Ortomosaico_RGB/126_ndsm/126_RGB_nDSM.tif` | `04b_Adiciona_nDSM_RGB.py` |

O ortomosaico com o nDSM (fase C) foi criado diretamente no ArcGIS Pro, sem script: nDSM = máx(0, MDS − MDT) a partir do LiDAR da DGT, alinhado à grelha do ortomosaico (0,5 m), limitado a 40 m e convertido para 8 bits (0–40 m → 0–255, cerca de 0,157 m por nível), e junto às 4 bandas com *Composite Bands*. A conversão para 8 bits tem de partir do nDSM em metros (*float*): uma primeira versão converteu duas vezes um nDSM já em 8 bits e foi substituída pela `_v2`. Os ortomosaicos das fases B e E são feitos na mesma grelha, e o da fase E copia a banda do nDSM deste ficheiro, para ser idêntica à dos treinos da fase C.

## Ordem de execução

| N.º | Script | Entradas | Saídas |
|---|---|---|---|
| 01 | `01_Cria_ortomosaico.py` | 16 ortofotos (`126-I-1.tif` … `126-IV-4.tif`) | `126.tif` |
| 01b | `01b_Prepara_ortomosaico_178_05m.py` | `178.tif` (1 m, com margem de 5 m) | `178_05m.tif` (0,5 m, recortado à folha) — só para a folha 178 |
| 02 | `02_Verifica_ortomosaico.py` | `126.tif`, uma ortofoto de referência | relatório na consola |
| 04 | `04_Adiciona_MDS.py` | `126.tif`, MDS da DGT (`.vrt`) | `126_MDS.tif` (5 bandas), `126_MDS_escala.txt` |
| 04b | `04b_Adiciona_nDSM_RGB.py` | `Ortomosaico_RGB/126.tif`, `126_nDSM_5bandas_v2.tif` | `126_RGB_nDSM.tif` (4 bandas) |
| 04c | `04c_Adiciona_nDSM_DGT.py` | ortomosaico de uma folha (3 ou 4 bandas), MDS e MDT da DGT (`.vrt`) | `<folha>_RGB_nDSM.tif` ou `<folha>_RGBNIR_nDSM.tif` |
| 05 | `05_analisar_ortos.py` | ortofotos, camada de edifícios filtrada | `ortos_grelha.shp`, `ortos_grelha_relatorio.txt`, `ortos_grelha_estatisticas.csv` |

### Descrição dos passos

1. **Construção do mosaico (01)** – lista as ortofotos da pasta e imprime, para cada uma, o número de bandas, o tipo de píxel, o sistema de referência, a resolução e a extensão. Funde-as com *Mosaic To New Raster*:
   - sistema de referência herdado das próprias ortofotos (sem reprojeção);
   - primeira ortofoto como *snap raster* e célula de 0,5 m (resolução nativa);
   - 4 bandas, 8 bits sem sinal;
   - método `LAST`: como as ortofotos são contíguas e sem sobreposição, cada píxel provém de uma única ortofoto e os valores originais são preservados.
2. **Verificação (02)** – compara as propriedades do mosaico com os valores esperados (dimensões, bandas, resolução, extensão e sistema de referência igual ao das ortofotos) e marca cada uma como `OK` ou `FALHA`. Percorre depois o mosaico completo em blocos de 2000 × 2000 píxeis e calcula as estatísticas da 4.ª banda (valores distintos, média, correlação com R, G e B) e a distribuição do NDVI, para confirmar que se trata de infravermelho próximo.
3. **MDS como 5.ª banda (04)** – acrescenta ao ortomosaico o MDS da DGT, em 8 bits, para a variante «RGBI + MDS» (fase B das construções, comparada com a fase C, «RGBI + nDSM»):
   - lê o MDS (`.vrt` de 50 cm, em metros, altitude absoluta) e compara o seu sistema de coordenadas com o do ortomosaico; se forem diferentes, reprojeta-o (neste caso, de ETRS89 / PT-TM06 para WGS84 militar IGeoE, com a transformação `ETRS_1989_To_WGS_1984`), processando só a zona do ortomosaico;
   - realinha o MDS à grelha exata do ortomosaico (*snap raster*, extensão e célula de 0,5 m), com reamostragem bilinear;
   - converte a altitude para 8 bits por escala linear entre o mínimo e o máximo do MDS: `DN = 1 + round((MDS − VMIN) / (VMAX − VMIN) × 254)`, com `DN = 0` para «sem dados» (como no ortomosaico);
   - junta as 4 bandas do ortomosaico e o MDS com *Composite Bands* e grava a escala usada em `126_MDS_escala.txt`;
   - verifica a grelha, as bandas, o tipo de píxel, o sistema de referência e que as bandas 1 a 4 são iguais às do ortomosaico (20 pontos aleatórios).

   Resultado na folha 126: o MDS vai de 38,9 m a 1093,8 m, pelo que cada nível de 8 bits vale 4,15 m. Esta resolução vertical é muito mais grosseira do que a do nDSM (0,157 m por nível, com limite de 40 m) e deve ser referida ao comparar as duas variantes.
4. **RGB + nDSM (04b)** – junta ao ortomosaico RGB (3 bandas) a banda do nDSM **exatamente** como foi usada nos treinos da fase C: extrai a 5.ª banda do `126_nDSM_5bandas_v2.tif` (sem refazer o nDSM a partir da DGT) e junta-a às bandas R, G e B com *Composite Bands*. Resultado: `126_RGB_nDSM.tif` (4 bandas, 8 bits), para a fase E das construções. No fim verifica a grelha, a extensão, a célula, o sistema de referência, o número de bandas e o tipo de píxel, e confirma em 20 pontos aleatórios que as bandas 1–3 são iguais às do RGB e a banda 4 igual à do nDSM de origem.
5. **Análise das ortofotos (05)** – atribui cada edifício à ortofoto que contém o seu centróide e calcula, por ortofoto, o número de edifícios, a área edificada, a densidade, a área mediana e a percentagem de edifícios pequenos. Divide as ortofotos em três estratos de densidade (disperso, misto, denso) e sugere uma ortofoto de cada estrato para teste, de modo que em conjunto tenham entre 10 % e 20 % dos edifícios (alvo: 15 %).

   O critério da margem da carta é escolhido na configuração (`MODO_MARGEM`):

   | Modo | Comportamento | Quando usar |
   |---|---|---|
   | `penalizacao` | Cada ortofoto interior soma `PESO_MARGEM` (0,1) à pontuação | Favorecer áreas de teste na periferia, com menos vizinhas de treino |
   | `desempate` | A margem só decide entre combinações com a mesma pontuação | Usar apenas a proporção de edifícios e a representatividade |

## Origem dos dados

| Dados | Data | Origem |
|---|---|---|
| Ortofotografia | voo de maio de 2015 (aerotriangulação de 2018) | voo do bloco da Régua |
| Vetores de edifícios | 2018 | edição cartográfica e restituição fotogramétrica |
| MDS e MDT (LiDAR) | 2024 | DGT |

### Voo e aerotriangulação

O ortofoto da folha 126 foi produzido a partir do voo do bloco da Régua, executado entre 17 e 23 de maio de 2015 com uma câmara digital de grande formato UltraCam Xp WA. O bloco tem 366 fotografias em 16 fiadas, voadas na direção este-oeste em sentidos alternados, e divide-se em dois sub-blocos (B1 e B2) voados em dias diferentes, com fiadas desfasadas cerca de 2,6 km entre si.

A aerotriangulação foi calculada em março de 2018 com o programa MATCH-AT (Trimble Inpho 8.0). O programa mediu automaticamente pontos de ligação numa pirâmide de imagens, do nível mais grosseiro até à resolução total, e ajustou o bloco por feixes perspetivos. No ajustamento final, as observações GNSS e IMU de bordo foram desativadas e o bloco ficou apoiado apenas em pontos de apoio no terreno. As coordenadas resultantes estão no sistema Hayford-Gauss militar, Datum Lisboa.

Entre o voo (2015), os vetores (2018) e o LiDAR (2024) passaram vários anos, por isso podem existir edifícios construídos ou demolidos que aparecem numa fonte e não noutra.

## Características dos dados

| Propriedade | Valor |
|---|---|
| Ortofotos | 16, em grelha de 4 × 4 (quadrantes I–IV, subdivisões 1–4) |
| Dimensão de cada ortofoto | 4000 × 2500 m (8000 × 5000 píxeis) |
| Bandas | 4 (vermelho, verde, azul, infravermelho próximo), 8 bits sem sinal |
| Resolução | 0,5 m |
| Sistema de referência | WGS84, Transversa de Mercator, ponto central na Melriça (39° 40′ 05,7″ N; 8° 07′ 59,2″ W), fator de escala 1, falsa origem 200 000 m E / 300 000 m N (coordenadas militares IGeoE) |
| Extensão | X 216 000–232 000 m; Y 460 000–470 000 m |
| Mosaico | 32 000 × 20 000 píxeis, 16 × 10 km (160 km²) |

## Resultados da verificação (02)

| Indicador | Valor |
|---|---|
| Píxeis válidos | 639 980 931 |
| Píxeis sem informação (4 bandas a 0) | 19 069 (0,003 %) |
| Banda 4 – valores distintos / média | 256 / 119,5 |
| Banda 4 – correlação com R / G / B | 0,629 / 0,707 / 0,637 |
| NDVI – percentis 5 / 50 / 95 | −0,10 / 0,22 / 0,56 |
| NDVI – píxeis acima de 0,3 | 36,7 % |

A distribuição contínua exclui um canal alfa, as correlações moderadas excluem uma banda duplicada e o NDVI confirma que a 4.ª banda é infravermelho próximo. A banda foi mantida como entrada dos modelos.

## Outras folhas (teste noutras regiões)

Para avaliar os modelos fora da folha 126 foram preparados os ortomosaicos de outras folhas com o `01`, o `02` e o `04c` (nDSM com a mesma codificação da 126: 0–40 m → 0–255, 8 bits). As ortofotos de cada folha vêm em formatos diferentes, e o sistema de coordenadas indicado nos ficheiros nem sempre é o das coordenadas.

| Folha | Bandas | Resolução de origem | Sistema usado | nDSM (04c) | Notas |
|---|---|---|---|---|---|
| 113 | R, G, B, NIR | 0,5 m | WGS84 Militares IGeoE (90032629) | Project Raster | ficheiro final `113_nDSM_5bandas.tif` |
| 130 | R, G, B, NIR | 0,5 m | WGS84 Militares IGeoE (90032629) | Project Raster | 4.ª banda confirmada como NIR |
| 178 | R, G, B | 1 m, margem de 5 m | WGS84 Militares IGeoE, parâmetros exatos ("unnamed") | Project Raster | recortada e reamostrada para 0,5 m com o `01b` |
| 235 | R, G, B | 0,5 m | Datum Lisboa / Portuguese National Grid | Warp | — |
| 289 | R, G, B | 0,5 m | Datum Lisboa / Portuguese National Grid | Warp | tiles sem sistema; atribuído no `01` (ver abaixo) |
| 364 | R, G, B | 0,5 m, margem de 5 m | WGS84 Militares IGeoE, parâmetros exatos ("unnamed") | Project Raster | mosaico com a margem (32 020 × 20 020 px) |
| 442 | R, G, B | 0,5 m, margem de 5 m | Datum Lisboa / Portuguese National Grid | Warp | ortofotos de 2007 com o sistema errado nos ficheiros (ver abaixo) |

Nas folhas 178 e 364 (sistema "unnamed" igual ao que a 442 trazia) a orto foi comparada com a cartografia de referência e coincide: ao contrário da 442, as coordenadas estão mesmo em WGS84 Militares IGeoE.

"Warp" quer dizer que o *Project Raster* devolveu um raster vazio (acontece com o Datum Lisboa com meridiano de Lisboa) e o `04c` reprojetou o nDSM com *Warp*, usando 121 pontos de controlo transformados com `Lisbon_To_ETRS_1989_4` e um polinómio de 2.ª ordem (erro máximo de 3 a 4 cm).

### Folha 289 – tiles sem sistema de coordenadas

Os tiles não têm sistema definido (Unknown). As coordenadas (falsa origem 200 000 / 300 000) servem tanto para WGS84 Militares IGeoE como para Datum Lisboa; na zona da 289 os dois diferem cerca de 0,8 m. Pela comparação de um tile com o MDS da DGT foi escolhido o Datum Lisboa, atribuído ao mosaico pelo `01` com `CONFIG["sistema_se_desconhecido"]` (caminho do `235.tif`). O `02` mostra a linha do sistema como AVISO.

### Folha 442 – ortofotos de 2007 com o sistema errado

As ortofotos da 442 (`442-*_2007.tif`, voo de 2007) vêm marcadas como WGS84 Militares IGeoE ("unnamed", com um GCS não normalizado: `GCS_World_Geodetic_System_1984`, código 0, unidade angular "unknown"), mas as **coordenadas são Datum Lisboa**:

- o nDSM feito com o sistema dos ficheiros ficou desviado alguns metros em relação à orto;
- a cartografia de referência da 442 está em Datum Lisboa (Portuguese National Grid) e não coincidia com a orto;
- um recorte de 2 × 2 km da orto, com o sistema redefinido para Portuguese National Grid (*Define Projection*, sem reprojetar), coincidiu com a cartografia de referência e com o World Imagery.

Correção (manual, sem script):

```python
lisboa = arcpy.Describe(r"...\235\Ortomosaico\235.tif").spatialReference
arcpy.management.DefineProjection(r"...\442\Ortomosaico\442.tif", lisboa)
```

seguida de nova corrida do `04c` (que usou o *Warp*). Depois disso, a orto, o nDSM e a cartografia de referência coincidem. Os tiles mantêm o sistema errado: se o `01` voltar a ser corrido na 442, é preciso repetir o *Define Projection*, e o `02` dá FALHA na linha do sistema.

Entre a orto (2007), o LiDAR (2024) e a cartografia de referência passaram muitos anos, por isso há edifícios e árvores que existem numa fonte e não noutra; os resultados da 442 devem ser lidos com isso em conta.

### Sistemas WGS84 Militares IGeoE com parâmetros diferentes

O sistema `90032629_WGS_84_WGS84_Militares_IgeoE` (126, 113, 130) tem o ponto central da Melriça arredondado (meridiano −8,13311°, latitude 39,66825°). Nas folhas 178, 364 e 442 o sistema "unnamed" tem os valores completos (−8,13310861°, 39,66825833°). A diferença na latitude de origem equivale a cerca de 0,9 m em Y. O efeito sobre o alinhamento do nDSM nas folhas 126, 113 e 130 não foi medido.

## Requisitos

- ArcGIS Pro 3.6 (ArcPy, NumPy).
- Scripts 04, 04b e 04c: extensão Spatial Analyst.
- Script 05: nenhuma extensão adicional.

## Utilização

Os caminhos e parâmetros estão no início de cada script (secção `PARÂMETROS` ou `Configuração`). Correr na janela Python do ArcGIS Pro ou no *Python Command Prompt* do ArcGIS Pro:

```
python 01_Cria_ortomosaico.py
```

O script 02 lê o mosaico por blocos, para não carregar em memória os cerca de 2,5 GB da imagem completa.

## Dados

As ortofotografias (voo de 2015), os vetores (2018) e os dados LiDAR (MDS e MDT da DGT, 2024) não estão incluídos no repositório.
