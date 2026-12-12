# PIV — Projeto Parte III | Contexto técnico e estado atual

**Atualizado:** 5 de dezembro de 2026, 19:11 (Lisboa)  
**Finalidade:** documento de contexto para retomar o projeto noutro chat, Codex ou outro agente de programação. Não é o relatório final da cadeira.

## 1. Objetivo do projeto

Reconstruir em 3D uma cena rodoviária real a partir dos vídeos das seis câmaras de um Tesla, utilizando geometria multivista e os métodos estudados em Perceção e Informação Visual (PIV), no IST.

A ideia central é utilizar **stereo temporal**: duas imagens da mesma câmara, captadas em posições diferentes devido ao movimento do veículo, funcionam como um par stereo. A telemetria permite estimar a escala métrica da translação. Pretende-se reconstruir sucessivos pares, transformar os pontos 3D para um referencial comum e, posteriormente, combinar as reconstruções de diferentes câmaras.

A aquisição de dados já foi efetuada. Não é necessário voltar a recolher o vídeo de teste atual. A calibração das restantes câmaras, a determinação das extrínsecas entre câmaras e a fusão multicâmara ainda não estão concluídas.

Extensões possíveis, ainda não implementadas:

- Identificar e representar sinais de trânsito e veículos por modelos/ícones numa visualização semelhante a uma Reality View. Não é prioritário classificar veículos como estacionados ou em movimento.
- Comparar a reconstrução com COLMAP como referência metodológica independente (não como ground truth métrico).

## 2. Restrições e decisões do aluno

- Usar essencialmente os métodos dos documentos da cadeira e reutilizar o código da Parte II.
- Não acrescentar otimizações, novos algoritmos ou heurísticas sem autorização. Não substituir silenciosamente o RANSAC implementado pelo aluno por `cv2.findFundamentalMat`/`recoverPose`.
- Manter o processo simples, matematicamente explícito e verificável: SIFT, matching, RANSAC, F, E, R/T, triangulação DLT e composição de transformações.
- Não introduzir Bundle Adjustment, stereo denso, filtros de profundidade, remoção de duplicados, ICP adicional ou RANSAC adaptativo nesta fase. ICP pertence ao trabalho anterior, mas ainda não foi utilizado na Parte III.
- A reconstrução global deve seguir **a mesma lógica de composição da Parte II: pares consecutivos da sequência selecionada e transformação das nuvens para o referencial do primeiro frame**.
- Um passo de frames configurável é permitido para testar a baseline. Isto não muda o algoritmo de geometria ou a ordem de composição.
- Mostrar os resultados reais e os erros, sem esconder problemas por meio de filtros. É aceitável limitar a distância apenas no visualizador, deixando o PLY original intacto.

## 3. Material de referência

Ficheiros de referência utilizados ao longo do projeto:

| Ficheiro | Utilização |
|---|---|
| `Project_PIV_2026_UPDATE(4).pdf` | Enunciado geral do projeto |
| `AuxiliaryText_week7 (1).pdf` | Geometria epipolar, triangulação e recuperação da pose; referências usadas no código: §§9.4, 9.9 e 9.10 |
| `Class6_7_8_stereo_sfm (1).pdf` | Slides de stereo e Structure from Motion |
| `solve_class6_icp_K(1).py` | Parte II: SIFT, Lowe ratio, RANSAC, Procrustes, ICP e acumulação de transformações |

A Parte II tinha profundidade RGB-D disponível. Na Parte III, a profundidade tem de ser estimada a partir das imagens RGB e do movimento da câmara. Esta diferença explica por que motivo imagens demasiado próximas podem produzir um bom matching mas uma má triangulação.

## 4. Dados disponíveis

### 4.1. Vídeo e telemetria do teste atual

- `2026-12-04_15-14-37.zip`: seis vídeos Tesla (front, back, left/right pillar e left/right repeater).
- `2026-12-04_15-14-37-front.mp4`: vídeo frontal extraído do ZIP, usado em todos os testes atuais.
- `2026-12-04_15-14-37-front_sei.csv`: telemetria associada ao vídeo frontal.
- Resolução frontal: 2896 × 1876 px; frequência aproximada de 36 FPS, com timestamps não uniformes.
- Os índices utilizados nos scripts começam em zero.

O CSV contém, entre outros, `frame_seq_no`, `vehicle_speed_mps`, `heading_deg`, `latitude_deg`, `longitude_deg`, `steering_wheel_angle`, acelerações lineares XYZ, posição do acelerador, travão e estado de condução.

### 4.2. Sincronização

O CSV não contém timestamps explícitos. O alinhamento é feito pela ordem dos registos SEI e pelos PTS reais do vídeo, obtidos com `ffprobe`.

Neste vídeo há 2157 pacotes/linhas SEI e 2156 frames descodificados. Os PTS dos frames coincidem com os dos pacotes até ao último frame descodificado. O último pacote não origina um frame descodificado. A diferença não afeta o intervalo dos 17–22 s. Existe uma lacuna na numeração original SEI; não se inventam registos para a preencher.

O script verifica a monotonia dos timestamps, a correspondência entre PTS dos pacotes e frames, o número de linhas do CSV e a resolução da calibração. Não assumir simplesmente `t = frame/FPS`.

### 4.3. Baseline métrica

Para velocidades em m/s, integrar numericamente a velocidade através da regra dos trapézios:

$$
d_0=0,\qquad d_{k+1}=d_k+\frac{v_k+v_{k+1}}{2}(t_{k+1}-t_k).
$$

Para um par de frames $i,j$:

$$b_{ij}=d_j-d_i.$$

A escala da translação é imposta por esta baseline; a matriz essencial fornece apenas a sua direção. A distância integrada é uma aproximação à distância entre centros óticos, mais adequada para pequenos segmentos aproximadamente retilíneos. Em curvas, o comprimento do arco pode diferir da corda, e o offset físico da câmara relativamente ao veículo também pode importar. Heading/GPS não são atualmente usados para impor a pose; o heading é registado para diagnóstico.

## 5. Calibração intrínseca da câmara frontal

Foi usado um checkerboard A4 com 10 × 7 quadrados, 9 × 6 cantos internos e lado de quadrado de 24 mm. Foram testadas calibrações lineares e OpenCV. A calibração atualmente escolhida é a de `calibrate_front_24mm(1).py` (modelo radial com apenas k1 livre).

```text
K = [[3554.15559727,    0.00000000, 1403.56281915],
     [   0.00000000, 3608.22886607,  960.42930273],
     [   0.00000000,    0.00000000,    1.00000000]]

dist = [-0.33614642, 0, 0, 0, 0]
image_size = [2896, 1876]  # width, height
```

Resultados reportados: RMS global 0,688327 px; erro médio por vista 0,641430 px; máximo por vista 1,489657 px; 226 vistas aceites e 12 204 cantos. Os valores de `K`, `dist`, `image_size` e `rms_px` foram confirmados no `K_front.mat` disponível.

A calibração deve ser considerada **provisória**, não ground truth. Testes anteriores com outras calibrações revelaram instabilidade de K e diferenças entre erro de treino e validação. O procedimento escolhido usa seleção de vistas; falta confirmar a generalização com vídeos independentes não utilizados nessa seleção. As calibrações de outras câmaras não devem reutilizar K frontal.

Antes do SIFT nos scripts de sequência:

```python
im = cv2.undistort(raw, K, dist, None, K)
```

Mantém-se a resolução original e a mesma matriz K. Atenção: a cópia original de `solve_class7_stereo.py` disponível nesta sessão ainda **não** contém a chamada a `undistort`; a alteração foi indicada ao aluno para o teste de dois frames. Os scripts de sequência já a incluem. Não corrigir imagens duas vezes.

## 6. Pipeline matemático atualmente implementado

### 6.1. SIFT e correspondências

- `cv2.SIFT_create()` e `detectAndCompute` sobre imagens em grayscale.
- `cv2.BFMatcher().knnMatch(d1, d2, k=2)`.
- Teste de Lowe: `m.distance < 0.85 * n.distance`, reutilizado da Parte II.

### 6.2. Matriz fundamental e RANSAC

A restrição epipolar é $x_2^T F x_1=0$. Usar o algoritmo normalizado dos oito pontos: normalizar os pontos 2D (centroide e distância média $\sqrt{2}$), construir o sistema linear, resolver por SVD, impor rank 2 e desnormalizar F. Normalizar a escala por norma de Frobenius.

O RANSAC usa a raiz da distância quadrática de Sampson em pixels:

$$e=\frac{|x_2^T F x_1|}{\sqrt{(Fx_1)_1^2+(Fx_1)_2^2+(F^Tx_2)_1^2+(F^Tx_2)_2^2}}.$$

Parâmetros mantidos no código:

```python
p = 0.99       # probabilidade desejada
epsilon = 0.5  # proporção de outliers assumida (não medida previamente)
s = 8          # pontos por amostra
limiar = 3.0   # pixels
rng = np.random.default_rng(0)
N_ransac = int(np.ceil(np.log(1-p) / np.log(1-(1-epsilon)**s)))
# 1177 iterações
```

Escolher o modelo com maior consenso; em empate, menor erro médio. Fazer um único refit com os inliers do melhor modelo e voltar a avaliar o consenso. A fórmula é a da cadeira. As 1177 iterações dependem da hipótese de 50% de outliers; não garantem 99% de sucesso se essa hipótese falhar, nem garantem uma pose correta em geometria mal condicionada.

### 6.3. Matriz essencial e pose relativa

Para imagens da mesma câmara, $K_1=K_2=K$:

$$E=K^T F K.$$

SVD de E, correção de sinais para rotações próprias e imposição dos valores singulares (1,1,0). A decomposição fornece quatro hipóteses $(R,\pm t)$, com duas rotações possíveis. Aplicar a escala $\lVert t\rVert=b_{ij}$ e escolher a pose com mais pontos à frente das duas câmaras (cheirality). O código rejeita empate ou ausência de solução positiva; um vencedor não garante precisão geométrica.

Convenção **fundamental**: $X_j=R_{ji}X_i+t_{ji}$. O centro da segunda câmara no referencial da primeira é $C_j^{(i)}=-R_{ji}^Tt_{ji}$, não o próprio vetor $t_{ji}$. Os eixos são os da câmara OpenCV: X direita, Y baixo, Z frente.

### 6.4. Triangulação DLT

$$P_1=K[I\mid0],\qquad P_2=K[R\mid t].$$

Para uma correspondência $(u,v),(u',v')$, resolver o sistema homogéneo de quatro equações:

$$
\begin{bmatrix}
uP_{1,3}-P_{1,1}\\
vP_{1,3}-P_{1,2}\\
u'P_{2,3}-P_{2,1}\\
v'P_{2,3}-P_{2,2}
\end{bmatrix}X_h=0.
$$

A solução é o último vetor singular direito, seguido da divisão pela coordenada homogénea. Conservar pontos finitos com profundidade positiva nas duas câmaras. Obter a cor RGB na primeira imagem corrigida. O resultado local está no referencial da primeira câmara do par.

Registar erro de reprojeção euclidiano em cada imagem e ângulo de triangulação entre os raios provenientes dos dois centros. Não confundir Sampson (consistência com F) com reprojeção após recuperação de pose e triangulação.

## 7. Reconstrução de sequências — implementação atual obrigatória

O primeiro frame define a origem global. O matching é sempre entre frames sucessivos **da sequência selecionada**, e não entre todos os frames e o primeiro.

```text
passo 1:  612 -> 613 -> 614 -> ... -> 792
passo 18: 612 -> 630 -> 648 -> 666 -> ... -> 792
```

O método segue a composição da Parte II. Como o stereo fornece a transformação do primeiro para o segundo referencial do par, é preciso invertê-la antes de a acumular:

$$H_{i\leftarrow j}=\begin{bmatrix}R_{ji}^T&-R_{ji}^Tt_{ji}\\0&1\end{bmatrix}.$$

$$G_0=I_4,\qquad G_j=G_i H_{i\leftarrow j}.$$

Se $\mathcal P_i$ é a nuvem local triangulada no primeiro referencial do par, transformar cada ponto com $G_i$ **antes** de atualizar a transformação global para o próximo frame.

```python
# G: frame anterior -> frame inicial (F0)
xyz_global = xyz @ G[:3, :3].T + G[:3, 3]
H_rel = np.eye(4)
H_rel[:3, :3] = R.T
H_rel[:3, 3] = -R.T @ T
G_novo = G @ H_rel
nuvens.append(xyz_global)
G = G_novo
anterior = i
im1, k1, d1 = im2, k2, d2
```

Concatenar os pontos globais (incluindo repetidos). O centro global de cada câmara é `G[:3, 3]`. A implementação atual interrompe a cadeia se uma ligação falhar, em vez de inventar uma transformação. Os erros de pose podem acumular-se, mesmo que a composição matricial esteja correta.

## 8. Scripts e execução

| Script | Estado |
|---|---|
| `solve_class7_stereo.py` | Teste de duas imagens; implementação original das funções matemáticas |
| `solve_class7_sequencia.py` | Versão antiga com referência fixa. **Abandonada para a reconstrução global atual** |
| `solve_class7_consecutivos.py` | Versão atual: pares consecutivos e composição para F0; inclui undistort, sincronização e exportações |
| `calibrate_front_24mm(1).py` | Calibração frontal escolhida |
| `visualizar.py` | Visualizador local Open3D (não altera reconstrução); código básico apresentado na secção 10 |

Estrutura esperada no computador do aluno:

```text
PART3/
├── solve_class7_stereo.py
├── solve_class7_consecutivos.py
├── 2026-12-04_15-14-37-front.mp4
├── 2026-12-04_15-14-37-front_sei.csv
├── calibracao/K_front.mat
├── visualizar.py
└── resultados_passo18/
```

Comando atual (WSL/Ubuntu):

```bash
python3 solve_class7_consecutivos.py \
    2026-12-04_15-14-37-front.mp4 \
    2026-12-04_15-14-37-front_sei.csv \
    resultados_passo18 \
    --K calibracao/K_front.mat \
    --inicio 17 --fim 22 --passo-frames 18
```

Dependências: Python, NumPy, SciPy, OpenCV com SIFT e FFmpeg/ffprobe disponível no PATH. `--limiar` (3 px por defeito), `--verbose` (cada iteração do RANSAC) e `--guardar-matches` são opcionais. A pasta de saída deve ser nova ou vazia; usar outro nome para repetir o teste.

Para a janela 17–22 s, o script seleciona o frame mais próximo do início (612, 16,9983 s) e o último até ao fim (792, 21,9994 s). São 181 frames originais, distância integrada de 19,205536 m. Com passo 18, são 11 frames selecionados, 10 pares, baseline média de aproximadamente 1,921 m.

### Ficheiros produzidos

```text
resultados_passo18/
├── referencia.png              # primeira imagem corrigida
├── comparacao.csv               # métricas e estado de cada par
├── trajetoria.csv               # frame,x_m,y_m,z_m
├── trajetoria.mat               # G_all, frame_indices, centros_m
├── pointcloud_global.ply         # nuvem RGB concatenada em F0
├── pointcloud_global.mat         # xyz, rgb, frame_ref, frame_origem, baseline_m
├── transform_0612.mat           # G inicial
├── transform_0630.mat           # G acumulada
└── par_0612_0630/
    ├── fundamental.mat          # F, x1, x2, inliers
    ├── stereo_transform.mat     # K,F,E,R,T,P1,P2,C2,baseline,H_rel,G_ref,G_frame,etc.
    ├── pointcloud.mat           # xyz local, rgb, angle_deg, x1,x2,xyz_global,G_ref
    └── pointcloud.ply           # nuvem local
```

## 9. Experiências realizadas e diagnóstico

### 9.1. Teste de dois frames

Primeira imagem sempre no frame 612, em 16,9983 s; as segundas imagens são realmente captadas mais tarde, não se altera arbitrariamente a escala de um mesmo par.

| Métrica | 1,87694 m (17,5010 s) | 2,93217 m (17,7761 s) |
|---|---:|---:|
| Matches | 1708 | 1518 |
| Inliers | 1077 | 947 |
| Fração de inliers | 63,06% | 62,38% |
| Pontos 3D válidos | 1076 | 944 |
| Sampson médio | 0,557 px | 0,584 px |
| Reprojeção imagem 1 | 0,513 px | 0,884 px |
| Reprojeção imagem 2 | 0,559 px | 0,998 px |
| Profundidade mediana | 28,26 m | 29,45 m |
| Profundidade máxima | 429,15 m | 65,85 m |
| Ângulo de triangulação mediano | 0,678° | 1,037° |

O primeiro par apresentou 1076/1077 pontos com cheirality positiva e valores singulares de E próximos (diferença relativa de cerca de 0,26%). O segundo apresentou 944/947. A translação recuperada é coerente com movimento principalmente longitudinal. Isto não comprova precisão métrica absoluta. Existe ainda uma imagem extraída aos 18,3047 s, baseline 4,97495 m; não há resultados confirmados do teste específico com esse par.

### 9.2. Referência fixa, todos os frames (versão antiga)

- 180 pares `612 -> j`, baseline crescente até 19,2055 m.
- 104 748 pontos na nuvem global; Z mediano 28,97 m, percentil 95 de 54,87 m, máximo de 79 782 m.
- Mediana da fração de inliers: 32,37%.
- Nos últimos pares, a perda de sobreposição e o baixo consenso produziram poses instáveis; ocorreram erros de reprojeção muito elevados e deslocamentos entre posições estimadas fisicamente impossíveis.
- Esta versão não deve ser retomada como implementação principal. O aluno pediu explicitamente frames consecutivos e composição para a origem.

### 9.3. Pares consecutivos, passo 1 (todos os frames)

Os ficheiros locais `comparacao(2).csv`, `pointcloud_global(1).mat`, `pointcloud_global(3).ply` e `trajetoria.csv` correspondem a esta experiência. As versões posteriores com sufixos `(3)` no CSV, `(2)` no MAT e `(4)` no PLY são duplicados dos mesmos resultados, não do teste com passo 18.

| Métrica | Resultado verificado |
|---|---:|
| Pares / poses | 180 / 181 |
| Pontos 3D | 832 068 |
| Baseline média | 0,106697 m |
| Mediana da fração de inliers | 94,19% |
| Mediana do erro médio de reprojeção por par (im. 1 / 2) | 0,340 / 0,342 px |
| Mediana dos ângulos medianos de triangulação por par | 0,0741° |
| Z global mediano | 26,31 m |
| Z global máximo | 1 261 813 m |
| Posição final da câmara em F0 (X,Y,Z) | (0,5455; −0,0176; 18,7064) m |
| Distância integrada da telemetria | 19,2055 m |

A composição está implementada com a convenção correta e a trajetória global é aproximadamente plausível, mas isto não valida as poses individuais. Por exemplo, no par 695→696 a baseline é 0,10989 m e o centro relativo estimado é (0,09873; 0,04064; −0,02602) m, predominantemente lateral e parcialmente para trás.

**Diagnóstico:** a baseline de cerca de 10 cm para uma cena com objetos a dezenas de metros, em movimento principalmente frontal, gera ângulos de triangulação muito pequenos. Pequenos erros de localização SIFT e de pose provocam grandes erros de profundidade. Um erro de reprojeção baixo e muitos inliers não asseguram uma reconstrução 3D precisa. A concatenação de todas as nuvens, incluindo pontos mal condicionados, agrava a visualização.

### 9.4. Pares consecutivos, passo 18 — estado mais recente

O aluno foi orientado a executar o mesmo script com `--passo-frames 18`, sem alterações matemáticas. O objetivo é obter baselines da ordem de 2 m, mantendo sobreposição e apenas dez composições.

**Último resultado comunicado pelo terminal do aluno:** `PointCloud with 9448 points.` ao executar `visualizar.py`. Este valor é compatível com uma sequência reduzida, mas não permite confirmar por si só que os dez pares terminaram ou que a geometria melhorou. O CSV, MAT, PLY e trajetória genuínos desta execução ainda não foram recebidos/validados nesta sessão. Não confundir com os ficheiros duplicados da experiência de passo 1.

Passos alternativos já discutidos: 5 (~0,53 m), 10 (~1,07 m), 18 (~1,92 m), 30 (~3,20 m). São estimativas médias para esta janela, não baselines fixas; os valores reais vêm do CSV.

## 10. Visualização Open3D — problema atual

A reconstrução corre no Ubuntu/WSL. Pretende-se usar Open3D para visualizar o PLY interativamente, com RGB, zoom e rotação. Não utilizar o Open3D para alterar a nuvem nesta fase.

```python
import open3d as o3d

pcd = o3d.io.read_point_cloud("resultados_passo18/pointcloud_global.ply")
print(pcd)
o3d.visualization.draw_geometries(
    [pcd], window_name="Tesla - Stereo Temporal", width=1600, height=900
)
```

O primeiro erro foi `GLFW Error: EGL: Library not found`. Foram instaladas `libegl1`, `libegl-mesa0`, `libgbm1` e `libwayland-server0` (as bibliotecas GL/Mesa principais já estavam instaladas). O erro passou para:

```text
PointCloud with 9448 points.
[Open3D WARNING] GLFW Error: EGL: Failed to find a suitable EGLConfig
[Open3D WARNING] Failed to create window
[Open3D WARNING] [DrawGeometries] Failed creating OpenGL window.
```

A leitura do PLY funciona; falha a janela gráfica. A distribuição atualmente em uso apresenta pacotes Ubuntu 20.04 (focal), segundo o log do apt. A causa exata da falha EGLConfig ainda não foi isolada.

Comandos de diagnóstico sugeridos (resultado ainda não recebido):

```bash
LIBGL_ALWAYS_SOFTWARE=1 XDG_SESSION_TYPE=x11 python3 visualizar.py
glxinfo -B
echo $DISPLAY
echo $WAYLAND_DISPLAY
ls /mnt/wslg
```

Alternativa preferida para não perder tempo com o WSL: executar apenas o visualizador nativamente no Windows, porque os ficheiros já residem no disco C: (`/mnt/c/Faculdade/Faculdade/Cadeiras/4º ANO/PIV/Projeto/PART3` no WSL).

No PowerShell, na pasta PART3, com uma versão de Python compatível com Open3D:

```powershell
py -m pip install open3d
py visualizar.py
```

Não é necessário repetir a reconstrução. A visualização da trajetória pode ser adicionada com `o3d.geometry.LineSet`; as coordenadas correspondem às colunas 1:4 de `trajetoria.csv` (ignorando a coluna frame). Se houver pontos extremos, permitir um limite de distância apenas para representação gráfica, sem reescrever o PLY.

## 11. Próximos passos — ordem de trabalho

1. Resolver a visualização Open3D (preferencialmente Windows nativo se o WSL continuar a falhar).
2. Abrir a nuvem de 9448 pontos e confirmar que pertence a `resultados_passo18`. Obter os ficheiros novos `comparacao.csv`, `pointcloud_global.mat`/`.ply` e `trajetoria.csv`/`.mat` dessa pasta.
3. Confirmar no CSV a sequência `612→630`, `630→648`, ..., `774→792`, o número de pares efetivamente concluídos, as baselines, a reprojeção, a paralaxe e a consistência das poses. Visualizar a nuvem e a trajetória. Comparar com passo 1 e, se necessário, testar outros passos com o mesmo código.
4. Não considerar a reconstrução validada apenas pelo número de pontos ou por um erro de reprojeção baixo. A geometria das fachadas/rua e a estabilidade das profundidades devem ser avaliadas. Se for necessário alterar algoritmos, discutir primeiro com o aluno.
5. Só depois de obter uma reconstrução frontal satisfatória, repetir nas restantes câmaras com calibração própria.
6. Determinar as extrínsecas entre câmaras/veículo para fusão multicâmara. Foram discutidos objetos estáticos comuns de dimensões conhecidas (por exemplo sinais) e compensação do movimento quando as observações não são simultâneas. Ainda não há método de extrínsecas validado nem fusão multicâmara implementada.
7. Avaliar extensões de representação semântica e comparação com COLMAP separadamente, sem substituir a solução matemática da cadeira.

## 12. Resumo para o próximo agente

A prioridade atual não é reescrever o stereo nem acrescentar métodos: é **validar a reconstrução por pares consecutivos da sequência subamostrada (passo 18) e visualizá-la em Open3D**. O código de referência é `solve_class7_consecutivos.py`; não regressar à referência fixa. Preservar a convenção de transformação, a baseline integrada entre os frames do par e a calibração frontal. A última execução local reportou 9448 pontos, mas ainda não se dispõe dos resultados novos completos. O bloqueio imediato é a criação da janela OpenGL/EGL no WSL.
