"""Construction of the static Gaussian representation from registered surfaces.

The seed stage samples the road and facade meshes and aligns each Gaussian with
its local surface. Registered point observations and archived Depth Anything 3
estimates supply candidate detail beyond those surfaces. Spatial consistency
checks and the estimated paths of vehicles help reject duplicate geometry and
traces of traffic.

A separate stage proposes facade extensions from the dense metric point cloud.
Selection combines local geometric support with votes from the training images.
The final assembly joins the fitted walls, retained detail and coloured
extensions. It omits the initial road Gaussians because the replay renders the
road as a separate photographic mesh.
"""

from pathlib import Path

import cv2
import numpy as np
from shared.cameras import OPTICAL_TO_FLU
from reconstruction.export import concat, subset
from reconstruction.road import sample_objects
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from reconstruction.surfaces import panels
from shared.utils import BASE, MAP, ROOT, SCENE, SOURCE, STREET, digest, masked_image, read, save_json

# O passo de 5,8 cm é medido na superfície 3D e independe da resolução da fotografia.
PITCH = 0.058
CONTRAST = 18  # change of intensity over half the sampling interval
# Os dois primeiros desvios-padrão seguem a fachada. O terceiro define a espessura das novas gaussianas.
PATCH_SCALE = (0.054, 0.054, 0.008)
PATCH_OPACITY = 0.92


# Amostragem da estrada e das fachadas a partir da malha e da respetiva textura.
def raster_grid(uv, faces):
    """Recover the UV cell index despite compacted vertices and missing quads."""
    # O primeiro e o último vértice ocupam cantos opostos de uma célula.
    # Como os UV vão de 0 a 1, o inverso de cada intervalo dá o número de células nesse eixo.
    extent = uv[faces[0, -1]] - uv[faces[0, 0]]
    width, height = np.rint(1 / extent).astype(int)
    pos = uv * [width, height]
    rounded = np.rint(pos).astype(int)
    if not np.allclose(pos, rounded, rtol=0, atol=1e-4):
        raise ValueError("Non-lattice UVs")
    cells = rounded[faces]
    # O padrão fixa a diagonal comum aos dois triângulos. A interpolação em oriented depende desta ordem.
    pattern = np.array([[0, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 1]])
    if np.any(cells - cells[:, :1] != pattern):
        raise ValueError("Unexpected triangle diagonal")
    # As células sem geometria ficam a -1, mesmo que a textura ainda tenha cor nessa zona.
    lookup = np.full((height, width), -1, int)
    x, y = cells[:, 0].T
    lookup[y, x] = np.arange(len(faces))
    if (lookup >= 0).sum() != len(faces):
        raise ValueError("Overlapping UV cells")
    return lookup


def oriented(xyz, faces, local, steps=None):
    """Barycentric centre and metric texture derivatives on each active triangle."""
    u, v = local.T
    # A diagonal u + v = 1 separa os dois triângulos no referencial da célula.
    # No segundo partimos do canto (1, 1) e invertemos as arestas para manter o sentido de u e v.
    upper = (u + v > 1).astype(int)[:, None]
    origin, a, b = xyz[np.where(upper, faces[:, [5, 3, 4]], faces[:, :3])].transpose(1, 0, 2)
    du, dv = (a - origin) * (1 - 2 * upper), (b - origin) * (1 - 2 * upper)
    centre = origin + (u[:, None] - upper) * du + (v[:, None] - upper) * dv
    if steps is None:
        return centre.astype("f")
    # Para medir distâncias bastam os centros. Para desenhar cada gaussiana precisamos também de três eixos.
    norm = lambda v: np.linalg.norm(v, axis=1, keepdims=True)
    tangent = du / norm(du)
    normal = np.cross(du, dv)
    normal /= norm(normal)
    across = np.cross(normal, tangent)
    basis = np.stack((tangent, across, normal), axis=-1)
    # O SciPy devolve (x, y, z, w). O renderizador espera a parte escalar w em primeiro lugar.
    quat = Rotation.from_matrix(basis).as_quat()[:, [3, 0, 1, 2]]
    # As larguras tangenciais permitem que as gaussianas vizinhas se sobreponham.
    # A espessura depende do menor passo local para que a superfície se mantenha fina.
    spacing = np.column_stack((norm(du), norm(dv))) * steps
    scale = np.column_stack((0.82 * spacing, 0.10 * spacing.min(axis=1)))
    return centre.astype("f"), quat.astype("f"), scale.astype("f")


def detail(image, keep, colors, area, lookup):
    """Find high-contrast photo cells with four valid half-pitch child footprints."""
    height, width = area.shape
    h, w = lookup.shape
    size = (width * 2, height * 2)
    fine = cv2.resize(image[:, :, :3], size, interpolation=cv2.INTER_AREA)
    # Ao reduzir a máscara binária pela média, obtemos a fração válida de cada subcélula.
    valid = cv2.resize(keep.astype("f"), size, interpolation=cv2.INTER_AREA) > 0.9999
    x = ((np.arange(size[0]) + 0.5) * w / size[0]).astype(int)
    y = ((np.arange(size[1]) + 0.5) * h / size[1]).astype(int)
    valid &= lookup[np.ix_(y, x)] >= 0
    # Os eixos 1 e 3 agrupam as quatro subcélulas que iriam substituir cada amostra original.
    cells = (height, 2, width, 2)
    eligible = (area > 0.9999) & valid.reshape(cells).all(axis=(1, 3))

    gray = cv2.cvtColor(fine, cv2.COLOR_BGR2GRAY)
    # A amplitude dos quatro tons de cinzento deteta pormenores que se perderiam ao tirar a média.
    split = np.ptp(gray.reshape(cells), axis=(1, 3)) >= CONTRAST
    # Se um contorno coincidir com a fronteira entre células, ambas podem parecer uniformes.
    # Nesse caso comparamos as médias das células adjacentes e refinamos os dois lados.
    coarse = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY).astype(np.int16)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        edge = eligible[a] & eligible[b] & (np.abs(coarse[a] - coarse[b]) >= 2 * CONTRAST)
        split[a] |= edge
        split[b] |= edge
    return split & eligible, fine


def sample(xyz, uv, faces, image, tags, pitch):
    """Sample a regular metric lattice across cell boundaries, omitting alpha holes."""
    lookup = raster_grid(uv, faces)
    h, w = lookup.shape
    # Estimamos as dimensões da célula típica pela mediana dos comprimentos das arestas em cada direção.
    # Arredondamos só depois de calcular a dimensão do painel inteiro para evitar desvios acumulados.
    d = xyz[faces[:, 1:3]] - xyz[faces[:, :1]]
    width, height = np.maximum(1, np.rint(np.median(np.linalg.norm(d, axis=2), axis=0) * [w, h] / pitch)).astype(int)
    u, v = (np.arange(width) + 0.5) * w / width, (np.arange(height) + 0.5) * h / height
    flat = lookup[np.ix_(v.astype(int), u.astype(int))]
    j, i = np.nonzero(flat >= 0)
    if tags.shape != image.shape[:2]:
        raise ValueError("Mismatched surface provenance")
    # O meio passo localiza o centro da amostra na textura, que pode ter outra resolução.
    tx = ((i + 0.5) * image.shape[1] / width).astype(int)
    ty = ((j + 0.5) * image.shape[0] / height).astype(int)
    # A etiqueta 0 exclui a amostra, 128 indica preenchimento e 255 identifica uma observação fotográfica.
    ok = tags[ty, tx] > 0
    if image.shape[2] == 4:
        ok &= image[ty, tx, 3] >= 128
    j, i, tx, ty = j[ok], i[ok], tx[ok], ty[ok]
    x, y = u[i], v[j]
    steps = np.array([w / width, h / height])
    # Junto ao limite da máscara, conservamos a cor do píxel central.
    # Só fazemos a média da área quando praticamente toda a região tem fotografia válida.
    photo = tags[ty, tx] == 255
    # O OpenCV lê em BGR. As gaussianas guardam os canais pela ordem RGB.
    rgb = image[ty, tx, :3][:, ::-1].copy()
    keep = tags == 255
    if image.shape[2] == 4:
        keep &= image[:, :, 3] >= 128
    area = cv2.resize(keep.astype("f"), (width, height), interpolation=cv2.INTER_AREA)
    use = photo & (area[j, i] > 0.9999)
    colors = cv2.resize(image[:, :, :3], (width, height), interpolation=cv2.INTER_AREA)
    rgb[use] = colors[j[use], i[use], ::-1]
    # As distâncias à malha usam sempre os centros iniciais, mesmo onde o contraste justifica mais detalhe.
    coarse = oriented(xyz, faces[flat[j, i]], np.column_stack((x % 1, y % 1)))
    split, fine = detail(image, keep, colors, area, lookup)
    replace = split[j, i] & photo
    # Substituímos cada amostra escolhida por quatro, com metade do passo em cada direção.
    # Cada novo centro pode cair noutro triângulo, pelo que voltamos a calcular a normal.
    ci = (2 * i[replace, None] + [0, 1, 0, 1]).ravel()
    cj = (2 * j[replace, None] + [0, 0, 1, 1]).ravel()
    x = np.r_[x[~replace], (ci + 0.5) * w / (2 * width)]
    y = np.r_[y[~replace], (cj + 0.5) * h / (2 * height)]
    steps = steps * np.r_[np.ones((~replace).sum()), np.full(len(ci), 0.5)][:, None]
    rgb = np.concatenate((rgb[~replace], fine[cj, ci, ::-1]))
    photo = np.r_[photo[~replace], np.ones(len(ci), bool)]
    # A parte inteira de (x, y) identifica a célula e a parte fracionária dá as coordenadas dentro dela.
    which = lookup[y.astype(int), x.astype(int)]
    xyz, quat, scale = oriented(xyz, faces[which], np.column_stack((x % 1, y % 1)), steps)
    return {"xyz": xyz, "quat": quat, "scale": scale, "rgb": rgb, "photo": photo}, coarse


def build():
    base, dest = BASE / "full", MAP
    dest.mkdir(parents=True, exist_ok=True)
    info = read(base / "road.json")
    world = info["world"]
    # Os limiares de distância pressupõem o referencial de P1 em metros, com Z para cima.
    if world["geometry"] != "person1" or world["axes"] != "world_z_up" or world["units"] != "m":
        raise ValueError("Unexpected world")
    road = cv2.imread(str(base / "road-source.png"), 0)
    groups, coarse, walls = [], [], []
    report = {"world": world, "pitch_m": PITCH, "files": {}, "panels": {}}
    # A estrada ocupa as primeiras posições. O treino e a exportação usam esta ordem para separar o chão.
    for kind, file in enumerate(("road.glb", "buildings.glb")):
        path = base / file
        report["files"][file] = digest(path)
        for name, xyz, uv, faces, image in panels(path):
            if kind:
                tags = cv2.imread(str(base / "provenance" / f"{name}.png"), 0)
            else:
                # O troço começa à distância indicada no nome, em metros. Cada metro ocupa 8 × 6 píxeis.
                start = int(name.split("-")[1]) * 48
                source = road[:, start : start + image.shape[1]]
                tags = np.where(source >= 2, 255, 128 * source)
            data, centres = sample(xyz, uv, faces, image, tags, PITCH)
            coarse.append(centres)
            if kind:
                walls.append(centres)
            data["kind"] = np.full(len(data["xyz"]), kind, np.uint8)
            groups.append(data)
            report["panels"][name] = {"samples": len(data["xyz"])}
    arrays = concat(groups)
    if not all(np.isfinite(a).all() for a in arrays.values()) or np.min(arrays["scale"]) <= 0:
        raise ValueError("Invalid seed")
    np.testing.assert_allclose(np.linalg.norm(arrays["quat"], axis=1), 1, atol=1e-6)
    report.update(count=len(arrays["kind"]), road=int((arrays["kind"] == 0).sum()))
    np.savez_compressed(dest / "fine.npz", **arrays)
    save_json(dest / "fine.json", report)
    # A primeira nuvem serve para evitar sobreposições. A segunda permite medir a distância só às paredes.
    return np.concatenate(coarse), np.concatenate(walls)


# Filtragem dos pontos que podem acrescentar detalhe à geometria já coberta pelos painéis.
def swept(points):
    """Conservative exclusion only, never modify, reconnect or extrapolate tracks."""
    centers, yaws, sizes, labels, times, count = sample_objects()
    poses = []
    for i, (p, angle, size) in enumerate(zip(centers, yaws, sizes, strict=True)):
        poses.append(np.r_[p, angle, size])
        # Os primeiros count registos são do tráfego. Interpolamos apenas dentro da mesma trajetória
        # e até 0,10 s entre observações. Nos registos seguintes, do próprio veículo, dispensamos este limite.
        if not i or labels[i - 1] != labels[i] or (i < count and times[i] - times[i - 1] > 0.10):
            continue
        travel = centers[i - 1] - p
        # Usamos a rotação mais curta, mesmo na passagem de π para −π.
        turn = (yaws[i - 1] - angle + np.pi) % (2 * np.pi) - np.pi
        # Ao deslocamento do centro somamos o arco descrito por um canto da caixa.
        # Um passo máximo de 15 cm e a margem de 20 cm cobrem também pequenas diferenças de inclinação.
        motion = np.linalg.norm(travel) + abs(turn) * np.linalg.norm(size[:2]) / 2
        steps = int(np.ceil(motion / 0.15))
        for j in range(1, steps):
            poses.append(np.r_[p + travel * j / steps, angle + turn * j / steps, size])
    index = cKDTree(points)
    reject = np.zeros(len(points), bool)
    poses = np.unique(poses, axis=0)
    for pose in poses:
        # As posições referem-se à base. Subimos meia altura para testar a caixa em torno do seu centro.
        p = pose[:3] + [0, 0, pose[6] / 2]
        half = pose[4:] / 2 + 0.20
        # A esfera circunscrita restringe a pesquisa. O teste final usa os três eixos locais da caixa.
        nearby = np.asarray(index.query_ball_point(p, np.linalg.norm(half)), int)
        if nearby.size:
            c, s = np.cos(pose[3]), np.sin(pose[3])
            local = (points[nearby] - p) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            reject[nearby[(abs(local) <= half).all(axis=1)]] = True
    return reject


def neighbourhood(xyz):
    """The third neighbour sets the spacing. PCA uses twelve samples including the point."""
    if len(xyz) < 12 or not np.isfinite(xyz).all():
        raise ValueError("Amostra insuficiente ou não finita")
    d, idx = cKDTree(xyz).query(xyz, k=12, workers=2)
    normal = np.empty(xyz.shape, np.float32)
    variance = np.empty(xyz.shape, np.float32)
    # Calculamos a PCA por blocos para limitar a memória ocupada pelas vizinhanças.
    for start in range(0, len(xyz), 20000):
        part = slice(start, start + 20000)
        neighbours = xyz[idx[part]]
        neighbours -= neighbours.mean(1, keepdims=True)
        # eigh ordena os valores próprios por ordem crescente. A menor variância mede a dispersão
        # perpendicular ao plano local e o vetor próprio correspondente dá a normal.
        values, axes = np.linalg.eigh(neighbours.transpose(0, 2, 1) @ neighbours)
        normal[part] = axes[:, :, 0]
        variance[part] = np.maximum(0, values / 12)
    # Uma reta também teria resíduo baixo. Exigimos dispersão nos dois eixos do plano.
    planar = (variance[:, 0] < 0.25 * variance[:, 1]) & (variance[:, 1] > 0.1 * variance[:, 2])
    return {
        "normal": normal,
        # A consulta inclui o próprio ponto na posição zero. A posição 3 corresponde ao terceiro vizinho.
        "spacing": d[:, 3].astype(np.float32),
        "planar": planar,
        "residual_m": np.sqrt(variance[:, 0]),
    }


def visible_pixels(xyz, spacing, frame, valid):
    """Teste aproximado de oclusão antes da segmentação, no domínio retificado."""
    K = np.asarray(frame["K"], np.float32)
    T = np.asarray(frame["T_world_cam"], np.float32)
    # T_world_cam dá a pose da câmara no mundo. Com os pontos em linha, subtraímos o centro
    # e multiplicamos à direita pela rotação para passar ao referencial da câmara.
    px = (xyz - T[:3, 3]) @ (T[:3, :3] @ K.T)
    x, y, z = px.T
    h, w = valid.shape
    # Testamos os limites em coordenadas homogéneas antes de dividir pela profundidade.
    ids = np.flatnonzero((z > 0) & (x >= 0) & (x < (w - 1) * z) & (y >= 0) & (y < (h - 1) * z))
    u, v = np.rint(px[ids, :2] / z[ids, None]).astype(np.int32).T
    # A nuvem tem intervalos por onde podem aparecer pontos de uma superfície mais distante.
    # O mínimo local em 3 × 3 células de 2 píxeis reduz os votos atribuídos a esses pontos.
    depth = np.full(((h + 1) // 2, (w + 1) // 2), np.inf, np.float32)
    np.minimum.at(depth, (v // 2, u // 2), z[ids])
    near = cv2.erode(depth, np.ones((3, 3), np.uint8))[v // 2, u // 2]
    # A folga acompanha o espaçamento local até ao máximo de 1% da profundidade.
    tol = np.minimum(spacing[ids], 0.01 * z[ids])
    ok = (valid[v, u] != 0) & (z[ids] <= near + tol)
    return ids[ok], u[ok], v[ok]


def vote_colours(ids, colours, fallback):
    """Median of observations only. Integer seeds use half-up rounding, patch votes keep half-steps."""
    n = len(fallback)
    count = np.bincount(ids, minlength=n)
    used = count > 0
    # Cada soma acumulada aponta para o fim de um grupo de votos. Com um número ímpar de votos,
    # lo e hi coincidem. Com um número par, a mediana fica entre as duas posições centrais.
    end = count.cumsum()[used]
    lo = end - count[used] // 2 - 1
    hi = end - (count[used] + 1) // 2
    result = fallback.copy()
    # A ordenação agrupa os votos por ponto e, dentro de cada grupo, por intensidade do canal.
    for j in range(3):
        # Reservamos os oito bits menos significativos para a intensidade do canal.
        packed = ids.astype(np.uint64) << 8
        packed |= colours[:, j].astype(np.uint64)
        packed.sort()
        middle = (packed[lo] % 256 + packed[hi] % 256) * 0.5
        if result.dtype == np.uint8:
            middle = np.floor(middle + 0.5)
        result[used, j] = middle
    return result, count


def time_span(ids, seq, n):
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    # Um ponto sem votos mantém o intervalo em −∞ e falha qualquer teste de separação temporal positiva.
    np.minimum.at(lo, ids, seq)
    np.maximum.at(hi, ids, seq)
    return hi - lo


def surface_seed(spacing, normals, planar):
    """Clip local spacing at its 99th percentile and orient supported thin patches."""
    upper = np.percentile(spacing, 99)
    scales = np.repeat(np.clip(spacing, 0.01, upper)[:, None], 3, axis=1)
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (len(spacing), 1))
    # Sem um plano bem definido, mantemos uma gaussiana esférica. Nos restantes casos escolhemos
    # o sinal da normal que evita a rotação de 180° a partir de +Z.
    n = normals[planar].copy()
    n[n[:, 2] < 0] *= -1
    # Rotação mínima de +Z para a normal de PCA, sem escolher o sentido da fachada.
    q = np.column_stack([1 + n[:, 2], -n[:, 1], n[:, 0], np.zeros(len(n))])
    quats[planar] = q / np.linalg.norm(q, axis=1)[:, None]
    scales[planar, 2] *= 0.5
    return scales, quats


def residual(coarse):
    data = read(ROOT / "manifest.json")
    path = SOURCE / "person1_input/densificada/oeiras_densificada_calibracao_poses.mat"
    if digest(path) != data["provenance"]["sha256"][path.name]:
        raise ValueError("Unexpected dense input")
    m = loadmat(path, simplify_cells=True)
    if m["referencia_seq_sei"] != 80533 or m["unidade"] != "metros" or m["xyz"].shape != (799744, 3):
        raise ValueError("Wrong anchor, units or point count")
    np.testing.assert_allclose(m["T_referencial_anterior_para_denso"], np.eye(4))
    # Do referencial ótico frontal passamos para os eixos de P1 com (frente, esquerda, cima) = (Z, −X, −Y).
    xyz = (m["xyz"] @ OPTICAL_TO_FLU.T).astype("f")
    old = np.load("results/phase4b/native.npz")["xyz"]
    # Cada ponto da versão anterior deve ter uma correspondência num raio de 1 cm.
    offset = cKDTree(xyz).query(old, workers=2)[0]
    if offset.max() > 0.01:
        raise ValueError("Previous world no longer matches dense points at voxel precision")
    # Os pontos DA3 já passaram pelos testes de proximidade a P1, densidade local, tráfego e interseção
    # com as duas versões do percurso completo. Voltamos a verificá-los em conjunto com a rua atual.
    detail = Path("inputs/details-supported.bin")
    if digest(detail) != "d329ae0270b24f361b333132cf2427147b95c2ca07ee0b1cd3a5b59c80345218":
        raise ValueError("Expected the archived, registered and filtered DA3 samples")
    da = np.fromfile(detail, "<f4").reshape(-1, 6)
    # kind distingue estrada (0), fachada (1), nuvem de P1 (2) e detalhe DA3 (3).
    source = np.r_[np.full(len(xyz), 2, "u1"), np.full(len(da), 3, "u1")]
    rgb = np.vstack([m["rgb"], da[:, 3:]]).astype("u1")
    xyz = np.vstack([xyz, da[:, :3]])
    tl = read(SCENE / "full/timeline.json")
    trajectory = np.array([f["T_we"] for f in tl["frames"]]).reshape(-1, 4, 4)[:, :3, 3]
    # Medimos a altura em relação à posição mais próxima do percurso em planta para acompanhar o declive.
    distance, i = cKDTree(trajectory[:, :2]).query(xyz[:, :2], workers=2)
    height = xyz[:, 2] - trajectory[i, 2]
    region = (distance < 34) & (height > -2.35) & (height < 25)
    ids = np.flatnonzero(region)
    # Por cada cubo de 6 cm conservamos o primeiro ponto. A ordem da concatenação dá prioridade a P1.
    cells = np.floor(xyz[ids] / 0.06).astype("i4")
    ids = ids[np.unique(cells, axis=0, return_index=True)[1]]
    reject = swept(xyz[ids])
    ids = ids[~reject]
    # O filtro de distância evita duplicar os painéis. O do terceiro vizinho elimina pontos isolados.
    gap = cKDTree(coarse).query(xyz[ids], distance_upper_bound=0.25, workers=3)[0]
    ids = ids[gap > 0.19]
    spacing = cKDTree(xyz[ids]).query(xyz[ids], k=[4], workers=2)[0].ravel()
    ids = ids[spacing < 0.45]
    return dict(xyz=xyz[ids], rgb=rgb[ids], kind=source[ids], spacing=spacing[spacing < 0.45].astype("f"))


def consistent(ids, seq, colors, fallback):
    """Use the per-channel median and require distinct acquisition times."""
    rgb, votes = vote_colours(ids, colors, fallback)
    # Pelo menos metade dos votos tem de estar perto da mediana. São necessários dois ou mais
    # votos nessas condições, com uma diferença de pelo menos 6 entre o primeiro e o último valor de seq.
    good = np.mean(abs(colors.astype("i2") - rgb[ids]), axis=1) < 38
    span = time_span(ids[good], seq[good], len(rgb))
    n = np.bincount(ids[good], minlength=len(rgb))
    return rgb, (span >= 6) & (n >= np.maximum(2, votes / 2))


def refine(src):
    """Estimate colour and local orientation after the visibility test."""
    xyz, spacing = src["xyz"], src["spacing"]
    views = read(MAP / "views.json")
    samples = []
    for frame in views:
        # As vistas reservadas para avaliação ficam de fora da estimativa de cor.
        if frame["split"] != "train":
            continue
        image, keep = masked_image(MAP, frame)
        indices, u, v = visible_pixels(xyz, spacing, frame, keep)
        seq = np.full(len(indices), frame["seq"])
        samples.append((indices, seq, image[v, u, ::-1]))
    rgb, ok = consistent(*[np.concatenate(x) for x in zip(*samples)], src["rgb"])
    where = np.flatnonzero(ok)
    # Recalculamos a orientação local com os pontos que passaram no teste fotográfico.
    local = neighbourhood(xyz[where])
    scale, quat = surface_seed(local["spacing"], local["normal"], local["planar"])
    # Depois do teste de visibilidade, os vizinhos que restam podem ficar muito mais longe.
    # Limitamos o aumento de escala pelo espaçamento original para preservar estruturas finas.
    scale = np.minimum(scale * 0.72, spacing[where, None] * 1.2).clip(0.012, 0.22)
    return dict(
        xyz=xyz[where],
        rgb=rgb[where],
        scale=scale.astype("f"),
        quat=quat.astype("f"),
        kind=src["kind"][where],
        photo=np.ones(len(where), bool),
    )


def anchor(src, wall):
    """Require dense tangential returns near fitted architecture as well as consistent colour."""
    xyz = src["xyz"]
    near = cKDTree(wall).query(xyz, distance_upper_bound=0.46, workers=2)[0]
    local = neighbourhood(xyz)
    # Raios de cor semelhante também se cruzam em espaço vazio. Para aceitar um ponto pedimos
    # uma vizinhança densa e quase plana, com desvio-padrão inferior a 1,8 cm na direção da normal.
    ok = (near < 0.46) & local["planar"] & (local["spacing"] < 0.10)
    ok &= local["residual_m"] < 0.018
    # Repetimos o teste de densidade só entre os candidatos que passaram os filtros anteriores.
    ids = np.flatnonzero(ok)
    d = cKDTree(xyz[ids]).query(xyz[ids], k=[12], workers=2)[0].ravel()
    chosen = ids[d < 0.23]
    result = subset(src, chosen)
    # A maior redução é no eixo normal para manter o detalhe junto à parede.
    result["scale"] *= np.array([0.75, 0.75, 0.35])
    np.savez_compressed(MAP / "anchored.npz", **result)


# Extensão das fachadas com a nuvem geométrica final, excluindo o espaço percorrido pelos veículos.
STEP = 0.065
# Estes segmentos foram marcados em planta, em metros no referencial de P1. Delimitam a pesquisa.
# A extensão efetiva de cada parede depende dos pontos encontrados nas proximidades.
RETURNS = {
    101: ((20.45, -6.10), (20.28, -2.14)),  # end of yellow storefront
    102: ((23.90, -3.86), (23.76, -6.27)),  # opposite return across side street
    103: ((24.27, 5.25), (22.55, 16.3)),
    104: ((19.44, 9.85), (18.02, 21.2)),
    105: ((-0.25, -2.22), (2.28, -12.5)),
    106: ((-2.45, -2.54), (-0.15, -2.18)),
    107: ((53.60, 16.0), (74.45, 26.0)),
    108: ((74.4, 26.0), (75.63, 26.95)),
    109: ((75.63, 26.95), (76.48, 28.77)),
    110: ((76.48, 28.77), (75.06, 42.15)),
    111: ((83.0, 40.45), (83.6, 48.2)),
    112: ((26, -0.15), (29.46, -0.42)),
    113: ((-54.9, 22.9), (-60.6, 25.9)),
    114: ((-54.85, 22.9), (-55.45, 26.9)),
    115: ((-55.45, 26.9), (-63.0, 31.05)),
    116: ((-31.3, 3.0), (-29.7, 12.5)),
    117: ((-21.9, -8.0), (-19.9, -6.65)),
    118: ((-21.9, -8.0), (-17.4, -17.5)),
    119: ((11.1, -8.1), (8.2, -4.9)),
    120: ((5.15, -14.85), (-3.2, -25.15)),
    121: ((26.85, -6.2), (34.04, -12.85)),
    122: ((41.8, -4.57), (47.0, -7.7)),
    123: ((42.55, 4.92), (42.55, -0.6)),
}
# Nestes painéis, parte do apoio geométrico vem da vegetação ou de uma única aresta.
SKIP = {10, 14, 22, 25, 36, 47}


def delivery(path):
    from plyfile import PlyData

    # Para este PLY verificaram-se 48 combinações de ordem e sinal dos eixos e nove escalas.
    if digest(path) != "d3866689264b251ce21aa791e20f8d0f226d2edec44d14853d17d1f852b35f41":
        raise ValueError("Revalidate the new PLY against the registered world")
    raw = PlyData.read(path)["vertex"].data
    xyz = np.column_stack([raw[k] for k in "xyz"]) @ OPTICAL_TO_FLU.astype("f").T
    if len(xyz) != 9_817_805 or not np.isfinite(xyz).all():
        raise ValueError("Unexpected dense cloud")
    return xyz


def keep_components(mask, minimum):
    n, labels, stat, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    keep = np.zeros(n, bool)
    # O rótulo zero representa o fundo e fica sempre excluído, independentemente da área.
    keep[1:] = stat[1:, cv2.CC_STAT_AREA] >= minimum
    return keep[labels]


def support_grid(count, step=STEP):
    """Admit a spread of occupied cells. Bridge only short internal gaps."""
    n = max(1, round(0.16 / step))
    box = (2 * n + 1,) * 2
    # Cada célula contribui com um máximo de três pontos. Ao exigir pelo menos cinco células ocupadas,
    # evitamos que muitas medições no mesmo sítio sejam suficientes para aceitar uma parede.
    mass = cv2.boxFilter(np.minimum(count, 3).astype("f"), -1, box, normalize=False, borderType=0)
    occupied = cv2.boxFilter((count > 0).astype("f"), -1, box, normalize=False, borderType=0)
    observed = (mass >= 9) & (occupied >= 5)
    observed = keep_components(observed, round(0.15 / step**2))
    if not observed.any():
        return observed, observed
    # Guardamos observed antes de fechar as falhas para distinguir as zonas medidas das preenchidas.
    close = 2 * round(0.54 / step) + 1
    filled = cv2.morphologyEx(
        observed.astype("u1"),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # A transformada de distância vem em células. O produto pelo passo dá a distância em metros.
    possible = (filled > 0) | (distance_transform_edt(~observed) * step <= 0.105)
    return observed, keep_components(possible, round(0.46 / step**2))


def surface(points, ends, floor, key, step=STEP):
    a, b = ends
    length = np.linalg.norm(b - a)
    # No plano horizontal, u segue a parede e v é perpendicular a ela. Cada ponto fica descrito
    # pela posição x ao longo da parede, pelo afastamento com sinal d e pela cota z.
    u = (b - a) / length
    v = np.array([-u[1], u[0]])
    delta = points[:, :2] - a
    x, d = delta @ u, delta @ v
    z = points[:, 2]

    def base(s):
        # Interpolamos as cotas do chão nos extremos para acompanhar o declive da rua.
        return np.interp(s, [0, length], floor)

    # A margem inferior de 37 cm reduz a influência dos pontos da estrada na estimativa da fachada.
    pad = 0.65 if key >= 100 else 1.12
    valid = (x >= -pad) & (x <= length + pad) & (abs(d) < 0.32) & (z > base(x) + 0.37) & (z < base(x) + 12)
    if valid.sum() < 120:
        return
    x, z, d = x[valid], z[valid], d[valid]
    x0, z0 = -pad - 0.8, min(floor) - 0.8
    width, height = np.ceil([(length - 2 * x0) / step, 15 / step]).astype(int)
    i, j = ((x - x0) / step).astype(int), ((z - z0) / step).astype(int)
    ok = (j >= 0) & (j < height)
    # O índice linear permite contar os pontos por célula na grelha vertical (z, x).
    loc = j[ok] * width + i[ok]
    size = width * height
    count = np.bincount(loc, minlength=size).reshape(height, width)
    observed, mask = support_grid(count, step)
    if not mask.any():
        return
    # Limitamos tanto o afastamento de cada ponto como o peso de células com muitas medições.
    offset = np.bincount(loc, weights=np.clip(d[ok], -0.22, 0.22), minlength=size).reshape(count.shape)
    weight = np.minimum(count, 4).astype("f")

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 0.21 / step)

    # Filtrar também os pesos evita que as células vazias puxem a profundidade média para zero.
    depth = blur(offset / np.maximum(count, 1) * weight) / np.maximum(blur(weight), 0.001)
    xx = x0 + step * (np.arange(width) + 0.5)
    zz = z0 + step * (np.arange(height) + 0.5)
    # O fecho horizontal e o vertical ligam troços próximos da mesma parede.
    # As células recuperadas ainda têm de passar no teste fotográfico.
    for kernel in ((1, 21), (17, 1)):
        mask |= (
            cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_CLOSE, np.ones(kernel, "u1"), borderType=0, borderValue=0) > 0
        )
    # Se a primeira célula da coluna ficar perto do chão, prolongamos a parede até à base.
    # Admitimos uma zona oculta maior sob uma parede alta, por exemplo na base de uma montra.
    first = mask.argmax(0)
    limit = np.where(mask.sum(0) * step > 1.3, 1.9, 0.75)
    skirt = (zz[first] - base(xx) < limit) & mask.any(0)
    mask |= skirt[None, :] & (zz[:, None] <= zz[first]) & (zz[:, None] > base(xx))
    # Esquina visível nas imagens 80461 e 80551 da câmara frontal e 80677 e 80713 do pilar direito.
    # Acima do muro baixo do jardim há um sinal de trânsito. A zona alta de cor salmão
    # pertence à fachada recuada, atrás do muro. O corte impede que fiquem no mesmo plano.
    if key == 101:
        mask &= (zz[:, None] < -0.07) & (xx >= 0) & (xx <= length)
    elif key == 6:
        mask &= xx >= -0.04
    elif key == 102:
        inside = (x > 0) & (x < length)
        eave = z[inside & (z > 4.18) & (z < 4.8)]
        if len(eave) < 10 or (inside & (z < 0)).sum() < 30:
            return
        # A mediana dos pontos do beiral limita a altura da fachada. O interior é uma estimativa
        # sujeita à votação das fotografias. O campo direct conserva a informação da grelha original.
        mask = (xx >= 0) & (xx <= length) & (zz[:, None] > base(xx)) & (zz[:, None] <= np.median(eave))
    if not mask.any():
        return
    j, i = np.nonzero(mask)
    # Nas zonas preenchidas damos menos peso ao relevo medido e ficamos mais perto do plano de referência.
    disp = depth[j, i] * np.where(observed[j, i], 0.85, 0.40)
    xyz = np.column_stack((a + xx[i, None] * u + disp[:, None] * v, zz[j]))
    # A ordem dos eixos é horizontal, vertical e normal. O produto vetorial de u por +Z dá −v.
    normal = np.r_[-v, 0.0]
    rotation = Rotation.from_matrix(np.column_stack((np.r_[u, 0.0], [0, 0, 1], normal)))
    return {
        "xyz": xyz.astype("f"),
        "normal": np.tile(normal, (len(i), 1)).astype("f"),
        "quat": np.tile(rotation.as_quat()[[3, 0, 1, 2]], (len(i), 1)).astype("f"),
        "panel": np.full(len(i), key, "i4"),
        "direct": observed[j, i],
        "cell": np.column_stack([j, i]).astype("i4"),
    }


def axes():
    for name, p, uv, _, _ in panels(BASE / "full/buildings.glb"):
        key = int(name.split("-")[-1])
        if key in SKIP:
            continue
        # Nos painéis existentes, os extremos da coordenada U da textura definem o segmento em planta.
        ends = p[[uv[:, 0].argmin(), uv[:, 0].argmax()], :2].astype(float)
        yield key, ends
    for key, ends in RETURNS.items():
        yield key, np.array(ends)


def propose(path):

    STREET.mkdir(exist_ok=True, parents=True)
    xyz = delivery(path)
    views = read(MAP / "views.json")
    centers = np.array([row["T_world_cam"] for row in views if row["camera"] == "front"])[:, :3, 3]
    # Amostramos a trajetória de 10 em 10 cm ou menos para limitar o erro de distância a 5 cm.
    path_samples = [
        np.linspace(a, b, 1 + max(1, int(np.ceil(np.linalg.norm(b - a) / 0.1))))
        for a, b in zip(centers[:-1, :2], centers[1:, :2], strict=True)
    ]
    traj = cKDTree(np.concatenate(path_samples))
    old = np.load(MAP / "fine.npz")
    road = old["xyz"][old["kind"] == 0]
    ground = cKDTree(road[:, :2])
    wall = old["xyz"][old["kind"] == 1]
    near = cKDTree(wall)
    tree = cKDTree(xyz[:, :2], leafsize=64)
    panels_out = []
    for key, ends in axes():
        radius = np.linalg.norm(ends[1] - ends[0]) / 2 + 1.6
        ids = tree.query_ball_point(ends.mean(0), radius, return_sorted=False)
        # Em cada extremo usamos a mediana das 15 cotas de estrada mais próximas em planta.
        _, idx = ground.query(ends, k=15)
        floor = np.median(road[idx, 2], axis=1)
        result = surface(xyz[ids], ends, floor, key)
        if result is None:
            continue
        pos = result["xyz"]
        # Testamos a distância às paredes existentes tanto no plano nominal como na posição corrigida.
        # Perto da junta com um painel original, reduzimos gradualmente o relevo medido para evitar
        # um rebordo azulado. A distância à trajetória é medida em planta, qualquer que seja a altura.
        n = result["normal"]
        signed = ((pos[:, :2] - ends[0]) * n[:, :2]).sum(1)
        nominal = pos - signed[:, None] * n
        gap = near.query(nominal, distance_upper_bound=0.35, workers=2)[0]
        if key < 100:
            pos[:] = nominal + (pos - nominal) * np.clip((gap[:, None] - 0.055) / 0.28, 0, 1)
        ok = (gap > 0.052) & (near.query(pos, distance_upper_bound=0.07, workers=2)[0] > 0.05)
        ok &= traj.query(pos[:, :2])[0] > 1.85
        if ok.sum() > 25:
            panels_out.append(subset(result, ok))
    out = concat(panels_out)
    pts = out["xyz"]
    # Quando dois painéis se sobrepõem, damos prioridade ao que entrou primeiro na lista.
    pairs = cKDTree(pts).query_pairs(0.11, output_type="ndarray")
    pairs = pairs[out["panel"][pairs[:, 0]] != out["panel"][pairs[:, 1]]]
    reject = swept(pts)
    reject[pairs[:, 1]] = True
    out = subset(out, ~reject)
    np.savez_compressed(STREET / "proposal.npz", **out)


def supported_region(cell, repeat, quality, direct):
    """Connect reliable photographic patches without propagating a colour across a gap."""
    loc = tuple(cell.T)
    seen = np.zeros(cell.max(axis=0) + 1, "u1")
    seen[loc] = repeat & (quality >= 3)
    neighbours = cv2.boxFilter(seen.astype("f"), -1, (7, 7), normalize=False, borderType=0)
    # Uma só fotografia de boa qualidade basta se houver apoio geométrico direto e consenso nas redondezas.
    accept = (seen[loc] > 0) | (direct & (quality > 5) & (neighbours[loc] >= 6))
    mask = np.zeros_like(seen)
    mask[loc] = accept
    # A abertura elimina ligações estreitas. No fim, cada célula conserva apenas os seus próprios votos.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    connected = keep_components(mask, round(0.23 / STEP**2))
    return connected[loc] & accept


def voted_patches():
    path = STREET / "proposal.npz"
    src = dict(np.load(path))
    v = dict(np.load(STREET / "votes.npz"))
    # Os votos seguem a ordem dos pontos da proposta. Uma alteração dessa ordem invalidaria as cores.
    if digest(path) != str(v["sha256"]):
        raise ValueError("Stale colours")
    return src, v


def select():
    src, v = voted_patches()
    keep = np.zeros(len(src["xyz"]), bool)
    stats = {}
    # Cada fachada tem a sua grelha local. As mesmas coordenadas de célula podem ocorrer em vários painéis.
    for key in np.unique(src["panel"]):
        ii = src["panel"] == key
        keep[ii] = supported_region(src["cell"][ii], v["repeat"][ii], v["quality"][ii], src["direct"][ii])
        stats[str(key)] = int(keep[ii].sum())
    if not keep.any() or (v["source"][keep] < 0).any():
        raise ValueError("No matching image evidence")
    info = {
        "proposed": len(keep),
        "selected": int(keep.sum()),
        "multi_time": int((keep & v["repeat"]).sum()),
        "direct": int((keep & src["direct"]).sum()),
        "by_panel": stats,
    }
    # source é o índice na lista de treino, já sem as vistas reservadas para avaliação.
    rows = [r for r in read(MAP / "views.json") if r["split"] == "train"]
    camera = np.array([r["camera"] for r in rows])[v["source"][keep]]
    info["best_image_by_camera"] = {str(c): int((camera == c).sum()) for c in np.unique(camera)}
    save_json(STREET / "selected.json", info)
    np.save(STREET / "indices.npy", np.flatnonzero(keep))


def selected():
    indices = np.load(STREET / "indices.npy")
    p, votes = voted_patches()
    return {"xyz": p["xyz"][indices], "quat": p["quat"][indices], "rgb": votes["rgb"][indices]}


def regularized_model():
    with np.load(MAP / "final/trained.npz") as fit:
        # A regularização altera apenas a cor. A geometria e a opacidade vêm do treino.
        return {key: np.load(MAP / "regularized-rgb.npy") if key == "rgb" else fit[key] for key in fit.files}


def assemble():
    meta = read(MAP / "fine.json")
    model = regularized_model()
    with np.load(MAP / "anchored.npz") as points:
        if len(model["means"]) != meta["count"] + len(points["xyz"]):
            raise ValueError("Surface and detail counts disagree")
    # Na cena final a estrada é uma malha com textura. Guardamos as fachadas, os detalhes e as extensões.
    walls = subset(model, slice(meta["road"], None))
    src = selected()
    rgb = np.load(STREET / "colors.npy")
    n = len(rgb)
    if rgb.shape != src["rgb"].shape:
        raise ValueError("Colour population changed")
    patch = {
        "means": src["xyz"],
        "quats_wxyz": src["quat"],
        "opacities": np.full(n, PATCH_OPACITY, "f"),
        "scales_m": np.tile(np.array(PATCH_SCALE, "f"), (n, 1)),
        "rgb": rgb,
    }
    np.savez_compressed(STREET / "full-complete.npz", **concat([walls, patch]))


def main(step, cloud):
    cv2.setNumThreads(1)
    if step == "seeds":
        coarse, wall = build()
        cv2.setNumThreads(2)
        anchor(refine(residual(coarse)), wall)
    elif step == "propose":
        propose(cloud or SOURCE / "person1_input/densificada/oeiras_densa_geometrica.ply")
    elif step == "select":
        select()
    elif step == "assemble":
        assemble()
