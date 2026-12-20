"""Road geometry and photographic texture for the Oeiras route.

The module combines the vehicle trajectory, local road planes, earlier height
estimates and registered 3D points in a grid that follows the street. It records
where the point cloud supports the surface and where the road has been extended by
inference. An initial texture from the front and pillar cameras supplies colour
for Gaussian initialisation.

The final pass smooths the road elevation subject to vehicle contact checks. It
projects photographs from five cameras onto the revised mesh, rejects masked or
occluded samples and balances colour across views. The texture completion mask
records inferred appearance separately from geometric support. The viewer displays
the road as an independent textured mesh.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from shared.cameras import camera, plane
from reconstruction.export import road_glb
from reconstruction.surfaces import grids
from shared.utils import (
    BASE,
    MASKS,
    ROOT,
    SCENE,
    SOURCE,
    STUDY,
    binary,
    digest,
    frames_at,
    read,
    save_image,
    save_json,
    survey_frames,
    videos,
)

SCALE = 8  # road cells per metre
PIX = 6  # texels across a cell
PPM = PIX * SCALE
ROAD_CAMERAS = ("front", "left_repeater", "right_repeater", "left_pillar", "right_pillar")


# A malha tem oito células por metro. Cada célula ocupa 6 × 6 texels na textura,
# ou seja, uma marca de um metro cobre 48 texels em cada direção.
def dense_path(path):
    # A distância acumulada em planta permite amostrar a curva de 2 em 2 cm,
    # mesmo quando o carro abranda e as poses ficam mais próximas no tempo.
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    if len(path) < 3 or np.any(np.diff(s) <= 0):
        raise ValueError("Percurso insuficiente ou repetido")
    t = np.linspace(0, s[-1], 1 + int(np.ceil(s[-1] / 0.02)))
    return np.column_stack([np.interp(t, s, c) for c in path.T])


def large(cells):
    return cv2.resize(cells.astype(np.uint8), None, fx=PIX, fy=PIX, interpolation=cv2.INTER_NEAREST) > 0


def original(origin, shape):
    """Keep alpha clipping and missing index cells distinct. Never resample transparent RGB."""
    h, w = shape
    # Uma célula liga quatro vértices. É por isso que a grelha de cotas tem mais uma
    # linha e uma coluna do que a grelha que indica onde existem faces.
    grid = np.full((h + 1, w + 1), np.nan, np.float32)
    cells = np.zeros(shape, bool)
    photo = np.zeros((h * PIX, w * PIX, 3), np.uint8)
    source = np.zeros(photo.shape[:2], np.uint8)
    baseline = np.zeros_like(cells)
    for _, (g, tex, face) in grids(SCENE / "full/street.glb", "road-"):
        a, b = face.shape
        xy = np.stack(np.meshgrid(np.arange(b + 1), np.arange(a + 1)), 2)
        np.testing.assert_allclose(g[:, :, :2], g[0, 0, :2] + xy / SCALE, atol=1e-5)
        x, y = np.rint((g[0, 0, :2] - origin) * SCALE).astype(int)
        if x < 0 or y < 0 or x + b > w or y + a > h:
            continue
        grid[y : y + a + 1, x : x + b + 1] = g[:, :, 2]
        cells[y : y + a, x : x + b] |= face
        baseline[y : y + a, x : x + b] = face
        section = np.s_[y * PIX : (y + a) * PIX, x * PIX : (x + b) * PIX]
        alpha = tex[:, :, 3]
        # Uma face pode existir sem ter fotografia válida. Nas margens, a redução da
        # textura mistura transparência e cor. Só conservamos amostras quase opacas.
        size = (b * PIX, a * PIX)
        valid = large(face) & (cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 248)
        rgb = cv2.resize(tex[:, :, :3], size, interpolation=cv2.INTER_AREA)
        photo[section][valid] = rgb[valid]
        source[section][valid] = 2
    return grid, cells, photo, source, baseline


def model(tl):
    origin = np.array([-60.0, -12.0])
    shape = (62 * SCALE, 200 * SCALE)
    z, cells, rgb, source, baseline = original(origin, shape)
    path = np.array([[*np.reshape(i["T_we"], (4, 4))[:2, 3], i["ground"]] for i in tl["frames"]])
    chase = np.array(tl["native"]["shortChase"])[:-1, 1:]
    # A câmara de seguimento começa 22 m antes do levantamento. Prolongamos o piso
    # apenas 4 m para trás e tratamos essa zona como uma estimativa.
    chase = path[:1] + (chase - path[:1]) * 4 / 22
    line = dense_path(np.vstack((chase, path)))
    drive = dense_path(path)
    y, x = np.indices(z.shape)
    xy = origin + np.stack((x, y), axis=-1) / SCALE
    q = xy[:-1, :-1] + 0.5 / SCALE
    distance = cKDTree(line[:, :2]).query(q, distance_upper_bound=9.0)[0]
    driven = cKDTree(drive[:, :2]).query(q, distance_upper_bound=9.0)[0]
    # Conservamos os passeios existentes e fechamos pequenas falhas junto à trajetória.
    # A distância à linha limita a extensão da superfície nas ruas laterais.
    visible = cells | (distance < 4.2)
    visible = cv2.morphologyEx(
        visible.astype("uint8"), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    ).astype(bool)
    _, components = cv2.connectedComponents(visible.astype("uint8"), connectivity=4)
    # Escolhemos a componente ligada à zona percorrida para excluir ilhas soltas.
    visible = components == components.flat[driven.argmin()]
    # Para cada vértice sem cota avaliamos os três planos locais mais próximos nesse XY.
    # Ponderar as alturas pela distância evita um degrau na passagem de um plano para outro.
    planes = np.array([plane(i) for i in tl["frames"]])
    d, j = cKDTree(path[:, :2]).query(xy, k=3)
    weights = 1 / (0.4 + d * d) ** 1.5
    support = np.sum(planes[j][..., :2] * xy[:, :, None, :], axis=-1) + planes[j][..., 2]
    pred = (weights * support).sum(-1) / weights.sum(-1)
    z = np.where(np.isfinite(z), z, pred)
    cloud = np.load("results/phase4b/native.npz")["xyz"]
    keep = np.load("results/phase4b/full/filter.npz")["keep"]
    # Os pontos reservados para avaliação ficam de fora da construção da estrada.
    keep[np.load("results/phase4d/reserved.npy")] = False
    cloud = cloud[keep]
    x, y = np.rint((cloud[:, :2] - origin) * SCALE).astype(int).T
    ids = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
    cloud = cloud[ids]
    dz = cloud[:, 2] - z[y[ids], x[ids]]
    # Para contar como apoio, o ponto tem de estar até 12 cm acima ou abaixo da cota prevista
    # e a menos de 45 cm do centro da célula em planta.
    near = cKDTree(cloud[np.abs(dz) <= 0.12, :2]).query(q, distance_upper_bound=0.45)[0]
    direct = visible & np.isfinite(near)
    # evidence descreve a geometria (0 fora, 1 inferida, 2 com apoio da nuvem).
    # source regista a origem da cor. Um chão com apoio 3D pode continuar sem fotografia.
    evidence = visible.astype(np.uint8) + direct.astype(np.uint8)
    grid = np.dstack((xy, z))
    return grid, evidence, rgb, source, baseline, distance, driven, cloud[dz > 0.25], path


def prior(grid, rgb, source, evidence):
    """Sample the registered photographic atlas only where heights agree."""
    base = SCENE / "full/road"
    mesh = read(base / "mesh.json")
    origin = np.array(mesh["origin"])
    size = np.array(mesh["size"])
    np.testing.assert_allclose(origin + np.asarray(mesh["uv"]) * size, np.asarray(mesh["xyz"])[:, :2], atol=2e-6)
    atlas = cv2.imread(str(base / "atlas.png"), -1)
    heights = cv2.imread(str(base / "height.png"), -1)
    x, y = np.nonzero((source == 0) & large(evidence))[::-1]
    xy = grid[0, 0, :2] + (np.column_stack((x, y)) + 0.5) / PPM
    p = np.floor((xy - origin) / mesh["texel_m"]).astype(int)
    less = (p >= 0).all(1) & (p < atlas.shape[1::-1]).all(1)
    x, y = x[less], y[less]
    u, v = p[less].T
    # A imagem de alturas guarda os milímetros nos canais R e G, com desvio de 20 m.
    # O canal B indica onde há dados. O OpenCV devolve os três canais pela ordem BGR.
    b, g, r = heights[v, u].astype(float).T
    dz = (r * 256 + g) * 0.001 - 20 - grid[y // PIX, x // PIX, 2]
    ok = (b > 0) & (np.abs(dz) < 0.12) & (atlas[v, u, 3] > 127)
    rgb[y[ok], x[ok]] = atlas[v[ok], u[ok], :3]
    source[y[ok], x[ok]] = 3


# Visibilidade do piso nas fotografias originais
def vehicle_buffer(mask, detections):
    """Exclude the space under a moving bumper, even between wheel silhouettes."""
    guard = mask.copy()
    for det in detections:
        if det["label"] not in ("car", "truck", "bus", "motorcycle", "van"):
            continue
        x1, y1, x2, y2 = det["xyxy"]
        w, h = x2 - x1, y2 - y1
        # Entre as rodas pode ver-se asfalto na sombra do carro. Alargamos a exclusão
        # só nesta cópia local para evitar que essa sombra fique gravada na estrada.
        cv2.rectangle(guard, (int(x1 - 0.07 * w), int(y2 - 0.22 * h)), (int(x2 + 0.07 * w), int(y2 + 0.19 * h)), 0, -1)
    return guard


def depth_buffer(cam, T, cloud):
    """Conservative nearest occluder per 12 pixel neighbourhood."""
    xyz = (cloud - T[:3, 3]) @ T[:3, :3]
    xyz = xyz[xyz[:, 2] > 0.5]
    H, W = np.array(cam.size[::-1]) // 12 + 1
    z = np.full((H, W), np.inf, np.float32)
    if len(xyz):
        x, y = np.floor(cam.project(xyz, raw=True) / 12).astype(int).T
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        # Vários obstáculos podem cair no mesmo bloco de 12 × 12 píxeis. Guardamos
        # a menor profundidade e alargamos a sua influência aos blocos vizinhos.
        np.minimum.at(z, (y[ok], x[ok]), xyz[ok, 2])
    return cv2.erode(z, np.ones((3, 3), np.uint8))


def triangle_weights(u, v):
    """Weights at offsets (u,v) in a road cell split along u + v = 1."""
    return (np.maximum(0, 1 - u - v), np.maximum(0, u + v - 1), np.minimum(u, 1 - v), np.minimum(v, 1 - u))


def observation(cam, T, grid, idx, cloud, image, mask, front):
    # Primeiro descartamos células fora do campo útil da câmara. Só nas restantes
    # calculamos os 36 centros de texel sobre os dois triângulos da malha final.
    v, u = idx
    if not len(u):
        return
    local = (grid[v, u] - T[:3, 3]) @ T[:3, :3]
    x, y, z = local.T
    ok = (
        (z > 3) & (z < 15) & (np.abs(x) < 0.53 * z + 0.18) & (y > 0) & (y < 0.35 * z + 0.18)
        if front
        else (z > 0.8) & (np.abs(x) < z * 2) & (y > 0)
    )
    v, u = v[ok], u[ok]
    if not len(u):
        return
    i, j = np.indices((PIX, PIX)).reshape(2, -1)
    row = (v[:, None] * PIX + i).ravel()
    col = (u[:, None] * PIX + j).ravel()
    a, b, c, d = triangle_weights((j + 0.5) / PIX, (i + 0.5) / PIX)
    z = grid[:, :, 2]
    h = z[v, u, None] * a + z[v + 1, u + 1, None] * b + z[v, u + 1, None] * c + z[v + 1, u, None] * d
    xyz = np.column_stack(((col + 0.5) / PPM + grid[0, 0, 0], (row + 0.5) / PPM + grid[0, 0, 1], h.ravel()))
    local = (xyz - T[:3, 3]) @ T[:3, :3]
    # A máscara e a fotografia estão na grelha original do sensor. A projeção tem
    # de incluir a distorção da lente para que a consulta nas duas imagens coincida.
    uv = cam.project(local, raw=True)
    W, H = cam.size
    margin = np.minimum(uv, np.array([W, H]) - uv)
    ids = np.flatnonzero((margin[:, 0] > 0.05 * W) & (margin[:, 1] > 0.032 * H))
    if not len(ids):
        return
    depth = depth_buffer(cam, T, cloud)
    x, y = np.rint(uv[ids]).astype(int).T
    # Uma superfície claramente à frente do piso tapa a observação. A margem de 25 cm
    # acomoda a resolução do mapa de profundidade e a dispersão da nuvem.
    ok = (local[ids, 2] < depth[y // 12, x // 12] + 0.25) & (mask[y, x] == 255)
    ids = ids[ok]
    if not len(ids):
        return
    # Para a mesma distância, uma focal maior dá mais píxeis por metro. Penalizamos
    # os extremos da imagem e as observações distantes, onde um erro de um píxel pesa mais.
    score = cam.K[0, 0] * np.clip(margin[ids].min(1) / (0.11 * H), 0.1, 1) / np.sum(local[ids] ** 2, axis=1)
    # A máscara já foi erodida antes da amostragem, afastando a cor das silhuetas.
    color = image[y[ok], x[ok]]
    return row[ids], col[ids], color, score


def observations(meta, grid, evidence, distance, cloud, *, final):
    """Project the same validated raw pixels before and after the grade correction."""
    near = distance < 4.2
    if not final:
        near |= evidence == 2  # retain surveyed pavement on the initial pass
    y, x = np.nonzero((evidence > 0) & near)
    surface = cKDTree(grid[y, x, :2])
    obstacles = cKDTree(cloud[:, :2])
    cameras = ROAD_CAMERAS if final else ("front", "left_pillar", "right_pillar")
    for code, name in enumerate(cameras, 4):
        video = videos(SOURCE)[name]
        decoded = read(ROOT / "input" / f"{name}-decode.json")
        if digest(video) != decoded["sha256"]:
            raise ValueError(f"Unexpected video for {name}")
        cam = camera(meta["cameras"][name])
        front = name == "front"
        radius = 16 if front else (7 if final else 6)
        erosion = (18 if front else 8) if final else 6
        kernel = np.ones((2 * erosion + 1,) * 2, "u1")
        # Só projetamos fotografias com pose-chave. Uma pose interpolada pode deslocar
        # a mesma marca longitudinal quando se misturam imagens consecutivas.
        records = {f["seq"]: (f, rec) for f, rec in survey_frames(meta, name, decoded) if f["pose_confidence"] == "key"}
        for f, image in frames_at(video, [row for row, _ in records.values()]):
            T = np.asarray(f["T_world_cam"])
            center = T[:2, 3]
            q = np.asarray(surface.query_ball_point(center, radius), int)
            if not len(q):
                continue
            scene = cloud[obstacles.query_ball_point(center, radius + 1)]
            rec = records[f["seq"]][1]
            mask = cv2.erode(binary(MASKS / name / rec["valid"], cam.size), kernel)
            if final:
                # Evitamos o topo da imagem, onde a estrada é vista quase de raspão.
                mask[: int(cam.size[1] * 0.39)] = 0
                mask = vehicle_buffer(mask, rec["detections"])
                # Este quarto canal guarda a distância à exclusão mais próxima. Serve de peso
                # ao misturar fotografias e não representa a transparência do piso.
                confidence = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
                weight = np.minimum(255, confidence * (3 if front else 7)).astype("u1")
                image = np.dstack((image, weight))
            obs = observation(cam, T, grid, (y[q], x[q]), scene, image, mask, front)
            if obs is not None:
                yield code, name, f["seq"], *obs


def initial_texture(samples, grid, evidence, distance, rgb, source, baseline, world):
    """Preserve the exact photographic road used in the Gaussian initialization."""
    prior(grid, rgb, source, evidence)
    weight = np.zeros_like(source, np.float32)
    # Na primeira passagem, cada texel fica associado à fotografia com melhor pontuação.
    # Guardamos o SEI para se poder localizar essa fotografia no vídeo.
    sequence = np.zeros_like(source, np.int32)
    for code, name, seq, row, col, colour, score in samples:
        front = name == "front"
        # A frontal vê melhor as marcas no centro da faixa. As câmaras laterais
        # contribuem progressivamente à medida que nos aproximamos dos passeios.
        d = distance[row // PIX, col // PIX]
        if not front:
            score *= np.clip((d - 1.6) / 1.2, 0, 0.92)
        else:
            score *= np.clip((4.8 - d) / 1.6, 0, 1)
        use = score > weight[row, col]
        ii = (row[use], col[use])
        # Usamos a mediana do asfalto para atenuar a dominante de cor do vidro.
        # Os limites de ganho protegem as sombras e a tinta clara das passadeiras.
        road = colour[(d < 2.6) if front else ((d > 2.0) & (d < 3.8))]
        if len(road) > 300:
            tone = np.median(road[::5], axis=0)
            target = np.array([100.0, 96.0, 92.0]) * (0.75 + 0.25 * tone.mean() / 96)
            gain = np.clip(target / np.maximum(tone, 1.0), 0.78, 1.28)
            colour = np.clip(colour[use] * gain, 0, 255).astype("uint8")
        else:
            colour = colour[use]
        rgb[ii] = colour
        weight[ii] = score[use]
        source[ii] = code
        sequence[ii] = seq
    dst = BASE / "full"
    valid = large(evidence)
    source[~valid] = 0
    source[valid & (source == 0)] = 1
    # Nos extremos sem apoio 3D, a textura antiga pode trazer parte de uma fachada
    # para o chão. Nesses casos usamos o material neutro.
    suspect = large((evidence == 1) & (distance > 4.2)) & (source == 2)
    source[suspect] = 1
    # Cortamos extensões laterais pouco fotografadas, preservando a faixa central,
    # a malha original e as células com apoio da nuvem.
    fraction = cv2.resize((source >= 2).astype("f"), evidence.shape[::-1], interpolation=cv2.INTER_AREA)
    trim = (distance > 2.45) & ~baseline & (evidence == 1) & (fraction < 0.25)
    evidence[trim] = 0
    valid = large(evidence)
    source[~valid] = 0
    sequence[~valid] = 0
    # A cor de fundo também entra nos níveis reduzidos da textura. Um fundo preto
    # criaria uma orla escura junto às margens, mesmo fora das faces desenhadas.
    rgb[source <= 1] = [96, 92, 88]
    save_image(dst / "road-source.png", source)
    save_image(dst / "road-height-support.png", evidence)
    save_image(dst / "road-texture.png", rgb)
    np.savez_compressed(dst / "road-frames.npz", sequence=sequence)
    save_json(dst / "road.json", {"world": world})
    road_glb(grid, evidence > 0, rgb, dst / "road.glb", "P1 ground fit with explicit inferred apron. See road.json.")


# Correção do perfil longitudinal e verificação do contacto dos veículos
def ramp(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def smooth(z, valid, driven):
    """Suppress sub-metre ripples, preserving linear inclines and the outside apron."""

    # O vértice pertence a quatro células. Basta faltar uma delas para o considerarmos
    # na fronteira. O peso diminui tanto junto ao limite como fora da faixa de rodagem.
    cells = np.pad(np.where(valid, driven, np.inf), 1, constant_values=np.inf)
    d = np.maximum.reduce([cells[y : y + z.shape[0], x : x + z.shape[1]] for x in (0, 1) for y in (0, 1)])
    room = cv2.distanceTransform(np.isfinite(d).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    weight = ramp((3.0 - d) / 1.4) * ramp((room / SCALE - 1.0) / 0.5)
    # Um filtro simétrico mantém a inclinação de uma rampa linear. A tangente hiperbólica
    # limita a alteração de cota a 5,5 cm, mesmo junto de uma irregularidade acentuada.
    local = cv2.GaussianBlur(z, (2 * SCALE + 1,) * 2, 0.45 * SCALE)
    return z + weight * 0.055 * np.tanh((local - z) / 0.055)


def height(z, valid, uv):
    """Height on the same pair of triangles used by the road GLB and texture projector."""
    h, w = valid.shape
    x, y = uv.T
    i, j = np.floor(x).astype(int).clip(0, w - 1), np.floor(y).astype(int).clip(0, h - 1)
    a, b, c, d = triangle_weights(x - i, y - j)
    value = z[j, i] * a + z[j + 1, i + 1] * b
    value += z[j, i + 1] * c + z[j + 1, i] * d
    # O recorte dos índices permite consultar as matrizes em segurança. Uma posição
    # fora da malha continua sem altura conhecida, por isso devolvemos NaN.
    return np.where((x >= 0) & (x < w) & (y >= 0) & (y < h) & valid[j, i], value, np.nan)


def corners(centres, yaws, sizes):
    """Probe four corners of an 80 percent footprint."""
    yaw = np.asarray(yaws)[:, None]
    c, s = np.cos(yaw), np.sin(yaw)
    offsets = np.array([[-0.4, -0.4], [-0.4, 0.4], [0.4, -0.4], [0.4, 0.4]])
    x, y = (np.asarray(sizes)[:, None, :2] * offsets).transpose(2, 0, 1)
    delta = np.stack((c * x - s * y, s * x + c * y, np.zeros_like(x)), axis=-1)
    return (np.asarray(centres)[:, None, :] + delta).reshape(-1, 3)


def sample_objects(*, ground=False):
    """Read the fixed traffic and Juniper for the road guard and Gaussian exclusion."""
    timeline = read(SCENE / "full" / "timeline.json")
    tracks = read(SCENE / "full" / "semantic.json")["tracks"]
    centers, yaws, sizes, labels, times = [], [], [], [], []
    for track in tracks:
        if track["motion"] not in ("moving", "stationary"):
            continue
        for row in track["positions"]:
            center = row[1:4]
            heading = row[4] if len(row) == 5 else track["yaw_rad"]
            centers.append(center)
            yaws.append(heading)
            sizes.append(track["dimensions_m"])
            labels.append(track["id"])
            times.append(row[0])
    count = len(centers)
    # No visualizador, o centro do Juniper fica 80 cm atrás da origem da trajetória.
    # Num declive também temos de corrigir a cota correspondente a esse recuo.
    for frame in timeline["frames"]:
        T = np.asarray(frame["T_we"]).reshape(4, 4)
        yaw = np.arctan2(T[1, 0], T[0, 0])
        center = np.r_[T[:2, 3], frame["ground"]]
        # Para testar o piso usamos a direção medida. A exclusão das Gaussianas usa
        # o ângulo de orientação que acompanha as posições dos veículos.
        forward = T[:2, 0] / np.linalg.norm(T[:2, 0]) if ground else np.array([np.cos(yaw), np.sin(yaw)])
        center[:2] -= 0.8 * forward
        center[2] -= 0.8 * frame["slope"][0]
        centers.append(center.tolist())
        yaws.append(yaw)
        sizes.append([4.794, 1.92, 1.62])
        labels.append("Juniper")
        times.append(frame["t"])
    return (np.asarray(centers), np.asarray(yaws), np.asarray(sizes), labels, times, count)


def anchors(path):
    """Probe the measured trajectory and the frozen model positions and footprints."""
    centers, yaws, sizes, *_ = sample_objects(ground=True)
    return np.vstack((path, centers, corners(centers, yaws, sizes)))


def guard(grid, z, valid, points):
    """Keep the original lattice near newly excessive clearance or penetration.

    Vehicle estimates only veto smoothing. Their heights never set the ground.
    """
    old = grid[:, :, 2]
    uv = (points[:, :2] - grid[0, 0, :2]) * SCALE
    before = height(old, valid, uv) - points[:, 2]
    proposed = height(z, valid, uv) - points[:, 2]
    # Interessa saber se a suavização criou uma nova folga ou penetração superior
    # a 20 cm. Um erro já existente no modelo do veículo não deve deformar a estrada.
    crossing = (abs(before) <= 0.20) & (abs(proposed) > 0.20)
    if crossing.any():
        # O raio de 20 cm abrange os quatro vértices de uma célula de 12,5 cm.
        # Recuperamos aí a altura inicial e atenuamos a correção até aos 95 cm.
        dist = cKDTree(points[crossing, :2]).query(grid[:, :, :2], distance_upper_bound=0.95)[0]
        z = old + ramp((dist - 0.20) / 0.75) * (z - old)
    actual = height(z, valid, uv) - points[:, 2]
    if ((abs(before) <= 0.20) & (abs(actual) > 0.20)).any():
        raise ValueError("A new 20 cm contact threshold crossing remains")
    return z, int(crossing.sum())


# Composição da textura sobre a malha já corrigida
def collect(samples, distance):
    views = []
    width = distance.shape[1] * PIX
    for _, name, seq, row, col, sample, score in samples:
        idx = (row * width + col).astype("i4")
        rgb = sample[:, :3]
        quality = (score * np.maximum(0.06, sample[:, 3] / 255.0)).astype("f")
        d = distance[row // PIX, col // PIX]
        if name == "front":
            factor = np.clip((4.25 - d) / 1.9, 0, 1)
        else:
            # As repetidoras veem bem o passeio atrás do carro. Perto do eixo da rua
            # a perspetiva é demasiado oblíqua para as misturar com a frontal.
            factor = np.clip((d - 1.42) / 1.02, 0, 1) * (0.76 if "repeater" in name else 0.93)
        valid = (factor > 0) & (rgb.max(axis=1) > 22)
        if valid.sum() < 12:
            continue
        views.append((name, seq, idx[valid], rgb[valid], (quality * factor)[valid].astype("f")))
    return views


def balance(views):
    """Estimate bounded BGR gains from common ground samples, with a neutral prior."""
    # A amostragem depende da posição no atlas. Assim, duas câmaras que observam
    # o mesmo texel usam a mesma amostra, independentemente da ordem das imagens.
    probes = []
    for i, (_, _, idx, rgb, _) in enumerate(views):
        valid = (idx % 53 == 0) & (rgb.min(axis=1) > 22) & (rgb.max(axis=1) < 235)
        probes.append((idx[valid], rgb[valid], np.full(valid.sum(), i, "i4")))
    loc, c, frame = [np.concatenate(a) for a in zip(*probes, strict=True)]
    _, j, count = np.unique(loc, return_inverse=True, return_counts=True)
    j = j.ravel()
    ok = count[j] > 1
    # Em escala logarítmica, multiplicar o brilho por um ganho equivale a somar
    # um desvio. Cada texel comum dá uma estimativa desse desvio por canal.
    j, c, frame = j[ok], np.log(c[ok].astype("f")), frame[ok]
    cuts = np.r_[0, np.bincount(frame, minlength=len(views)).cumsum()]
    ref = np.tile(np.log(np.array([1.02, 0.96, 1.08])), (len(views), 1))
    gain = ref.copy()
    # Uma fotografia com pouca sobreposição tem uma referência de cor fraca.
    # A mediana reduz a influência de reflexos e o termo fixo evita acumular desvios.
    for _ in range(7):
        total = np.column_stack([np.bincount(j, weights=a, minlength=len(count)) for a in (c + gain[frame]).T])
        offset = total[j] / count[j, None] - c
        for i in range(len(views)):
            block = offset[cuts[i] : cuts[i + 1]]
            if len(block) >= 30:
                gain[i] = np.median(block, axis=0) * 0.90 + ref[i] * 0.10
        gain = np.clip(gain, np.log(0.73), np.log(1.34))
    return np.exp(gain).astype("f")


def composite(views, gains, size):
    """Robust low-frequency colour agreement and a sharp local source for detail."""
    values = np.zeros((size, 3), "f")
    mass = np.zeros(size, "f")
    for (_, _, i, c, w), gain in zip(views, gains, strict=True):
        values[i] += w[:, None] * (c * gain)
        mass[i] += w
    quality = np.zeros(size, "f")
    winner = np.zeros(size, "u2")
    chosen = np.zeros_like(values)
    consensus = np.zeros_like(values)
    den = np.zeros(size, "f")
    for k, ((_, _, i, c, w), gain) in enumerate(zip(views, gains, strict=True), start=1):
        colour = c * gain
        mean = values[i] / mass[i, None]
        # Uma sombra que aparece numa só imagem afasta-se da média. Reduzimos o seu
        # peso antes de escolher a fotografia que fornece o detalhe desse texel.
        error = np.mean(np.abs(colour - mean), axis=1)
        support = w / (1 + (error / 24) ** 2)
        consensus[i] += support[:, None] * colour
        den[i] += support
        best = support > quality[i]
        j = i[best]
        chosen[j] = colour[best]
        quality[j] = support[best]
        winner[j] = k
    valid = np.nonzero(winner)[0]
    # Duas vistas da mesma linha branca podem estar desfasadas. Quanto maior
    # a diferença, mais preservamos a melhor fotografia para evitar contornos duplos.
    mean = consensus[valid] / den[valid, None]
    delta = mean - chosen[valid]
    retain = 0.48 / (1 + (np.abs(delta).mean(1) / 10) ** 2)
    chosen[valid] += retain[:, None] * delta
    return chosen, winner


def level(image, label, active, radius=20):
    """Screened Poisson offsets across switches between different source photographs.

    The unknown is an additive low-frequency exposure correction. The right
    hand side contains only jumps at source boundaries. Keep real high-contrast
    edges such as paint by bounding the absolute correction.
    """
    from scipy.fft import dctn, idctn

    h, w = label.shape
    rhs = np.zeros_like(image, dtype="f")
    for axis in (0, 1):
        ix = np.s_[:-1, :] if axis == 0 else np.s_[:, :-1]
        jx = np.s_[1:, :] if axis == 0 else np.s_[:, 1:]
        edge = (label[ix] != label[jx]) & active[ix] & active[jx]
        left, right = rhs[ix], rhs[jx]
        delta = image[jx][edge].astype("f") - image[ix][edge]
        # Uma transição pode coincidir com uma passadeira. Limitamos a correção
        # para que a mudança de fotografia não apague a linha pintada.
        adj = delta * np.minimum(1, 38 / np.maximum(np.abs(delta).max(1), 1))[:, None]
        left[edge] += adj
        right[edge] -= adj
    # A transformada de cossenos diagonaliza o Laplaciano da grelha. Assim basta
    # uma divisão por frequência. O termo do raio limita a propagação da correção
    # e mantém o denominador positivo na frequência zero.
    eigen = (4 * np.sin(np.arange(h) * np.pi / (2 * h)) ** 2)[:, None] + 4 * np.sin(np.arange(w) * np.pi / (2 * w)) ** 2
    divisor = (radius**-2 + eigen).astype("f")
    out = image.copy()
    for ch in range(3):
        value = idctn(dctn(rhs[:, :, ch], workers=2) / divisor, workers=2)
        out[:, :, ch][active] = np.clip(image[:, :, ch][active] + np.clip(value[active], -29, 29), 0, 255)
    return out


def restore_missing(rgb, direct, area):
    """Only estimate low-frequency material for uncovered lane, from adjacent asphalt."""
    # Nas lacunas só estimamos o tom de fundo do asfalto. A máscara de preenchimento
    # fica guardada à parte para distinguir esta zona das fotografias.
    missing = area & ~direct
    if not missing.any():
        return rgb
    h, w = area.shape
    out = rgb.copy()
    small = (w // 6, h // 6)
    weight = (direct & area).astype("f")
    near = cv2.resize(weight, small, interpolation=cv2.INTER_AREA)
    weighted = cv2.resize(rgb * weight[:, :, None], small, interpolation=cv2.INTER_AREA)
    # Dividir pela cobertura suavizada evita que os zeros das lacunas escureçam
    # as amostras vizinhas ao calcular a média.
    density = cv2.GaussianBlur(near, (0, 0), 3)[:, :, None]
    field = cv2.GaussianBlur(weighted, (0, 0), 3) / np.maximum(density, 0.0001)
    # Quando há pouco apoio local, alargamos a vizinhança usada para estimar a cor.
    broader = cv2.GaussianBlur(weighted, (0, 0), 14) / np.maximum(
        cv2.GaussianBlur(near, (0, 0), 14)[:, :, None], 0.0001
    )
    mix = np.clip(density * 5, 0, 1)
    field = field * mix + broader * (1 - mix)
    out[missing] = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)[missing].clip(38, 155)
    return out


def inherited_detail(old, source, missing, field):
    """Reuse fine luminance where an older masked atlas actually saw the surface.

    Do not copy the near-bumper samples (source 4), paint into a missing
    region or treat this weak support as a direct new observation.
    """
    eligible = missing & ((source == 2) | (source == 3))
    if not eligible.any():
        return eligible
    gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
    expected = cv2.cvtColor(field, cv2.COLOR_BGR2GRAY)
    trusted = eligible & (gray > 48) & (gray > 0.64 * expected) & (gray < 1.43 * expected)
    weight = trusted.astype("f")
    mass = cv2.GaussianBlur(weight, (0, 0), 4)
    smoothed = cv2.GaussianBlur(gray * weight, (0, 0), 4) / np.maximum(0.001, mass)
    used = trusted & (mass > 0.45)
    residual = gray[used] - smoothed[used]
    # Do atlas antigo aproveitamos a variação local de luminância no mesmo sítio.
    # Subtrair a média local retira a maior parte das diferenças de exposição.
    field[used] += np.clip(residual, -11, 11)[:, None]
    return used


def blend(views, grid, distance, source, old, cells):
    dst = STUDY
    gains = balance(views)
    print("views", len(views), "gains", np.percentile(gains, [10, 50, 90], axis=0), flush=True)
    estimate, label = composite(views, gains, source.size)
    label = label.reshape(source.shape)
    estimate = estimate.reshape(old.shape)
    direct = label > 0
    base = old.astype("f")
    base[direct] = estimate[direct]
    lane = large(distance < 1.6) & (source > 0)
    fill = lane & ~direct
    print("direct", direct.sum(), "lane missing", fill.sum() / PPM**2, flush=True)
    base = restore_missing(base, direct, lane)
    secondary = inherited_detail(old, source, fill, base)
    save_image(dst / "legacy-detail.png", secondary.astype("u1") * 255)
    # A correção das transições fica limitada às fotografias novas e à faixa preenchida.
    active = direct | fill
    img = level(base, label, active)
    # Atenuamos a dominante azul nas sombras e amarela ao sol. Quanto mais distintos
    # forem os canais, menos alteramos a cor. É o caso da ciclovia vermelha.
    tone = img[active]
    gray = tone @ np.array([0.114, 0.587, 0.299], "f")
    factor = 0.41 * np.clip((65 - np.ptp(tone, axis=1)) / 32, 0, 1)
    img[active] = tone + factor[:, None] * (gray[:, None] - tone)
    img = np.rint(img).clip(0, 255).astype("u1")
    save_image(dst / "texture.png", img)
    save_image(dst / "source.png", label)
    save_image(dst / "estimated.png", fill.astype("u1") * 255)
    # Cada valor positivo em source.png é a chave de uma entrada em donors.json.
    # O zero fica reservado aos texels sem uma fotografia direta nesta passagem.
    counts = np.bincount(label.ravel(), minlength=len(views) + 1)
    save_json(
        dst / "donors.json",
        [
            {"key": i, "camera": v[0], "seq": v[1], "gain": g.tolist(), "primary": int(counts[i])}
            for i, (v, g) in enumerate(zip(views, gains, strict=True), 1)
        ],
    )

    if not np.array_equal(cells, source[::PIX, ::PIX] > 0):
        raise ValueError("The previous geometry footprint has changed")
    np.savez_compressed(dst / "surface.npz", grid=grid, cells=cells)
    road_glb(grid, cells, img, dst / "road.glb")


def main():
    cv2.setNumThreads(1)
    timeline = read(SCENE / "full/timeline.json")
    meta = read(ROOT / "manifest.json")
    if meta["provenance"]["sha256"]["oeiras_gaussian_splatting.mat"] != timeline["world"]["version"]:
        raise ValueError("Incompatible camera delivery")
    grid, evidence, rgb, source, baseline, distance, driven, cloud, path = model(timeline)
    # A primeira textura alimenta a inicialização das Gaussianas. Depois de ajustar
    # as alturas, projetamos novamente as imagens sobre a estrada que vai para o GLB.
    samples = observations(meta, grid, evidence, distance, cloud, final=False)
    initial_texture(samples, grid, evidence, distance, rgb, source, baseline, timeline["world"])
    cells = evidence > 0
    z = smooth(grid[:, :, 2].copy(), cells, driven)
    grid[:, :, 2], count = guard(grid, z, cells, anchors(path))
    print("Guarded contacts", count, flush=True)
    samples = observations(meta, grid, evidence, distance, cloud, final=True)
    blend(collect(samples, distance), grid, distance, source, rgb, cells)
