"""Photographic facade panels for the static reconstruction of Oeiras.

The module reads the full-route wall mesh, a more detailed survey of the junction
and the registered point cloud. It checks that both surveys share a metric
reference frame and selects a single panel for each matched span. Calibrated
projections and instance exclusions identify unreliable texture samples. Selected
walls are retextured from alternative views where visibility permits.

The point cloud helps resolve overlapping panels and remove isolated fragments.
The resulting buildings.glb supplies surface geometry and colour for Gaussian
initialisation. Separate provenance maps distinguish photographed regions from
inferred material and record the source view for retained photographic samples.
"""

import json
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from shared.cameras import WORLD_TO_THREE, camera
from reconstruction.export import glb, indices
from shared.utils import BASE, MASKS, ROOT, SCENE, binary, read, save_image, survey_frames

OLD = Path("results/phase5")
JUNCTION = Path("results/phase51")
FULL = Path("results/phase5full")
# O código de cada texel junta a posição da câmara nesta lista ao SEI da fotografia.
# Trocar a ordem faria uma textura antiga apontar para outra câmara.
NAMES = ("front", "left_pillar", "left_repeater", "right_pillar", "right_repeater", "back")


# Os painéis do levantamento têm uma grelha regular. Quando se retiram células,
# os índices dos triângulos dizem que partes da grelha continuam a ter superfície.
def panels(path, prefix=""):
    """Read compacted indexed surfaces. Removed quads leave holes in the UV lattice."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + n])

    # No GLB, o bloco binário começa depois do cabeçalho, do JSON e dos dois
    # cabeçalhos de bloco. Cada bufferView dá um deslocamento dentro desse bloco.
    def block(i):
        b = doc["bufferViews"][i]
        return np.frombuffer(data, "u1", b["byteLength"], 28 + n + b.get("byteOffset", 0))

    def attr(i, dtype):
        return block(doc["accessors"][i]["bufferView"]).view(dtype)

    for node in doc["nodes"]:
        if not node["name"].startswith(prefix):
            continue
        # O nosso exportador já aplicou as transformações aos vértices. Um nó com uma
        # pose adicional exigiria compô-la antes de voltar ao referencial métrico.
        if {"matrix", "scale", "rotation", "translation"} & node.keys():
            raise ValueError("Unexpected node transform")
        p = doc["meshes"][node["mesh"]]["primitives"][0]
        # Os pontos estão guardados por linha. Multiplicar à direita por WORLD_TO_THREE
        # desfaz a rotação usada na escrita do GLB e repõe o eixo Z vertical.
        xyz = attr(p["attributes"]["POSITION"], "<f4").reshape(-1, 3) @ WORLD_TO_THREE
        uv = attr(p["attributes"]["TEXCOORD_0"], "<f4").reshape(-1, 2).astype(float)
        faces = attr(p["indices"], "<u4").reshape(-1, 6)
        mat = doc["materials"][p["material"]]
        tex = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        im = cv2.imdecode(block(doc["images"][doc["textures"][tex]["source"]]["bufferView"]), -1)
        yield node["name"], xyz, uv, faces, im


def grids(path, prefix):
    """Recover regular XYZ lattices, preserving the original float32 sample precision."""
    for name, xyz, uv, faces, image in panels(path, prefix):
        w = len(np.unique(uv[:, 0]))
        grid = xyz.astype("f").reshape(-1, w, 3)
        # Os seis índices formam dois triângulos com a mesma diagonal. Só com esta
        # ordem podemos recuperar a célula pelo primeiro vértice de cada par.
        if not np.all(faces - faces[:, :1] == [0, 1, w, w, 1, w + 1]):
            raise ValueError(f"Unexpected grid topology on {name}")
        cells = np.zeros((len(grid) - 1, w - 1), bool)
        cells[np.unravel_index(faces[:, 0], grid.shape[:2])] = True
        if cells.sum() != len(faces):
            raise ValueError(f"Repeated cells in {name}")
        yield int(name.split("-")[1]), (grid, image, cells)


# Oclusão entre fachadas
def crossings(C, xy, walls):
    # Em planta, t mede a fração do caminho entre a câmara e o alvo. A coordenada u
    # mede a fração entre as duas extremidades da parede que o raio atravessa.
    r = xy - C[:2]
    b = walls[:, 0] - C[:2]
    s = walls[:, 1] - walls[:, 0]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    den = cross(r[:, None], s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(b, s) / den
        u = cross(b, r[:, None]) / den
    # Um cruzamento no prolongamento da parede não tapa a vista. Também excluímos
    # interseções quase no alvo para evitar que uma parede se oculte a si própria.
    return np.where((t > 0) & (t < 0.995) & (u >= 0) & (u <= 1), t, np.nan), u


def blocked(C, xy, walls, heights, i):
    t, u = crossings(C, xy, walls)
    # Retiramos a própria fachada e interpolamos a altura das restantes no ponto
    # de passagem. Quanto mais perto da câmara estiver a parede, maior é a zona tapada.
    t[:, i] = np.nan
    peaks = np.stack([np.interp(u[:, j], np.linspace(0, 1, len(h)), h) for j, h in enumerate(heights)], 1)
    with np.errstate(invalid="ignore"):
        # Por semelhança de triângulos, dividimos a altura relativa pelo avanço t.
        # É a cota mínima que um ponto no alvo teria de ultrapassar para ser visível.
        threshold = C[2] + (peaks - C[2]) / t
    return np.max(np.where(np.isfinite(threshold), threshold, -100), axis=1)


@lru_cache(maxsize=24)
def read_photo(name):
    src = OLD if (OLD / f"photo/{name}.jpg").exists() else JUNCTION
    im = cv2.imread(str(src / f"photo/{name}.jpg"))
    mask = cv2.imread(str(src / f"mask/{name}.png"), 0)
    sky = cv2.imread(str(JUNCTION / f"sky/masks/{name}.png"), 0)
    # O céu passa na máscara de objetos. Usamos também a máscara de céu para
    # não pintar o topo do edifício de azul quando a projeção ultrapassa o telhado.
    valid = (mask == 255) & (sky == 0)
    k = 17 if name.isdigit() else 9
    return im, cv2.erode(valid.astype("uint8"), np.ones((k, k), "uint8"))


@lru_cache(maxsize=12)
def maps(name, size):
    return camera(read(ROOT / "manifest.json")["cameras"][name]).maps(size)


@lru_cache(maxsize=32)
def native_mask(path, size):
    # A interpolação bilinear lê os vizinhos do píxel. Erodimos a região válida
    # para evitar que a cor de um objeto excluído entre pela margem.
    return cv2.erode(binary(path, size), np.ones((3, 3), np.uint8))


def project(f, xyz, size, reference=None):
    """Project a wall patch in rectified pixels and verify its raw bilinear footprint."""
    T = np.asarray(f["T_world_cam"])
    # T leva da câmara ao mundo. Subtrair o centro e multiplicar os pontos-linha
    # por R faz a transformação inversa. K já está à escala da imagem retificada.
    C, P = T[:3, 3], T[:3, :3] @ camera(f).scaled(size).K.T
    if reference is not None:
        # A textura do cruzamento foi gerada com uma cópia da projeção. Confirmamos
        # que centro ótico e projeção ainda coincidem antes de reutilizar as amostras.
        np.testing.assert_allclose(C, reference[0], atol=1e-6, rtol=0)
        np.testing.assert_allclose(P, reference[1], atol=1e-6, rtol=0)
        C, P = reference
    q = (xyz - C) @ P
    uv = q[:, :2] / q[:, 2:]
    x, y = np.rint(uv).astype(int).T
    good = (x >= 0) & (y >= 0) & (x < size[0]) & (y < size[1])
    # A posição na imagem retificada serve para procurar a cor. A validade decide-se
    # no sensor original, voltando ao píxel de origem pelos mapas de retificação.
    mx, my = maps(f["camera"], size)
    u, v = [np.rint(a[y[good], x[good]]).astype(int) for a in (mx, my)]
    raw = native_mask(f["mask"], tuple(f["size"]))
    inside = (u >= 0) & (v >= 0) & (u < raw.shape[1]) & (v < raw.shape[0])
    inside[inside] = raw[v[inside], u[inside]] == 255
    good[good] = inside
    return uv, good & (q[:, 2] > 1)


def decode(token):
    # Nas primeiras texturas frontais só se guardava o número SEI.
    token = str(token)
    return "front-" + token if token.isdigit() else token


def encode(name):
    cam, seq = name.split("-")
    return NAMES.index(cam) * 100000 + int(seq)


def vet(i, junction, im, grid, frames):
    """Check all donor texels, including the earlier street textures."""
    h, w = im.shape[:2]
    # O percurso completo redimensionou uma grelha XYZ. No cruzamento, cada texel
    # foi amostrado pelo centro da célula. Repetimos a convenção usada em cada textura.
    if junction:
        d = np.load(JUNCTION / f"walls/{i}.npz")
        ids = np.array([0] + [encode(decode(v)) for v in d["views"]])[d["ids"]]
        a, b = d["line"]
    else:
        ids = np.load(FULL / f"textures/wall-{i}.npz")["source"]
        xyz = cv2.resize(grid, (w, h)).reshape(-1, 3)
    opaque = im[:, :, 3] > 0
    if ids.shape != opaque.shape or not np.all(ids[opaque] > 0):
        raise ValueError("Untraceable source")
    ids[~opaque] = 0
    rejected = np.zeros(ids.size, bool)
    # Agrupar por fotografia permite testar todos os seus texels com a mesma pose
    # e a mesma máscara, mesmo quando pertencem a zonas separadas da fachada.
    for code in np.unique(ids[opaque]):
        cam, seq = NAMES[code // 100000], code % 100000
        f = frames[f"{cam}-{seq}"]
        idx = np.flatnonzero(ids.ravel() == code)
        size = tuple(f["size"])
        if not junction:
            if cam != "front":
                size = (640, 415)
            X = xyz[idx]
        else:
            y, x = np.divmod(idx, w)
            X = np.c_[a + ((x + 0.5) / w)[:, None] * (b - a), d["lo"] + (y + 0.5) / h * (d["hi"] - d["lo"])]
        _, good = project(f, X, size)
        rejected[idx] = ~good
    return ids, rejected.reshape(h, w)


def refine(i, grid, im, ids, rejected, frames, lines, tops, pos):
    """Reproject direct junction samples only onto the same near-coincident wall."""
    h, w = im.shape[:2]
    d = np.load(JUNCTION / f"walls/{i}.npz")
    a, b = d["line"]
    left, right = grid[0, [0, -1], :2].astype(float)
    direction = (b - a) / np.linalg.norm(b - a)
    # Medimos o afastamento perpendicular nas duas pontas. Testar apenas o centro
    # também aceitaria duas fachadas que se cruzam numa esquina.
    distance = np.max(abs((np.array([left, right]) - a) @ [-direction[1], direction[0]]))
    if distance > 0.05:
        return
    x = (np.arange(w) + 0.5) / w
    xy = left + x[:, None] * (right - left)
    # A base acompanha o declive da rua. Para cada coluna interpolamos a altura
    # entre essa base e o limite superior do painel.
    z0 = np.interp(x, np.linspace(0, 1, grid.shape[1]), grid[0, :, 2])
    z = z0 + ((np.arange(h) + 0.5) / h)[:, None] * (grid[-1, 0, 2] - z0)
    sh, sw = d["ids"].shape
    col = np.floor((xy - a) @ direction * sw / np.linalg.norm(b - a)).astype(int)
    row = np.floor((z - d["lo"]) * sh / (d["hi"] - d["lo"])).astype(int)
    ok = (col >= 0) & (col < sw) & (row >= 0) & (row < sh) & (im[:, :, 3] > 0)
    xx = np.clip(col, 0, sw - 1)
    yy = np.clip(row, 0, sh - 1)
    # Uma zona preenchida sem fotografia não pode servir como fonte de detalhe.
    direct = cv2.imread(str(JUNCTION / f"walls/{i}.png"), -1)[:, :, 3]
    eligible = (direct[yy, xx] > 0) & ok
    owners = np.where(eligible, d["ids"][yy, xx], 0)
    for j, key in enumerate(d["views"], 1):
        y, x = np.where(owners == j)
        if not len(y):
            continue
        f = frames[decode(key)]
        # Neste refinamento só aceitamos poses-chave. A traseira ficou de fora
        # por causa da incerteza observada na sua projeção.
        if f["camera"] == "back" or f["pose_confidence"] != "key":
            continue
        C, P = pos[key]
        threshold = blocked(C, xy, lines, tops, i)
        clear = z[y, x] > threshold[x]
        y, x = y[clear], x[clear]
        if not len(y):
            continue
        photo, static = read_photo(key)
        uv, clean = project(f, np.c_[xy[x], z[y, x]], tuple(f["size"]), (C, P))
        u, v = uv.astype("f").T
        keep = (
            static[
                np.clip(np.rint(v).astype(int), 0, static.shape[0] - 1),
                np.clip(np.rint(u).astype(int), 0, static.shape[1] - 1),
            ]
            > 0
        )
        # A amostra tem de passar nos dois domínios, incluindo a exclusão do céu.
        # Dividir as coordenadas em lotes evita exceder o limite de tamanho de remap.
        clean &= keep
        for part in np.array_split(np.flatnonzero(clean), 1 + len(clean) // 30000):
            if not len(part):
                continue
            iy, ix = y[part], x[part]
            values = cv2.remap(photo, u[part], v[part], cv2.INTER_LINEAR).reshape(-1, 3)
            im[iy, ix, :3] = values
            ids[iy, ix] = encode(f["view_id"])
            rejected[iy, ix] = False


# Algumas fachadas voltam a aparecer noutra janela do levantamento. Cada chave
# indica o painel a recortar e os valores indicam os painéis a preservar. Nos
# painéis 8 e 9 interessa manter a esquina, que o painel 34 atravessa.
REPEATS = {15: [31], 33: [16], 34: [8, 9], 36: [18], 37: [18], 19: [38]}


def cloud():
    folder = SCENE / "full"
    timeline = read(folder / "timeline.json")
    world = timeline["world"]
    if world["geometry"] != "person1" or world["axes"] != "world_z_up" or world["units"] != "m":
        raise ValueError("Unexpected coordinate frame")
    n = timeline["native"]["cloud"]["count"]
    # O ficheiro começa pelos XYZ em float32 (12 bytes por ponto). Só depois
    # vem o bloco de cor e classificação, com nove bytes por ponto.
    xyz = np.fromfile(folder / "cloud.bin", "<f4", count=n * 3).reshape(n, 3)
    flags = np.fromfile(folder / "cloud.bin", "u1", offset=n * 12).reshape(n, 9)
    # Para avaliar uma parede usamos os pontos estáticos da Pessoa 1 fora da estrada.
    return world, xyz[(flags[:, 7] == 1) & (flags[:, 8] != 2)]


def axis(grid):
    a, b = grid[0, [0, -1], :2].astype(float)
    length = np.linalg.norm(b - a)
    u = (b - a) / length
    return a, u, np.array([-u[1], u[0]]), length


def centers(grid):
    return (grid[1:, 1:] + grid[:-1, :-1]) / 2


def plane_support(points, grid):
    a, u, normal, width = axis(grid)
    xy = points[:, :2] - a
    along = xy @ u
    floor = np.interp(along, np.linspace(0, width, grid.shape[1]), grid[0, :, 2])
    # A faixa de 24 cm segue a tolerância do ajuste do plano. Limitamos também a
    # largura e descontamos os primeiros 15 cm junto ao solo para excluir o pavimento.
    hit = (np.abs(xy @ normal) < 0.24) & (along >= 0) & (along <= width) & (points[:, 2] > floor + 0.15)
    return points[hit]


def footprint(cells, image):
    """Map texel centres to indexed quadrilaterals, grid row zero at the wall base."""
    h, w = image.shape[:2]
    r = ((np.arange(h) + 0.5) * len(cells) / h).astype(int)
    c = ((np.arange(w) + 0.5) * cells.shape[1] / w).astype(int)
    return cells[np.ix_(r, c)]


def transfer(full, short):
    """Prefer a reviewed junction panel only on the same architectural span."""
    accepted = set()
    for i in sorted(full.keys() & short.keys()):
        # A partir do índice 20, o mesmo número já designa edifícios diferentes nos dois percursos.
        if i >= 20:
            continue
        original, _, cells = full[i]
        g, image, active = short[i]
        a, u, normal, length = axis(g)
        delta = g[0, [0, -1], :2] - original[0, [0, -1], :2]
        endpoint = np.linalg.norm(delta, axis=1).max()
        offset = abs(delta @ normal).max()
        # Há duas tolerâncias. Uma deslocação ao longo da parede afeta os extremos,
        # mas um desvio de apenas 5 cm na normal já desloca a fachada em direção à rua.
        if endpoint > 0.11 or offset > 0.05:
            continue
        valid = footprint(active, image) & (image[:, :, 3] >= 128)
        h, w = valid.shape
        lo, hi = g[[0, -1], 0, 2]
        z = lo + (hi - lo) * (np.arange(h) + 0.5) / h
        top = original[-1, 0, 2]
        # Só trocamos o painel se a mediana das alturas com textura ganhar pelo menos
        # meio metro. Um único pico no contorno superior não basta.
        if np.median((z[:, None] * valid).max(0)) < top + 0.5:
            continue
        sample = centers(original)[cells]
        x = ((sample[:, :2] - a) @ u / length) * w
        y = (sample[:, 2] - lo) / (hi - lo) * h
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        overlap = valid[y[inside].astype(int), x[inside].astype(int)].sum() / len(sample)
        with np.load(JUNCTION / f"walls/{i}.npz") as evidence:
            if (evidence["inferred"] & valid).any():
                raise ValueError("Optional architectural completion present")
            higher = valid & (z[:, None] > top)
            dual = (evidence["support"][higher] >= 2).mean()
        # A troca tem de conservar 95% da cobertura original. Na zona mais alta, pelo
        # menos 65% dos texels válidos precisam de duas ou mais observações de apoio.
        if overlap >= 0.95 and dual >= 0.65:
            accepted.add(i)
    return accepted


def overlap_columns(grid, peers, points):
    """Check surveyed repeats using XY extent, angular separation and static P1 points."""
    a, u, _, _ = axis(grid)
    mid = centers(grid)[0, :, :2]
    remove = np.zeros(len(mid), bool)
    for key, peer in peers.items():
        origin, v, normal, width = axis(peer)
        # Uma parede pode ter sido percorrida no sentido oposto. O valor absoluto
        # do produto interno elimina essa ambiguidade ao comparar as direções.
        angle = np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1)))
        abscissa = (mid - origin) @ v
        overlap = (abscissa >= 0) & (abscissa <= width)
        distance = np.abs((mid - origin) @ normal)
        if angle > 12 or not overlap.any() or distance[overlap].max() > 1.1:
            raise ValueError(f"Surveyed duplicate changed at wall {key}")
        lo, hi = ((mid[overlap] - a) @ u)[[0, -1]]

        def hits(surface, lo=lo, hi=hi):
            p = plane_support(points, surface)
            s = (p[:, :2] - a) @ u
            return int(((s >= lo) & (s <= hi)).sum())

        # Comparamos apenas o intervalo comum. Contar os pontos da parede inteira
        # favoreceria o painel mais comprido, mesmo que estivesse mal ajustado aqui.
        repeated, retained = hits(grid), hits(peer)
        if not retained or retained < repeated:
            raise ValueError(f"Static point support no longer favours wall {key}")
        remove |= overlap
    # Fechamos o pequeno intervalo entre os recortes para que não sobre uma tira
    # vertical de uma célula na esquina dos painéis 8 e 9.
    if len(peers) > 1:
        remove |= (
            cv2.morphologyEx(
                remove[None, :].astype("u1"),
                cv2.MORPH_CLOSE,
                np.ones((1, 3), "u1"),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )[0]
            > 0
        )
    return remove


def neutral(image, photo, cells):
    """A low-chroma matte from nearby wall colour, with no projected or invented detail."""
    shape = cells.shape[::-1]
    # Filtramos a cor e a cobertura em separado para que os texels transparentes
    # não escureçam a média. Onde quase não há vizinhos usamos a mediana da fachada.
    avg = cv2.resize((image[:, :, :3] * photo[:, :, None]).astype("f"), shape, interpolation=cv2.INTER_AREA)
    weight = cv2.resize(photo.astype("f"), shape, interpolation=cv2.INTER_AREA)
    nearby = cv2.blur(weight, (9, 9))
    local = cv2.blur(avg, (9, 9)) / np.maximum(0.001, nearby)[:, :, None]
    colour = np.median(image[:, :, :3][photo], axis=0)
    local[nearby < 0.04] = colour
    matte = 0.4 * local + 0.4 * colour + 0.2 * colour.mean()
    return cv2.resize(matte.astype("u1"), image.shape[1::-1])


def cell_area(grid):
    # A largura é medida em planta. A altura média das duas arestas verticais
    # dá a área do trapézio, mesmo quando a rua sobe ao longo da fachada.
    width = np.linalg.norm(np.diff(grid[0, :, :2], axis=0), axis=1)
    height = np.diff(grid[:, :, 2], axis=0)
    return width[None, :] * (height[:, :-1] + height[:, 1:]) * 0.5


def clean(grid, cells, image, points, trim):
    support = plane_support(points, grid)
    distance = cKDTree(support).query(centers(grid))[0]
    keep = cells & ~trim[None, :]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype("u1"), connectivity=4)
    area = cell_area(grid)
    for j in range(1, len(stats)):
        part = labels == j
        size = area[part].sum()
        near = distance[part].min()
        # A área por si só não basta para eliminar um fragmento. Um pormenor pequeno
        # pode ser real se a nuvem tiver pontos suficientemente próximos.
        if (size < 0.075 and near > 0.24) or (size < 0.35 and near > 0.65):
            keep[part] = False
    # Procuramos falhas na máscara invertida. Uma região que toca no limite pode
    # ser uma abertura entre prédios. Só fechamos buracos interiores pequenos e apoiados.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~keep).astype("u1"), connectivity=4)
    added = np.zeros_like(keep)
    for j, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not x or not y or x + w == keep.shape[1] or y + h == len(keep):
            continue
        part = labels == j
        if area[part].sum() <= 0.6 and distance[part].max() <= 0.8:
            added |= part
    photo = footprint(keep, image) & (image[:, :, 3] > 127)
    span = axis(grid)[-1]
    pitch = span / image.shape[1]
    near = footprint(distance < 0.65, image)
    # Aqui já trabalhamos em texels. O passo em metros permite aplicar o mesmo
    # critério de área a fotografias com resoluções diferentes.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(photo.astype("u1"), connectivity=4)
    isolated = (stats[:, -1] * pitch**2 < 0.01) & (np.bincount(labels.ravel(), weights=near.ravel()) == 0)
    photo &= ~isolated[labels]
    opaque = footprint(keep | added, image)
    exterior = np.zeros_like(photo, dtype="u1")
    contours, _ = cv2.findContours(photo.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(exterior, contours, -1, 1, cv2.FILLED)
    # Limitamos a cor estimada ao interior do contorno observado e às imediações
    # de fotografia válida. Assim um buraco não prolonga a silhueta do prédio.
    inferred = opaque & ~photo & (exterior > 0) & footprint(distance <= 1.6, image)
    inferred &= cv2.distanceTransform((~photo).astype("u1"), cv2.DIST_L2, 5) * pitch <= 0.48
    output = np.zeros_like(image)
    output[photo] = image[photo]
    if inferred.any():
        output[inferred, :3] = neutral(image, photo, cells)[inferred]
        output[inferred, 3] = 255
    visible = cv2.resize(output[:, :, 3].astype("f"), cells.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    final = (keep | added) & visible
    # A opacidade final é igual nas duas zonas. Guardamos a origem à parte para
    # distinguir fotografia (255), material estimado (128) e ausência de superfície (0).
    tags = np.where(photo, 255, np.where(inferred, 128, 0)).astype("u1")
    if np.any((tags != 0) & ~footprint(final, image)):
        raise ValueError("Material outside indexed facade")
    return final, output, tags


def main():
    """Choose one survey per span, check masked donors, then remove unsupported cells."""
    cv2.setNumThreads(1)
    world, points = cloud()
    if world != read(SCENE / "short/timeline.json")["world"]:
        raise ValueError("Incompatible short and full metric frames")
    full = dict(grids(SCENE / "full/street.glb", "wall-"))
    short = dict(grids(SCENE / "short/street51.glb", "wall-"))
    junction = transfer(full, short)
    walls = {i: short[i] if i in junction else panel for i, panel in full.items()}

    # Calculamos a visibilidade com todas as paredes originais, antes das substituições.
    # O resultado fica independente da ordem em que se processam os painéis.
    lines = np.zeros((max(full) + 1, 2, 2))
    tops = [np.zeros(1) for _ in lines]
    for i, (grid, _, _) in full.items():
        lines[i] = grid[0, [0, -1], :2]
        tops[i] = grid[-1, :, 2]
    data = read(JUNCTION / "cameras.json")
    data.update(read(JUNCTION / "texture_context.json"))
    pos = {}
    for key, f in data.items():
        T = np.asarray(f["T"])
        pos[key] = T[:3, 3], T[:3, :3] @ np.asarray(f["K"]).T
    frames = {}
    meta = read(ROOT / "manifest.json")
    for cam in NAMES:
        for f, r in survey_frames(meta, cam):
            frames[f["view_id"]] = dict(f, mask=MASKS / cam / r["valid"])

    parts = []
    directory = BASE / "full"
    for i, (grid, image, cells) in walls.items():
        ids, bad = vet(i, i in junction, image, grid, frames)
        # Estes são os painéis comuns aos dois levantamentos que foram revistos no cruzamento.
        if i not in junction and i in {1, 2, 3, 8, 9}:
            refine(i, grid, image, ids, bad, frames, lines, tops, pos)
        image[bad] = 0
        peers = {j: walls[j][0] for j in REPEATS.get(i, [])}
        trim = overlap_columns(grid, peers, points)
        keep, texture, tags = clean(grid, cells, image, points, trim)
        if keep.any():
            name = f"wall-{i}"
            parts.append((name, grid, indices(keep), texture))
            save_image(directory / f"provenance/{name}.png", tags)
            # Só os texels fotografados guardam uma referência à imagem de origem.
            np.savez_compressed(directory / f"provenance/{name}.npz", source=np.where(tags == 255, ids, 0))

    glb(
        parts,
        directory / "buildings.glb",
        description="P1 plane fit. Photo and inferred matte labels in provenance/<node>.png",
    )
