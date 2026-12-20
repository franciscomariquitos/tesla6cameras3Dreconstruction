"""Reproducible CPU export of the Gaussian scene and photographic road.

The preparation stage collects fitted geometry, panel membership, appearance
coefficients and road data. The run command reads these saved inputs and filters
colour corrections within each panel. Both PLY models use the same filtered
appearance. The lightweight version merges compatible samples within the original
panels while preserving separate detail points and wall extensions.

The module writes the two PLY files, a coefficient archive and the textured road
GLB to results/rebuilt/. It checks each file against its reference SHA-256 digest.
The packaging command separately collects the resources needed for playback from
an existing web export.
"""

import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
from shared.utils import FINISH, MAP, STREET, STUDY, digest, read, save_json


def filter_residual(xyz, rgb, scales, delta):
    """Average only the update on a single surface, discounting edges in the old texture."""
    from scipy.spatial import cKDTree

    if len(xyz) < 3:
        return delta
    # Restringimos a vizinhança a um painel para evitar que uma correção passe de uma parede para outra.
    distances, neighbors = cKDTree(xyz).query(xyz, k=min(16, len(xyz)), workers=2)
    result = np.empty_like(delta)
    for i in range(0, len(xyz), 30000):
        s = slice(i, i + 30000)
        n = neighbors[s]
        # O raio do filtro acompanha a largura local das gaussianas, com um mínimo de 4 cm.
        radius = np.maximum(0.04, 2.5 * scales[s, :2].mean(1, keepdims=True))
        # O peso diminui com a distância em metros e com a diferença de cor na textura original.
        # Por isso, a influência entre amostras cai ao atravessar uma aresta de forte contraste.
        contrast = np.square(rgb[n] - rgb[s, None, :]).mean(-1)
        w = np.exp(-0.5 * (np.square(distances[s] / radius) + contrast / 0.11**2))
        w[distances[s] > 3 * radius] = 0
        # O produto das escalas tangenciais compensa a maior densidade de amostras nas zonas de detalhe.
        w *= scales[n, :2].prod(-1)
        w /= w.sum(1, keepdims=True)
        result[s] = 0.18 * delta[s] + 0.82 * np.einsum("ij,ijk->ik", w, delta[n])
    return result


# O mesmo índice seleciona a posição, a aparência e os restantes atributos de cada gaussiana.
def subset(values, idx):
    return {k: x[idx] for k, x in values.items()}


def concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def simplify(model, xyz, area, pitch):
    """Collapse only full, similar-colour cells. Never mix walls, edges or voids."""
    mid = xyz.mean(0)
    # O eixo de maior dispersão em planta dá a direção da parede. A segunda coordenada é a altura.
    _, basis = np.linalg.eigh(np.cov(xyz[:, :2].T))
    u = (xyz[:, :2] - mid[:2]) @ basis[:, -1]
    uv = np.column_stack([u, xyz[:, 2]])
    # Agrupamos os centros iniciais numa grelha com o dobro do passo original em ambos os eixos.
    bins = np.floor((uv - uv.min(0) + pitch * 0.20) / (2 * pitch)).astype(int)
    tag = bins[:, 0] * (bins[:, 1].max() + 1) + bins[:, 1]
    _, first, group = np.unique(tag, return_index=True, return_inverse=True)
    group = group.ravel()
    weight = np.bincount(group, weights=area)

    def mean(values):
        # A contribuição de cada amostra depende da área que representava antes do treino.
        return np.column_stack([np.bincount(group, weights=area * x) / weight for x in values.T]).astype("f")

    rgb = mean(model["rgb"])
    spread = mean((model["rgb"] - rgb[group]) ** 2).mean(1)
    # Uma célula cortada pela máscara pode ter várias amostras e cobrir muito pouca área.
    # Comparamos a soma dos pesos com a de quatro amostras regulares e verificamos a dispersão da cor.
    ratio = weight / ((0.82 * 2 * pitch) ** 2)
    collapse = (ratio > 0.74) & (ratio < 1.46) & (spread < 0.045**2)
    center = mean(model["means"])
    # A gaussiana resultante conserva a orientação e a espessura da primeira amostra do grupo.
    # A raiz quadrada converte a razão entre áreas num fator de escala linear.
    scale = model["scales_m"][first].copy()
    scale[:, :2] = (0.825 * 2 * pitch) * np.sqrt(ratio[:, None])
    merged = {
        "means": center,
        "rgb": rgb,
        "scales_m": scale,
        "opacities": mean(model["opacities"][:, None])[:, 0],
        "quats_wxyz": model["quats_wxyz"][first],
    }
    merged["appearance"] = mean(model["appearance"])
    # Nos grupos incompatíveis conservamos todas as amostras. Cada grupo aceite dá uma única gaussiana.
    return concat([subset(model, ~collapse[group]), subset(merged, collapse)])


def indices(cells):
    y, x = np.nonzero(cells)
    # Uma linha de vértices tem mais um elemento do que a linha de células. Os dois triângulos
    # partilham a diagonal que liga o canto superior direito ao inferior esquerdo.
    w = cells.shape[1] + 1
    return ((y * w + x)[:, None] + [0, 1, w, w, 1, w + 1]).astype("<u4").ravel()


def glb(parts, target, *, description):
    # Os eixos passam a (X, Z, −Y) em glTF. Como a fotografia já inclui a iluminação, dispensamos luz adicional.
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "extensionsUsed": ["KHR_materials_unlit"]}
    for key in ("buffers", "bufferViews", "accessors", "images", "textures", "materials", "meshes", "nodes"):
        g[key] = []
    buf = bytearray()

    def block(raw):
        g["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(raw)})
        buf.extend(raw)
        # Cada bloco começa num múltiplo de quatro bytes. O comprimento declarado exclui o enchimento.
        buf.extend(bytes(-len(buf) % 4))
        return len(g["bufferViews"]) - 1

    def attr(a, t):
        v = {
            "bufferView": block(a.tobytes()),
            "componentType": 5125 if t == "SCALAR" else 5126,
            "count": len(a),
            "type": t,
        }
        if t == "VEC3":
            v.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        g["accessors"].append(v)
        return len(g["accessors"]) - 1

    for i, (name, grid, idx, tex) in enumerate(parts):
        h, w = grid.shape[:2]
        uv = np.stack(np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h)), -1).reshape(-1, 2).astype("<f4")
        xyz = (grid.reshape(-1, 3)[:, [0, 2, 1]] * [1, 1, -1]).astype("<f4")
        # As falhas na malha deixam vértices sem uso. O índice inverso liga as faces à lista compactada.
        used, idx = np.unique(idx.ravel(), return_inverse=True)
        xyz, uv = xyz[used], uv[used]
        idx = idx.astype("<u4").ravel()
        prim = {
            "attributes": {"POSITION": attr(xyz, "VEC3"), "TEXCOORD_0": attr(uv, "VEC2")},
            "indices": attr(idx, "SCALAR"),
            "material": i,
        }
        g["images"].append({"bufferView": block(cv2.imencode(".png", tex)[1].tobytes()), "mimeType": "image/png"})
        g["textures"].append({"source": i})
        g["materials"].append(
            {
                "pbrMetallicRoughness": {"baseColorTexture": {"index": i}},
                "alphaMode": "MASK",
                "doubleSided": True,
                "extensions": {"KHR_materials_unlit": {}},
            }
        )
        g["meshes"].append({"primitives": [prim]})
        g["nodes"].append({"mesh": i, "name": name, "extras": {"geometry": description}})
        g["scenes"][0]["nodes"].append(i)
    g["buffers"].append({"byteLength": len(buf)})
    raw = json.dumps(g).encode()
    raw += b" " * (-len(raw) % 4)
    target.write_bytes(
        # O tamanho total inclui 12 bytes de cabeçalho e 8 por cada um dos dois blocos, JSON e BIN.
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(buf) + len(raw), len(raw), b"JSON")
        + raw
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + buf
    )


def appearance(model, panels, fit, destination):
    """Filter fitted colour changes inside each facade, retaining the underlying texture."""
    base = model["rgb"]
    sizes = panels["sizes"]
    extra = panels["extensions"]
    # O grupo −1 fica reservado aos pontos de detalhe entre os painéis de origem e as extensões.
    group = np.full(len(base), -1)
    group[: sum(sizes)] = np.repeat(np.arange(len(sizes)), sizes)
    group[-len(extra) :] = extra + len(sizes)
    dc = fit["dc"] - base
    # Subtraímos a cor de partida a RGB e DC. Os nove coeficientes angulares já exprimem variações de cor.
    delta = np.column_stack((fit["rgb"] - base, dc, fit["sh"].reshape(-1, 9)))
    valid = (delta != 0).any(1)
    for k in np.unique(group):
        if k >= 0:
            rows = valid & (group == k)
            delta[rows] = filter_residual(model["means"][rows], base[rows], model["scales_m"][rows], delta[rows])
    # Arredondamos os termos direcionais a 16 bits antes de combinar as amostras na versão leve.
    dc = (base + delta[:, 3:6]).clip(0, 1)
    sh = delta[:, 6:].reshape(-1, 3, 3).astype("f2")
    np.savez_compressed(destination, rgb=np.clip(base + delta[:, :3], 0, 1), dc=dc, sh=sh)
    return np.column_stack((dc, sh.reshape(-1, 9)))


def compact(model, panels):
    """Merge only compatible samples inside a panel. Keep all residual points separate."""
    seed, area = panels["seed"], panels["area"]
    blocks = []
    start = 0
    for size in panels["sizes"]:
        region = slice(start, start + size)
        blocks.append(simplify(subset(model, region), seed[region], area[region], panels["pitch"].item()))
        start += size
    # A simplificação termina no último painel original. Os detalhes e as extensões seguem intactos.
    blocks.append(subset(model, slice(start, None)))
    return concat(blocks)


def write_ply(path, model):
    n = len(model["means"])
    opacity = model["opacities"]
    scales = model["scales_m"]
    # O formato guarda o logit da opacidade e o logaritmo das escalas. Estes limites evitam infinitos.
    if not ((opacity > 0) & (opacity < 1)).all() or not (scales > 0).all():
        raise ValueError("Invalid opacity or Gaussian scale")
    rotations = model["quats_wxyz"]
    np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-5)
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    for key, width in [("f_dc", 3), ("f_rest", 9), ("opacity", 1), ("scale", 3), ("rot", 4)]:
        fields.extend([key] if width == 1 else [f"{key}_{i}" for i in range(width)])
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += ["property float " + k for k in fields] + ["end_header", ""]
    with path.open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        for i in range(0, n, 100000):
            s = slice(i, i + 100000)
            colors = model["appearance"][s]
            # O leitor recupera a cor constante somando 0,5 ao termo de grau zero multiplicado por Y₀⁰.
            dc = (colors[:, :3] - 0.5) / 0.28209479177387814
            # O treino agrupa por função de base. O PLY guarda três coeficientes por canal, na ordem R, G, B.
            rest = colors[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
            a = opacity[s]
            xyz = model["means"][s]
            # As normais ficam a zero. Os quaterniões (w, x, y, z) definem a orientação das gaussianas.
            row = np.column_stack(
                (xyz, np.zeros_like(xyz), dc, rest, np.log(a) - np.log1p(-a), np.log(scales[s]), rotations[s])
            )
            if not np.isfinite(row).all():
                raise ValueError("Non-finite splat")
            row.astype("<f4", copy=False).tofile(stream)


ROAD_DESCRIPTION = "Oeiras photometric road, locally smoothed grade. See estimated.png for inferred lane material."


def road_glb(grid, cells, img, dest, description=ROAD_DESCRIPTION):
    """Split the accepted 8 cells/m, 6 texels/cell strip into 50 m tiles."""
    if img is None or img.shape[:2] != tuple(6 * n for n in cells.shape):
        raise ValueError("Road texture and support dimensions disagree")
    tiles = []
    for x in range(0, cells.shape[1], 400):
        stop = min(x + 400, cells.shape[1])
        ids = indices(cells[:, x:stop])
        if len(ids):
            # Troços adjacentes partilham a última coluna de vértices, mas usam faixas distintas da textura.
            tiles.append((f"road-{x // 8}", grid[:, x : stop + 1], ids, img[:, x * 6 : stop * 6]))
    glb(tiles, dest, description=description)
    return sum(len(tile[2]) // 3 for tile in tiles)


def rebuild(inputs, out):
    with np.load(inputs / "walls.npz") as data:
        model = dict(data)
    # Os dois PLY partem das mesmas cores filtradas. Só a versão leve agrupa gaussianas compatíveis.
    with np.load(inputs / "panels.npz") as panels, np.load(inputs / "fit.npz") as fit:
        model["appearance"] = appearance(model, panels, fit, out / "finalsh.npz")
        write_ply(out / "finalsh.ply", model)
        write_ply(out / "lightsh.ply", compact(model, panels))
    with np.load(inputs / "surface.npz") as ground:
        image = cv2.imread(str(inputs / "texture.png"), cv2.IMREAD_COLOR)
        road_glb(ground["grid"], ground["cells"], image, out / "road-study.glb")


def prepare():
    d = Path("results/derived-inputs")
    d.mkdir(parents=True, exist_ok=False)
    meta = read(MAP / "fine.json")
    walls = [m["samples"] for k, m in meta["panels"].items() if k.startswith("wall-")]
    i = np.load(STREET / "indices.npy")
    with np.load(STREET / "proposal.npz") as ext, np.load(MAP / "fine.npz") as a:
        # As posições e áreas originais definem a grelha de simplificação, mesmo após o ajuste dos centros.
        sl = slice(meta["road"], None)
        np.savez_compressed(
            d / "panels.npz",
            seed=a["xyz"][sl],
            area=a["scale"][sl, :2].prod(1),
            pitch=meta["pitch_m"],
            sizes=np.array(walls),
            extensions=ext["panel"][i],
        )
    shutil.copyfile(STREET / "full-complete.npz", d / "walls.npz")
    shutil.copyfile(FINISH / "mix/appearance.npz", d / "fit.npz")
    for name in ("surface.npz", "texture.png", "estimated.png"):
        shutil.copyfile(STUDY / name, d / name)


EXPECTED = {
    "lightsh.ply": "7b1d091d59bc2f761831a9458b12405c7a14b0de46dcf880d40c4488472b7d82",
    "finalsh.ply": "aff60c52579f5e6841cb94777e60496b7bced715bbbc91c5399aa6439bc7251d",
    "road-study.glb": "f50c8b58ddce1016f12b3163228b5ad183bf5229b35243413f186ecbe4607195",
    "finalsh.npz": "f470e59444e1d7021927a10ab12c26203fb1b7afb85813a37c247dba21f4d99b",
}


def run(root):

    if not (root / "inputs/fit.npz").is_file():
        raise SystemExit("Extract the demo package alongside the code to supply CODE/inputs.")
    out = root / "results/rebuilt"
    out.mkdir(parents=True, exist_ok=True)
    rebuild(root / "inputs", out)
    # Comparamos os resumos SHA-256 dos quatro ficheiros reconstruídos com os da entrega.
    actual = {name: digest(out / name) for name in EXPECTED}
    save_json(out / "sha256.json", actual)
    for name in actual:
        print(name, actual[name], "OK" if actual[name] == EXPECTED[name] else "DIFFERS")
    if actual != EXPECTED:
        raise SystemExit("Byte mismatch. Check inputs and library versions. The demo is unchanged.")
    print("Verified the rebuilt map, coefficients and road in", out)


# A demonstração lê os ficheiros do visualizador diretamente de viewer/. Aqui reunimos os dados da cena.
MODELS = {"lightsh": ("Rua · cor angular suave", 931594), "finalsh": ("Rua · detalhe angular", 1422471)}
ASSETS = (
    "spark.js",
    "Spark-LICENSE",
    "sedan.glb",
    "suv.glb",
    "boxtruck.glb",
    "motorcycle.glb",
    "bus.glb",
    "bicycle.glb",
    "scene/ego/CREDITS.md",
    "scene/full/cloud.bin",
)


def pack_demo(web, target):
    """Select the accepted models and only the observation files the replay references."""
    timeline = read(web / "scene/full/timeline.json")
    selection = {}
    files = set(ASSETS)
    for name, (label, count) in MODELS.items():
        model = timeline["gaussians"][name]
        file = Path("scene") / model["file"]
        if model["count"] != count:
            raise ValueError(f"{name} does not match the final export")
        selection[name] = dict(model, label=label)
        files.add(str(file))
    # As referências na cronologia devem apontar apenas para os dois modelos que vão acompanhar a entrega.
    timeline["gaussians"] = selection
    timeline["gaussianMap"]["models"] = list(selection)
    timeline["gaussianMap"]["street"] = list(selection)
    timeline["hybrid"]["default"] = "lightsh"
    timeline["presentation"] = {"road": timeline["presentation"]["road"]}
    for obsolete in ["mesh", "detailCount", "surfaces"]:
        timeline.pop(obsolete, None)
    timeline["native"].pop("road", None)
    for item in (timeline["ego_model"], timeline["semantic"], timeline["presentation"]["road"]):
        files.add("scene/" + item)
    # Uma vista pode estar incompleta. Copiamos apenas as imagens e máscaras referidas nessa observação.
    for frame in timeline["frames"]:
        for view in frame["views"].values():
            for kind in ("raw", "rectified", "valid", "instances"):
                if kind in view:
                    files.add("scene/" + view[kind])
    for library in ("three", "addons"):
        files.update(str(f.relative_to(web)) for f in (web / library).rglob("*") if f.is_file())
    # Validamos a lista de caminhos e as versões dos modelos antes de criar a pasta de destino.
    for name in files:
        if Path(name).is_absolute() or ".." in Path(name).parts or not (web / name).is_file():
            raise ValueError(f"Invalid demonstration resource {name}")
    for key in ("lightsh.ply", "finalsh.ply", "road-study.glb"):
        if digest(web / "scene/full" / key) != EXPECTED[key]:
            raise ValueError(f"Unexpected accepted asset {key}")
    target.mkdir(parents=True, exist_ok=False)
    for name in sorted(files):
        destination = target / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(web / name, destination)
    save_json(target / "scene/full/timeline.json", timeline, compact=True)
    print(f"Packaged {len(files) + 1} files in {target}")
