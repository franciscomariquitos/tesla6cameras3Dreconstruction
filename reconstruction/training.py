"""Constrained Gaussian fitting and evaluation of view-dependent appearance.

The base fit uses gsplat on CUDA to render the initial scene from calibrated
camera poses. It bounds changes to Gaussian centres, scales, opacity and colour
while preserving orientation. The objective combines masked photometric and
structural errors with penalties for depth changes and loss of coverage.
Structural similarity uses only windows with complete valid support.

Later stages test proposed facade extensions against training views and estimate
their colours. With geometry fixed, the appearance experiment compares a single
RGB colour per Gaussian with a first-order spherical harmonic model. The
mixed-resolution stage incorporates selected higher-resolution views. Evaluation
compares the fitted representations on reserved exposures, and the saved
coefficients feed the CPU export.
"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from shared.cameras import (
    SIZE,
    TRAIN_CAMERAS,
    camera,
    homogeneous_pixels,
    observations,
    rectification,
    rectify,
    render_camera,
    sampling_grid,
)
from reconstruction.gaussians import PATCH_OPACITY, PATCH_SCALE, regularized_model, selected, time_span, vote_colours
from scipy.spatial import cKDTree
from shared.utils import FINISH, MAP, ROOT, STREET, binary, digest, masked_image, read, save_image, save_json


# A referência de contraste é a fotografia original. Suavizamos a correção de cor aprendida em cada painel.
def smooth_offset(points, residual, weights, road):
    """Normalized convolution of the learned RGB offset, in metres in the panel."""
    if road:
        # A estrada já está parametrizada em planta. Nas fachadas precisamos de incluir a altura.
        uv = points[:, :2]
    else:
        # O vetor próprio de maior variância em XY dá a direção horizontal dominante da parede.
        xy = points[:, :2].astype(float)
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        uv = np.column_stack((xy @ axis, points[:, 2]))
    cell = 0.045
    ij = np.rint((uv - uv.min(0)) / cell).astype(int)
    shape = tuple(ij.max(0) + 1)
    # Os três primeiros canais acumulam correções RGB ponderadas. O quarto soma os pesos de cada célula.
    grid = np.zeros((*shape, 4), "f")
    np.add.at(grid, tuple(ij.T), np.column_stack([residual * weights[:, None], weights]))
    # Dividimos pelo peso acumulado em cada vizinhança para que as células vazias não atenuem a correção.
    low = cv2.GaussianBlur(grid, (0, 0), (0.32 if road else 0.19) / cell, borderType=cv2.BORDER_CONSTANT)[tuple(ij.T)]
    return low[:, :3] / np.maximum(low[:, 3:4], 1e-8)


def restore(seed, trained, meta):
    """Only RGB on the photographically supported initial panels may change here."""
    rgb = trained["rgb"].copy()
    i = 0
    # Os painéis ocupam blocos consecutivos, pela ordem usada ao criar fine.npz.
    # Os pontos de detalhe vêm depois destes blocos e conservam as cores do treino.
    for name, panel in meta["panels"].items():
        part = slice(i, i + panel["samples"])
        road = name.startswith("road-")
        if not (seed["kind"][part] == int(not road)).all():
            raise ValueError("Surface order differs from metadata")
        keep = seed["photo"][part]
        if keep.sum() >= 3:
            xy = seed["xyz"][part][keep]
            # A textura usa inteiros de 0 a 255, enquanto o treino trabalha no intervalo de 0 a 1.
            original = seed["rgb"][part][keep].astype("f") / 255
            delta = rgb[part][keep] - original
            # Quatro amostras a meio passo devem ter, em conjunto, o peso da célula que substituíram.
            area = seed["scale"][part][keep, :2].prod(1)
            smooth = smooth_offset(xy, delta, area, road)
            # Conservamos 15% da correção local para manter pormenores das marcas no chão e dos caixilhos.
            rgb[part][keep] = np.clip(original + 0.15 * delta + 0.85 * smooth, 0, 1)
        i = part.stop
    if i != meta["count"] or i != len(seed["xyz"]):
        raise ValueError("Wrong number of surface samples")
    return rgb


def regularize():
    meta = read(MAP / "fine.json")
    seed = dict(np.load(MAP / "fine.npz"))
    trained = dict(np.load(MAP / "final/trained.npz"))
    np.save(MAP / "regularized-rgb.npy", restore(seed, trained, meta))


# Ao duplicar a resolução, um centro (x, y) passa para o centro do bloco de 2 × 2, em (2x + 0,5, 2y + 0,5).
LARGE = (SIZE[0] * 2, SIZE[1] * 2)
SCALE = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])


def wall_samples():
    # Para localizar fachadas nas imagens usamos os painéis com fotografia e as extensões aceites.
    info = read(MAP / "fine.json")
    with np.load(MAP / "fine.npz") as seed:
        photo = seed["photo"][info["road"] :]
    with np.load(STREET / "full-complete.npz") as model:
        xyz, quat = model["means"], model["quats_wxyz"]
    # Entre os painéis iniciais e as extensões ficam os pontos de detalhe. Excluímo-los desta máscara.
    offset = len(xyz) - len(np.load(STREET / "indices.npy"))
    with np.load(MAP / "anchored.npz") as anchors:
        if offset != len(photo) + len(anchors["xyz"]):
            raise ValueError("Unexpected wall layout")
    use = np.r_[np.flatnonzero(photo), np.arange(offset, len(xyz))]
    xyz = xyz[use]
    w, x, y, z = quat[use].T
    # A normal corresponde ao eixo Z local rodado pelo quaternião, ou seja, à terceira coluna da rotação.
    normal = np.column_stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))
    return xyz, normal, cKDTree(xyz)


def aperture(walls, pose, k):
    """Approximate first wall support. The optimizer must still test rendered visibility."""
    xyz, normal, tree = walls
    center = pose[:3, 3]
    ids = np.asarray(tree.query_ball_point(center, 30, return_sorted=True), int)
    delta = xyz[ids] - center
    local = delta @ pose[:3, :3]
    z = local[:, 2]
    # Somamos meio píxel ao ponto principal para medir posições a partir da margem da imagem.
    xy = local[:, :2] @ k[:2, :2].T + z[:, None] * (k[:2, 2] + 0.5)
    visible = (z > 2) & (xy >= 0).all(1) & (xy < z[:, None] * LARGE).all(1)
    if not visible.any():
        return np.zeros(LARGE[::-1], "u1")
    ids, z, delta = ids[visible], z[visible], delta[visible]
    # Cada célula do mapa de profundidade representa um bloco de 4 × 4 píxeis.
    x, y = np.floor(xy[visible] / z[:, None] / 4).astype(int).T
    # O valor absoluto admite as duas orientações da normal. Em ângulos rasantes, um metro de parede
    # ocupa poucos píxeis e a fotografia deixa de resolver bem os pormenores.
    cosine = abs(np.einsum("ij,ij->i", normal[ids], delta)) / np.linalg.norm(delta, axis=1)
    keep = (cosine > 0.28) & (k[0, 0] * cosine / z > 22)
    depth = np.full((LARGE[1] // 4, LARGE[0] // 4), 100.0, "f")
    np.minimum.at(depth, (y, x), z)
    # Só interessam pontos perto da primeira superfície. A tolerância cresce com a profundidade.
    keep &= z < depth[y, x] + 0.125 + 0.006 * z
    # Projetamos um raio de 3,8 cm para fechar as falhas entre amostras espaçadas de 5,8 ou 6,5 cm.
    valid = np.zeros_like(depth, "u1")
    radius = np.clip(np.ceil(0.038 * k[0, 0] / z / 4), 1, 7)
    for r in range(1, 8):
        same = keep & (radius == r)
        if same.any():
            marks = np.zeros_like(valid)
            marks[y[same], x[same]] = 255
            valid |= cv2.dilate(marks, np.ones((2 * r + 1, 2 * r + 1), "u1"))
    # A erosão retira uma faixa no contorno, onde é mais fácil confundir a parede com o fundo.
    valid = cv2.erode(valid, np.ones((5, 5), "u1"))
    return cv2.resize(valid, LARGE, interpolation=cv2.INTER_NEAREST)


def mask_photo(image, allow, projection, support, previous):
    """Preserve native 4-neighbour mask validity and the frozen coarse exclusions."""
    bgr, keep = rectify(image, allow, projection)
    # A nova resolução conserva as exclusões da máscara antiga e restringe a imagem à zona das paredes.
    keep &= support & cv2.resize(previous, LARGE, interpolation=cv2.INTER_NEAREST)
    b, g, r = bgr.astype(np.int16).transpose(2, 0, 1)
    # Na parte superior da imagem retiramos o azul típico do céu e os reflexos quase brancos.
    upper = np.arange(LARGE[1])[:, None] < LARGE[1] * 0.52
    keep[upper & (((b > 127) & (b - r > 45) & (g - r > 32)) | ((r > 242) & (g > 242) & (b > 242)))] = 0
    keep = cv2.erode(keep, np.ones((7, 7), "u1"))
    bgr[keep == 0] = 0
    return bgr, keep


def extract(name, manifest, walls, dest, views):
    cam = camera(manifest["cameras"][name])
    k = SCALE @ rectification(cam)[0]
    projection = sampling_grid(cam, cam.maps(LARGE, k))
    old = {r["seq"]: r for r in views if r["camera"] == name and r["split"] == "train"}
    for f, image, native in observations(name, manifest, cam, training_only=True):
        row = old.pop(f["seq"])
        key = row["key"]
        # Os índices, os tempos de apresentação e as poses devem coincidir nas duas resoluções.
        if row["index"] != f["index"] or row["pts"] != f["pts"] or f["T_world_cam"] != row["T_world_cam"]:
            raise ValueError(f"Geometry mismatch {key}")
        np.testing.assert_allclose(k, SCALE @ row["K"], rtol=0, atol=1e-8)
        support = aperture(walls, np.asarray(row["T_world_cam"]), k)
        # Evitamos retificar uma imagem inteira se já houver poucos píxeis de fachada na projeção.
        if np.count_nonzero(support) < 65000:
            continue
        low = binary(MAP / f"validity/{key}.png", SIZE)
        native = cv2.erode(native, np.ones((13 if name == "front" else 7,) * 2, "u1"))
        photo, keep = mask_photo(image, native, projection, support, low)
        valid = np.count_nonzero(keep)
        if valid < 60000:
            continue
        target = cv2.imread(str(MAP / f"photos/{key}.png"))
        # Voltamos à resolução de referência para verificar o alinhamento. Só comparamos blocos
        # em que os quatro píxeis da imagem maior continuam válidos depois de aplicar a máscara.
        down = cv2.resize(photo, SIZE, interpolation=cv2.INTER_AREA)
        both = cv2.resize(keep, SIZE, interpolation=cv2.INTER_AREA) == 255
        mae = float(cv2.absdiff(down, target)[both].mean())
        if mae > 13 or not np.isfinite(mae):
            raise ValueError(f"{key} does not match the baseline {mae}")
        files = [dest / f"{folder}/{key}.png" for folder in ("photos", "validity")]
        for path, im in zip(files, [photo, keep], strict=True):
            save_image(path, im)
        data = dict(row, K=k.tolist(), width=LARGE[0], height=LARGE[1])
        yield dict(view=data, size=sum(p.stat().st_size for p in files), detail=rate(key, keep))
    if old:
        raise ValueError(f"Missing training frames in {name}")


def rate(key, mask):
    """Rank detail inside the valid mask on a common pixel grid."""
    gray = cv2.imread(str(MAP / f"photos/{key}.png"), 0)
    active = cv2.resize(mask, SIZE, interpolation=cv2.INTER_AREA) == 255
    # A erosão impede que o filtro de Sobel meça o contraste artificial junto à margem da máscara.
    valid = cv2.erode(active.astype("u1"), np.ones((5, 5), "u1")) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8)
    signal = np.hypot(gx[valid], gy[valid])
    if not len(signal):
        return 0.0
    # Limitamos o peso de arestas muito fortes. A raiz quarta dá alguma preferência a áreas válidas maiores.
    return float(np.minimum(signal, 28).mean() * len(signal) ** 0.25)


def rank(rows):
    # Escolhemos primeiro a imagem mais detalhada de cada câmara em cada segundo (36 unidades de seq).
    # Havendo espaço, juntamos outras vistas por ordem de detalhe. Os tempos de aquisição mantêm-se.
    rows = sorted(rows, key=lambda a: -a["detail"])
    primary, extra = [], []
    seen = set()
    for r in rows:
        k = r["view"]["camera"], r["view"]["seq"] // 36
        (extra if k in seen else primary).append(r)
        seen.add(k)
    return primary + extra


def check_cache(views, original):
    """Reject stale geometry, changed split, duplicates and accidental held-time inclusion."""
    refs = {r["key"]: r for r in original if r["split"] == "train"}
    # Reservar um instante para avaliação exclui do treino todas as câmaras nesse instante.
    held = {r["seq"] for r in original if r["split"] != "train"}
    if not views or len(views) != len({v["key"] for v in views}):
        raise ValueError("Missing or repeated views")
    for v in views:
        r = refs.get(v["key"])
        if r is None or v["seq"] in held or not r["knot"]:
            raise ValueError("Unexpected training capture")
        expected = dict(r, K=(SCALE @ r["K"]).tolist(), width=LARGE[0], height=LARGE[1])
        if v != expected:
            raise ValueError("Stale capture or changed calibration")


def resolution():
    """Select high-resolution observations within the accepted 122 MB budget."""
    cv2.setNumThreads(1)
    FINISH.mkdir(parents=True, exist_ok=True)
    dst = FINISH / "hi"
    if dst.exists():
        raise FileExistsError(dst)
    manifest = read(ROOT / "manifest.json")
    original = read(MAP / "views.json")
    walls = wall_samples()
    with TemporaryDirectory(dir=FINISH) as temp:
        cache = Path(temp)
        pool = [r for name in TRAIN_CAMERAS for r in extract(name, manifest, walls, cache, original)]
        check_cache([item["view"] for item in pool], original)
        # A pasta hi só ganha o nome definitivo depois de reunir as imagens, as máscaras e a lista de vistas.
        chosen = cache / "chosen"
        views = []
        size = 0
        for item in rank(pool):
            # Contamos os bytes dos dois PNG. Se uma vista ultrapassar o limite, tentamos a seguinte.
            if item["detail"] <= 0 or size + item["size"] > 122_000_000:
                continue
            row = item["view"]
            views.append(row)
            size += item["size"]
            for layer in ("photos", "validity"):
                path = Path(layer) / (row["key"] + ".png")
                (chosen / layer).mkdir(parents=True, exist_ok=True)
                (cache / path).rename(chosen / path)
        if not views:
            raise ValueError("No views meet the detail and size criteria")
        views.sort(key=lambda r: (r["seq"], r["camera"]))
        save_json(chosen / "views.json", views)
        chosen.rename(dst)


def full_windows(keep):
    # A erosão marca os centros cuja janela cabe toda na máscara. Fora da imagem assumimos validade zero.
    return cv2.erode(
        keep.astype(np.uint8), np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)


def supported_ssim(rgb, target, keep):
    """Gaussian-window RGB SSIM at centres with complete 11x11 support."""
    support = full_windows(keep)

    def smooth(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)

    # A média ponderada de cada produto permite obter variâncias e covariância locais
    # subtraindo o produto das médias. As constantes estabilizam o quociente nas zonas uniformes.
    x, y = smooth(rgb), smooth(target)
    xy = smooth(rgb * target) - x * y
    xx = smooth(rgb * rgb) - x * x
    yy = smooth(target * target) - y * y
    score = ((2 * x * y + 0.01**2) * (2 * xy + 0.03**2)) / ((x * x + y * y + 0.01**2) * (xx + yy + 0.03**2))
    return float(score[support].mean())


def supported_dssim(rgb, target, keep):
    """1 - SSIM using complete 11x11 windows. Mask before forming products."""
    # Na versão diferenciável, um único píxel excluído basta para invalidar a janela inteira.
    valid = F.max_pool2d((~keep)[None, None].float(), 11, stride=1)[0, 0] == 0
    x, y = [torch.where(keep[..., None], image, 0).permute(2, 0, 1) for image in (rgb, target)]
    # Empilhamos os cinco momentos dos três canais para aplicar a mesma convolução a todos.
    moments = torch.cat((x, y, x * x, y * y, x * y))[:, None]
    u = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = torch.softmax(-0.5 * (u / 1.5) ** 2, dim=0)
    # A gaussiana é separável. Duas passagens de 11 amostras dão o filtro de 11 × 11 sem preencher os bordos.
    horizontal = F.conv2d(moments, kernel[None, None, None, :])
    means = F.conv2d(horizontal, kernel[None, None, :, None])[:, 0]
    mx, my, xx, yy, xy = means.chunk(5)
    luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
    structure = (2 * (xy - mx * my) + 0.03**2) / (xx + yy - mx.square() - my.square() + 0.03**2)
    # A média é feita por canal e por janela válida. Se não sobrar nenhuma janela, o termo vale zero.
    return ((1 - luminance * structure) * valid).sum() / (3 * valid.sum().clamp_min(1))


def metrics(rgb, gt, mask):
    # Como a intensidade máxima é 1, o PSNR em decibéis é −10 × log10(erro quadrático médio).
    # Voltamos à escala de 0 a 255 ao apresentar o erro absoluto médio.
    error = (rgb.astype("f") - gt) / 255
    return {
        "pixels": int(mask.sum()),
        "mae": float(abs(error[mask]).mean() * 255),
        "psnr": float(-10 * np.log10(max(1e-12, (error[mask] ** 2).mean()))),
        "ssim": supported_ssim(rgb.astype("f") / 255, gt.astype("f") / 255, mask),
    }


# Na primeira fase, RGB+ED devolve a cor e a profundidade esperada de cada raio.
BACKGROUND = (0.66, 0.75, 0.81)
FIELDS = ("xyz", "scale", "quat", "rgb", "kind", "photo")
INPUTS = ("fine.npz", "anchored.npz")
MODEL_FIELDS = ("means", "quats_wxyz", "scales_m", "opacities", "rgb")


def render(values, cam, paired=False):
    from gsplat import rasterization

    view, k, w, h = cam
    img, a, info = rasterization(
        *values, view[None], k[None], w, h, packed=True, near_plane=0.01, render_mode="RGB" if paired else "RGB+ED"
    )
    alpha = a[0, :, :, 0]
    if paired:
        # As duas hipóteses de cor partilham a projeção e a opacidade. Cada uma ocupa três dos seis canais.
        if img.shape[-1] != 6:
            raise ValueError("Both colour fits must reach the renderer")
        return img[0], alpha
    return img[0, :, :, :3], alpha, img[0, :, :, 3], info


def frame(folder, row, device="cuda"):
    image, mask = masked_image(folder, row)
    return (
        render_camera(row, device),
        torch.as_tensor(image[:, :, ::-1].copy(), device=device),
        torch.as_tensor(mask == 255, device=device),
    )


def split_views(folder):
    rows = read(folder / "views.json")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    if (
        not train
        or not test
        or len(train) + len(test) != len(rows)
        # A separação é temporal. Duas câmaras podem ter chaves distintas e observar o mesmo instante.
        or {r["seq"] for r in train} & {r["seq"] for r in test}
        or len({r["key"] for r in rows}) != len(rows)
    ):
        raise ValueError("Training and comparison captures must be disjoint")
    return train, test


def fingerprint(folder):
    # Ao retomar o treino, a verificação abrange também o conteúdo de cada fotografia e da respetiva máscara.
    digest = hashlib.sha256()
    for name in (*INPUTS, "views.json"):
        digest.update((folder / name).read_bytes())
    for row in read(folder / "views.json"):
        for layer in ("photos", "validity"):
            digest.update((folder / layer / (row["key"] + ".png")).read_bytes())
    return digest.hexdigest()


def load(folder):
    src = [dict(np.load(folder / name)) for name in INPUTS]
    if np.any(src[0]["kind"] > 1) or np.any(src[1]["kind"] < 2):
        raise ValueError("Invalid source labels")
    xyz, scale, quat, rgb, kind, photo = [np.concatenate([s[k] for s in src]) for k in FIELDS]
    if not np.isfinite(xyz).all() or not (scale > 0).all() or not np.isfinite(scale).all():
        raise ValueError("Non-finite or degenerate seeds")
    np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-5)
    # Medimos o limite de deslocamento a partir da média das duas escalas tangenciais.
    width = scale[:, :2].mean(1)
    # A ordem das quatro entradas é estrada, fachada, detalhe de P1 e detalhe DA3.
    # Na estrada admitimos menos movimento. Nas zonas preenchidas sem fotografia a cor fica fixa.
    color_range = np.choose(kind, [0.065, 0.135, 0.18, 0.18]) * photo
    movement = np.choose(kind, [0.10, 0.35, 0.45, 0.45]) * width
    alpha = np.choose(kind, [0.92, 0.93, 0.34, 0.30])
    # Guardamos o logit da opacidade para que a sigmoide recupere o valor inicial quando delta é zero.
    return np.column_stack(
        [xyz, scale, quat, rgb / 255, np.log(alpha / (1 - alpha)), movement, color_range, kind]
    ).astype("f")


def parameters(base, delta):
    """Bound translation, axis scales, opacity and radiance without a camera-dependent color."""
    # Cada gaussiana tem dez correções livres. A tangente hiperbólica limita cada uma ao intervalo [−1, 1].
    p = delta.tanh()
    detail = (base[:, 16:17] >= 2).to(p.dtype)
    means = base[:, :3] + base[:, 14:15] * p[:, :3]
    # A exponencial mantém as escalas positivas e o fator adicional dá mais liberdade aos detalhes.
    scale = base[:, 3:6] * ((0.21 + 0.58 * detail) * p[:, 3:6]).exp()
    quat = base[:, 6:10]  # tangent planes and PCA orientation remain fixed
    rgb = (base[:, 10:13] + base[:, 15:16] * p[:, 6:9]).clamp(0, 1)
    opacity = (base[:, 13] + (0.75 + 3.25 * detail[:, 0]) * p[:, 9]).sigmoid()
    return means.contiguous(), quat.contiguous(), scale, opacity, rgb


def objective(rgb, alpha, z, gt, mask, ref):
    # A máscara de cobertura vem do modelo inicial. Assim, perder opacidade num píxel difícil não o
    # retira da função de custo e o céu fora do mapa não atrai as gaussianas próximas.
    support, ref_z = ref
    valid = mask & support
    target = gt.float() / 255
    # A cor já vem multiplicada pela opacidade acumulada. A fração restante do raio recebe a cor de fundo.
    pred = rgb + (1 - alpha[..., None]) * rgb.new_tensor(BACKGROUND)
    # Compensamos pequenas diferenças de exposição por imagem, apenas durante o treino.
    count = valid.sum().clamp_min(1)
    # O primeiro limite reduz a influência de erros extremos na média. O segundo limita a correção por canal.
    # Com detach, o gradiente da imagem não passa pelo cálculo desta média.
    bias = (valid[..., None] * (target - pred).detach().clamp(-0.15, 0.15)).sum((0, 1)) / count
    pred = pred + bias.clamp(-0.065, 0.065)
    mae = torch.where(valid[..., None], (pred - target).abs(), 0).sum() / (3 * count)
    structure = supported_dssim(pred, target, valid)
    # A profundidade de referência tem um mínimo de 1 m no denominador para limitar o peso das zonas próximas.
    dz = (z - ref_z).abs() / ref_z.clamp_min(1)
    # Além do desvio relativo em profundidade, penalizamos a perda de cobertura abaixo de 0,88.
    stability = torch.where(valid, dz.clamp_max(1) + (0.88 - alpha).relu(), 0).sum() / count
    return 0.8 * mae + 0.2 * structure + 0.14 * stability


@torch.no_grad()
def export(path, values):

    arrays = {k: v.cpu().numpy() for k, v in zip(MODEL_FIELDS, values, strict=True)}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise RuntimeError("Invalid learned parameters")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


# Ajuste da geometria e da cor do mapa inicial, antes de acrescentar as extensões das fachadas.
def fit_base(train, resume=False):
    """Fourteen permutations, one rate schedule across all 6,020 updates."""
    device, folder, out = "cuda", MAP, MAP / "final"
    out.mkdir(exist_ok=resume)
    epochs = 14
    digest = fingerprint(folder)
    base = torch.as_tensor(load(folder), device=device)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    # Cada época percorre todas as fotografias de treino uma vez. As vistas laterais e frontais
    # ajustam os mesmos parâmetros. A semente fixa permite reconstruir a ordem ao retomar o treino.
    order = np.concatenate([rng.permutation(len(train)) for _ in range(epochs)])
    delta = torch.nn.Parameter(torch.zeros((len(base), 10), device=device))
    optimizer = torch.optim.Adam([delta], lr=0.032, fused=True)
    state_path = out / "latest.pt"
    step = 0
    if resume:
        state = torch.load(state_path, weights_only=True, map_location=device)
        if state["data"] != digest or state["epochs"] != epochs:
            raise ValueError("Different inputs or schedule")
        step = state["step"]
        with torch.no_grad():
            delta.copy_(state["delta"])
        # O Adam usa médias móveis dos gradientes. Também precisamos delas para continuar no mesmo ponto.
        optimizer.load_state_dict(state["optimizer"])
        del state
    pairs = []
    with torch.no_grad():
        # Mesmo ao retomar, calculamos a cobertura e a profundidade de referência sem as correções aprendidas.
        seeds = parameters(base, torch.zeros_like(delta))
        for row in train:
            cam, img, mask = frame(folder, row, device)
            _, alpha, z, info = render(seeds, cam)
            # Calculamos uma única lista de candidatos por imagem. A margem permite que uma gaussiana
            # junto ao limite da imagem passe a contribuir após mudar de tamanho ou de posição.
            _, K, w, h = cam
            px, d = homogeneous_pixels(base[:, :3], cam)
            margin = 12 * base[:, 3:6].amax(1) * K[:2, :2].max() + 5 * d.abs()
            visible = (
                (d > -base[:, 14] * 2)
                & (px[:, 0] > -margin)
                & (px[:, 0] < w * d + margin)
                & (px[:, 1] > -margin)
                & (px[:, 1] < h * d + margin)
            )
            # Incluímos sempre os índices que o renderizador encontrou na projeção inicial.
            visible[info["gaussian_ids"].long()] = True
            ids = torch.where(visible)[0].int()
            # Guardar a profundidade em float16 reduz para metade a memória usada face a float32.
            support = alpha > 0.62
            pairs.append((cam, img, mask, (support, z.half().clone()), ids))
        del seeds
    losses = []
    for i in range(step, len(order)):
        idx = order[i]
        cam, target, mask, ref, ids = pairs[idx]
        # A taxa de aprendizagem diminui ao longo do treino sem reiniciar no início de cada época.
        optimizer.param_groups[0]["lr"] = 0.032 * (0.16 ** (i / len(order)))
        optimizer.zero_grad(set_to_none=True)
        # Só projetamos os candidatos desta vista. O gradiente é calculado nas linhas correspondentes de delta.
        local = delta.index_select(0, ids)
        values = parameters(base.index_select(0, ids), local)
        rgb, alpha, z, _ = render(values, cam)
        loss = objective(rgb, alpha, z, target, mask, ref)
        # A penalização quadrática atua antes da tangente hiperbólica e desencoraja correções extremas.
        loss = loss + 0.003 * local.square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
        step = i + 1
        if step % 100 == 0 or step % len(train) == 0:
            avg = torch.stack(losses).mean().item()
            losses.clear()
            if not np.isfinite(avg) or torch.cuda.max_memory_reserved() >> 20 > 9500:
                raise RuntimeError(f"Loss or memory outside budget at {step}")
        # Guardamos o estado de quatro em quatro épocas e no fim, incluindo o passo já concluído.
        if step % (len(train) * 4) == 0 or step == len(order):
            tmp = state_path.with_suffix(".part")
            torch.save(
                dict(data=digest, epochs=epochs, step=step, delta=delta.detach(), optimizer=optimizer.state_dict()), tmp
            )
            tmp.replace(state_path)
    with torch.no_grad():
        export(out / "trained.npz", parameters(base, delta))
    regularize()


# Escolha das cores das extensões a partir das fotografias de treino.
def params(src, colors=None):
    xyz = torch.as_tensor(src["xyz"], device="cuda")
    quat = torch.as_tensor(src["quat"], device="cuda")
    if colors is None:
        # Na primeira projeção só interessam a profundidade e a opacidade. A cor virá das imagens.
        colors = torch.zeros_like(xyz)
    return (
        xyz,
        quat,
        xyz.new_tensor(PATCH_SCALE).repeat(len(xyz), 1),
        xyz.new_full((len(xyz),), PATCH_OPACITY),
        colors,
    )


def original():
    data = regularized_model()
    return tuple(torch.as_tensor(data[k], device="cuda", dtype=torch.float32) for k in MODEL_FIELDS)


def project(rows, folder, old, src):
    patch = params(src)
    normal = torch.as_tensor(src["normal"], device="cuda")
    xyz = patch[0]
    samples = []
    for j, row in enumerate(rows):
        cam, gt, valid = frame(folder, row, "cuda")
        _, k, w, h = cam
        uv, z = homogeneous_pixels(xyz, cam)
        uv = (uv[:, :2] / z[:, None]).long()
        x, y = uv.T
        ok = (z > 1) & (z < 44) & (x > 4) & (y > 4) & (x < w - 4) & (y < h - 4)
        ids = torch.where(ok)[0]
        if len(ids) < 12:
            continue
        x, y = uv[ids].T
        # Projetamos separadamente a cena existente e as propostas. Assim conseguimos distinguir
        # uma oclusão pela rua já reconstruída de uma oclusão entre as próprias extensões.
        _, alpha, prior, _ = render(old, cam)
        _, _, depth, _ = render(patch, cam)
        direction = xyz[ids] - xyz.new_tensor(np.asarray(row["T_world_cam"])[:3, 3])
        distance = direction.norm(dim=1)
        cos = (direction * normal[ids]).sum(1).abs() / distance
        tolerance = 0.125 + 0.006 * distance
        # Excluímos vistas rasantes e pontos afastados da profundidade média das extensões neste píxel.
        mask = valid[y, x] & (cos > 0.14) & ((z[ids] - depth[y, x]).abs() < tolerance)
        # Se a cobertura do mapa antigo atingir 40%, só toleramos até 8,5 cm de desvio para trás.
        mask &= (alpha[y, x] < 0.4) | (z[ids] < prior[y, x] + 0.085)
        rgb = gt[y, x]
        r, g, b = rgb.float().T
        # Rejeitamos possíveis amostras do céu na zona superior da fotografia.
        mask &= ~((b > 127) & (b - r > 45) & (g - r > 32) & (y < h * 0.52))
        edge = torch.stack([x, y, w - x, h - y]).amin(0).float()
        # Damos mais peso a vistas próximas e de frente para a parede, sobretudo no centro da imagem.
        quality = (edge / 52).clamp(0.05, 1) * cos**1.5 * k[0, 0] / distance.clamp_min(3)
        samples.append((ids[mask].int(), rgb[mask], quality[mask], torch.full_like(x[mask], j, dtype=torch.int32)))
    return [torch.cat(a).cpu().numpy() for a in zip(*samples)]


def consensus(samples, n, rows):
    ids, photo, score, frame_ids = samples
    median, counts = vote_colours(ids, photo, np.zeros((n, 3), "f"))
    error = np.abs(photo - median[ids]).mean(1)
    agree = error <= 42
    # Dentro da tolerância, o peso diminui à medida que a cor se afasta da mediana.
    weight = np.where(agree, score / (1 + (error / 29) ** 2), 0.0)
    quality = np.zeros(n, "f")
    np.maximum.at(quality, ids, weight)
    chosen = (weight > 0) & (weight == quality[ids])
    source = np.full(n, -1, "i4")
    # A melhor fotografia fornece a maior parte da cor para preservar o detalhe. A mediana contribui com 22%.
    rgb = median.copy()
    rgb[ids[chosen]] = photo[chosen]
    source[ids[chosen]] = frame_ids[chosen]
    # Duas câmaras simultâneas contam como um único instante. Exigimos uma separação mínima de 12 em seq.
    seq = np.array([r["seq"] for r in rows])[frame_ids[agree]]
    span = time_span(ids[agree], seq, n)
    return {
        "rgb": np.rint(0.78 * rgb + 0.22 * median).astype("u1"),
        "source": source,
        "quality": quality,
        "count": counts,
        "repeat": span >= 12,
    }


def colour_epochs(pairs, delta, loss_for_view, epochs, rate, patches=False):
    """Both colour fits keep geometry fixed and visit each supported view once per epoch."""
    if not pairs:
        raise ValueError("No supported wall pixels")
    opt = torch.optim.Adam([delta], lr=rate, fused=None if patches else True)
    rng = np.random.default_rng(42)
    for epoch in range(epochs):
        decay = 0.18 ** (epoch / epochs) if patches else 0.24 ** (epoch / max(1, epochs - 1))
        opt.param_groups[0]["lr"] = rate * decay
        losses = []
        for idx in rng.permutation(len(pairs)):
            opt.zero_grad(set_to_none=True)
            # A penalização conta para a otimização. A média apresentada inclui só os erros das imagens.
            data, prior = loss_for_view(pairs[idx], epoch)
            loss = data.sum() + prior
            loss.backward()
            opt.step()
            losses.append(data.detach())
        average = torch.stack(losses).mean(0)
        if (
            not torch.isfinite(average).all()
            or not torch.isfinite(delta).all()
            or torch.cuda.max_memory_reserved() >> 20 > 9000
        ):
            raise ValueError("Unstable appearance fit")
        print(f"Epoch {epoch + 1} ({len(pairs)} views)", average.tolist())
        yield epoch + 1


def fit_extensions(rows):
    folder, out, old = MAP, STREET, original()
    data = selected()
    rgb = torch.as_tensor(data["rgb"], device="cuda").float() / 255
    base = params(data, rgb)
    pairs = []
    for row in rows:
        cam, target, keep = frame(folder, row, "cuda")
        with torch.no_grad():
            _, alpha, z, _ = render(base, cam)
            if (alpha > 0.70).sum().item() < 180:
                continue
            _, covered, z0, _ = render(old, cam)
            # A máscara pode ser calculada uma única vez porque só vamos alterar a cor das extensões.
            good = keep & (alpha > 0.7) & ((covered < 0.4) | (z < z0 + 0.05))
            if good.sum().item() < 180:
                continue
            pairs.append((cam, good, target))
    delta = torch.nn.Parameter(torch.zeros_like(rgb))

    def loss_for_view(pair, epoch):
        cam, good, target = pair
        appearance = (rgb + 0.155 * delta.tanh()).clamp(0, 1)
        pred, alpha, _, _ = render((*base[:-1], appearance), cam)
        # Dividimos por alfa para comparar a cor da superfície com a fotografia sem a contribuição do fundo.
        error = pred[good] / alpha[good][:, None] - target[good].float() / 255
        return error.abs().mean(), 0.006 * delta.square().mean()

    for _ in colour_epochs(pairs, delta, loss_for_view, 5, 0.025, patches=True):
        with torch.no_grad():
            np.save(out / "colors.npy", (rgb + 0.155 * delta.tanh()).clamp(0, 1).cpu().numpy())


# Comparação entre cor fixa e harmónicas esféricas de grau 1 na mesma geometria.
FLOOR = 1056525
COUNT = 1422471
C1 = 0.4886025119029199
ACCEPTED = {
    MAP / "views.json": "01a7be415306a51833fc0a19ee82acc35fa00617adb977d651076796f3b47e90",
    MAP / "regularized-rgb.npy": "62ad4de3b4954a5d7719e3d7001bbae7b256d08dbc0e1c8a3b0caf1f18adf301",
    MAP / "final/trained.npz": "98384a158aa83e9d788f7bae9f054741672cdbbe7b168760dc1089afb3004c52",
    STREET / "colors.npy": "52273e95191c337c73873d461464a6aed5cf94e9640d0b2e42e38c050c54d7b0",
    STREET / "indices.npy": "fb5adabe224f18c586d980de69c4f8537902fc72eba0899f5fdac6b1ea0b7a55",
}


def scene():
    for path, expected in ACCEPTED.items():
        if digest(path) != expected:
            raise ValueError(f"Different source {path}")
    base = original()
    extra = params(selected(), torch.tensor(np.load(STREET / "colors.npy"), device="cuda"))
    # As primeiras FLOOR gaussianas representam a estrada. Mantemo-las separadas para testar oclusões.
    walls = tuple(torch.cat([a[FLOOR:], b]) for a, b in zip(base, extra, strict=True))
    with np.load(MAP / "fine.npz") as seed:
        photo = torch.ones((COUNT, 1), device="cuda")
        # As zonas preenchidas dos painéis originais ficam com peso zero. Detalhes e extensões já passaram
        # a seleção fotográfica e começam com peso um.
        ok = seed["photo"][FLOOR:]
        photo[: len(ok), 0] = torch.as_tensor(ok, device="cuda")
    if len(walls[0]) != COUNT:
        raise ValueError("Unexpected wall population")
    return walls, tuple(x[:FLOOR] for x in base), photo


def basis(xyz, eye):
    """Real SH l=1, m=-1,0,1 in the world frame. Direction is camera to splat."""
    x, y, z = torch.nn.functional.normalize(xyz - eye, dim=1).unbind(1)
    # A ordem e os sinais das três funções de base têm de coincidir com os do leitor de PLY.
    return C1 * torch.stack((-y, z, -x), 1)


def coefficients(rgb, delta, photo):
    """One view-independent control and an independent SH fit, both relative to the same RGB."""
    # Cada modelo aprende o seu próprio termo constante. Os últimos nove valores dão três coeficientes
    # angulares por canal RGB. Onde photo vale zero, a cor de partida mantém-se em ambos os modelos.
    static = (rgb + 0.21 * photo * delta[:, :3].tanh()).clamp(0, 1)
    dc = (rgb + 0.21 * photo * delta[:, 3:6].tanh()).clamp(0, 1)
    sh = delta[:, 6:].reshape(-1, 3, 3)
    # A base tem norma C1. Ao limitar a norma de cada coluna a 0,10/C1, a parcela angular de cada
    # canal fica limitada a 0,10 em qualquer direção, incluindo as que ficaram de fora do treino.
    sh = sh * (photo * (0.10 / C1))[:, :, None] / (1 + sh.square().sum(1, keepdim=True)).sqrt()
    return static, dc, sh


def shade(dc, sh, coeff):
    return (dc + (sh * coeff[:, :, None]).sum(1)).clamp(0, 1)


@torch.no_grad()
def prepare(row, folder, walls, floor):
    cam, target, keep = frame(folder, row, "cuda")
    color, a, z, info = render(walls, cam)
    _, ground, d, _ = render(floor, cam)
    # A estrada em gaussianas só serve para detetar oclusões. Na demonstração é substituída pela malha.
    mask = keep & (a > 0.90) & (z > 1) & (z < 38) & ((ground < 0.35) | (z < d - 0.12))
    mask &= torch.isfinite(z)
    # Com a geometria fixa podemos reutilizar os índices visíveis em todas as épocas.
    ids = info["gaussian_ids"].int().sort().values
    eye = walls[0].new_tensor(np.asarray(row["T_world_cam"])[:3, 3])
    return cam, target, mask, ids, eye, color, a


def loss_pair(pred, target, mask):
    """Same robust intensity and finite differences for both versions, fully masked."""
    # Repetimos a imagem de referência para comparar em paralelo os dois grupos de três canais.
    residual = pred - target.repeat(1, 1, 2)
    valid = mask[..., None]
    count = mask.sum().clamp_min(1)
    sums = (residual.abs() * valid).sum((0, 1))
    for axis in (0, 1):
        a, b = (slice(1, None), slice(None, -1)) if axis == 0 else (np.s_[:, 1:], np.s_[:, :-1])
        # Os dois píxeis têm de ser válidos para que o limite da máscara não crie um contorno artificial.
        edge = mask[a] & mask[b]
        sums = sums + 0.20 * ((residual[a] - residual[b]).abs() * edge[..., None]).sum((0, 1))
    return sums.reshape(2, 3).mean(1) / count


def patch_loss(pred, target, keep, center, size=192):
    """Compare local structure on identical crops using only fully supported 11x11 windows."""
    # Perto dos bordos deslocamos o recorte para dentro da imagem. Os dois modelos recebem a mesma região.
    y, x = (int(np.clip(i - size // 2, 0, max(0, n - size))) for i, n in zip(center, keep.shape, strict=True))
    area = np.s_[y : y + size, x : x + size]
    return torch.stack([supported_dssim(c, target[area], keep[area]) for c in pred[area].chunk(2, -1)])


@torch.no_grad()
def evaluate(rows, walls, floor, photo, delta, out, tag, fitted=None):
    report = {}
    for row in rows:
        cam, target, mask, ids, eye, base, alpha = prepare(row, MAP, walls, floor)
        if mask.sum().item() < 800 or not full_windows(mask.cpu().numpy()).any():
            continue
        means, q, scales, opa, rgb = [v.index_select(0, ids) for v in walls]
        if fitted is None:
            static, dc, sh = coefficients(rgb, delta.index_select(0, ids), photo.index_select(0, ids))
        else:
            static, dc, sh = (v.index_select(0, ids) for v in fitted)
        angles = shade(dc, sh, basis(means, eye))
        color, a = render((means, q, scales, opa, torch.cat([static, angles], 1)), cam, paired=True)
        # A opacidade tem de coincidir com a da cena completa para que a comparação use a mesma geometria.
        if (alpha - a).abs().max() > 0.001:
            raise ValueError("Opacity mismatch")
        keep = mask.cpu().numpy()
        gt = target.cpu().numpy()
        item = {}
        pics = [np.where(keep[..., None], gt, 100).astype("u1")]
        # Comparamos a cor de partida, o ajuste RGB e o ajuste angular na mesma máscara e em 8 bits por canal.
        for name, c in zip(("current", "rgb", "sh"), (base, *color.chunk(2, -1)), strict=True):
            rgb = (c / alpha.clamp_min(0.01)[..., None]).clamp(0, 1)
            img = (255 * rgb).round().byte().cpu().numpy()
            item[name] = metrics(img, gt, keep)
            pics.append(np.where(keep[..., None], img, 100).astype("u1"))
        report[row["key"]] = item
        if row["seq"] in (80245, 80569, 80623, 80731, 80749, 81325, 81775):
            save_image(out / tag / (row["key"] + ".jpg"), np.hstack(pics)[..., ::-1], 95)
    save_json(out / (tag + ".json"), report)
    for method in ("current", "rgb", "sh"):
        # Cada vista tem o mesmo peso na média final, independentemente do número de píxeis válidos.
        values = [[r[method][k] for k in ("mae", "psnr", "ssim")] for r in report.values()]
        print(tag, method, len(values), np.mean(values, axis=0), flush=True)


def appearance(step, train_rows, test):
    """The mixed fit starts from the five-epoch base. Score reads the exported coefficients."""
    out = FINISH / {"appearance": "base", "mix": "mix", "score": "finaleval"}[step]
    out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.78)
    walls, floor, photo = scene()
    if step == "score":
        # A avaliação final usa os coeficientes exportados após a filtragem e a conversão dos termos SH para float16.
        with np.load("results/rebuilt/finalsh.npz") as data:
            fitted = tuple(torch.as_tensor(data[k], device="cuda", dtype=torch.float32) for k in ("rgb", "dc", "sh"))
        return evaluate(test, walls, floor, photo, None, out, "score", fitted)
    mixed = step == "mix"
    epochs, rate = (4, 0.011) if mixed else (5, 0.033)
    samples = [(row, MAP) for row in train_rows]
    if mixed:
        hi = FINISH / "hi"
        rows = read(hi / "views.json")
        check_cache(rows, train_rows)
        # A fase mista combina as imagens originais com as vistas selecionadas em alta resolução.
        samples = [(row, hi) for row in rows] + samples
    pairs = []
    for row, source in samples:
        cam, gt, mask, ids, eye, _, _ = prepare(row, source, walls, floor)
        if mask.sum().item() < 3000:
            continue
        centers = None
        if mixed:
            pixels = mask.nonzero()
            # Um recorte por época permite avaliar a estrutura local sem processar toda a imagem.
            indices = torch.randint(len(pixels), (epochs,), device=mask.device)
            centers = pixels[indices].cpu().numpy()
        pairs.append((cam, gt, mask, ids, eye, centers))
    delta = torch.nn.Parameter(torch.zeros((COUNT, 15), device="cuda"))
    if mixed:
        with torch.no_grad():
            # A fase mista continua a partir das correções das cinco épocas iniciais, com um novo otimizador.
            delta.copy_(torch.from_numpy(np.load(FINISH / "base/delta.npy")))

    def loss_for_view(pair, epoch):
        cam, gt, keep, ids, eye, centers = pair
        means, q, scales, opa, rgb = [v.index_select(0, ids) for v in walls]
        local = delta.index_select(0, ids)
        static, dc, sh = coefficients(rgb, local, photo.index_select(0, ids))
        angles = shade(dc, sh, basis(means, eye))
        pred, a = render((means, q, scales, opa, torch.cat([static, angles], 1)), cam, paired=True)
        pred = pred / a.clamp_min(0.1)[..., None]
        target = gt.float() / 255
        losses = loss_pair(pred, target, keep)
        if mixed:
            losses = losses + 0.18 * patch_loss(pred, target, keep, centers[epoch])
        # Penalizamos um pouco mais a dependência angular para evitar ajustar em excesso uma vista particular.
        prior = 0.004 * local[:, :6].square().mean() + 0.006 * local[:, 6:].square().mean()
        return losses, prior

    for epoch in colour_epochs(pairs, delta, loss_for_view, epochs, rate):
        tmp = out / "temp.npy"
        np.save(tmp, delta.detach().cpu().numpy())
        tmp.replace(out / "delta.npy")
        if epoch in (2, epochs):
            evaluate(test, walls, floor, photo, delta, out, f"epoch{epoch}")
    with torch.no_grad():
        static, dc, sh = coefficients(walls[-1], delta, photo)
        np.savez_compressed(
            out / "appearance.npz", rgb=static.cpu().numpy(), dc=dc.cpu().numpy(), sh=sh.half().cpu().numpy()
        )


def train(step, resume=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The offline fits and score require CUDA and gsplat 1.5.3.")
    rows, test = split_views(MAP)
    if step == "base":
        fit_base(rows, resume)
    elif step == "project":
        with torch.no_grad():
            path = STREET / "proposal.npz"
            src = dict(np.load(path))
            # A votação usa apenas imagens de treino. O resumo fica associado à versão exata das propostas.
            samples = project(rows, MAP, original(), src)
            result = consensus(samples, len(src["xyz"]), rows)
            np.savez_compressed(STREET / "votes.npz", **result, sha256=digest(path))
    elif step == "extensions":
        fit_extensions(rows)
    else:
        appearance(step, rows, test)
