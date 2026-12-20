"""Metric vehicle trajectories and track association in the Oeiras replay.

Each observation combines a native image detection, the calibrated camera pose at
the exposure time and a local road plane. A ground-contact estimate helps
initialise an upright cuboid. The fit projects all eight corners into the original
image and compares the resulting bounding box with the detection.

The estimator tests stationary and constant-velocity models, with a cubic spline
option for longer manoeuvres. Physical constraints and intersection over union on
withheld observations guide selection. Ambiguous tracks remain unclassified.

Consistent stationary tracks from different cameras can share one centre. Moving
tracks can be linked after a gap in the same camera while the missing interval
remains explicit. The fit command writes a new replay timeline and track file. The
verify command checks the archived replay independently of fitting.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import cv2
import numpy as np
from shared.cameras import camera, interpolate, plane
from perception.detection import CARS, VEHICLES, check_detector, clean, compatible, overlap, reconnect, timing
from scipy.interpolate import BSpline
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from shared.utils import (
    CAMERAS,
    CLIP,
    MASKS,
    ROOT,
    SCENE,
    SOURCE,
    binary,
    digest,
    frames_at,
    read,
    save_image,
    save_json,
    videos,
)

# Comprimento, largura e altura de referência em metros. O ajuste pode corrigir estas dimensões.
TEMPLATES = {
    "bicycle": [1.75, 0.65, 1.1],
    "motorcycle": [2.1, 0.8, 1.25],
    "car": [4.5, 1.9, 1.5],
    "bus": [12.4, 2.89, 3.1],
    "truck": [5.8, 2.58, 3.08],
}
# A origem está no centro da base. Os primeiros quatro vértices ficam no chão e os restantes no topo.
SIGNS = np.array([[x, y, z] for z in (0.0, 1.0) for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])


def inputs():
    """Reuse the accepted pose, local ground and clock without applying the lens twice."""
    tl = read(Path("demo/scene/full/timeline.json"))
    meta = read(ROOT / "manifest.json")
    mat = SOURCE / "person1_input/densificada/oeiras_densificada_calibracao_poses.mat"
    hashes = meta["provenance"]["sha256"]
    # A trajetória, a calibração e a cena têm de usar a mesma gravação, o mesmo relógio e o mesmo referencial.
    if (
        digest(mat) != hashes[mat.name]
        or tl["world"]["version"] != hashes["oeiras_gaussian_splatting.mat"]
        or tl["clip"] != CLIP
        or meta["clip"] != CLIP
        or tl["world"]["geometry"] != "person1"
        or tl["world"]["clock"] != "front_seconds"
        or tl["world"]["axes"] != "world_z_up"
        or tl["world"]["units"] != "m"
    ):
        raise ValueError("Replay, lens or world mismatch")
    original = loadmat(mat, simplify_cells=True, variable_names=["camaras"])["camaras"]
    for name in CAMERAS:
        lens = meta["cameras"][name]
        supplied = original[name]
        for field, key in (("K", "K"), ("dist", "distorcao_original"), ("T_front_camera", "T_frente_camera")):
            np.testing.assert_array_equal(lens[field], supplied[key])
        if (
            lens["lens"] != supplied["modelo_original"]
            or list(lens["size"]) != list(supplied["resolucao_largura_altura"])
            or lens["size"] != tl["cameras"][name]["native"]
        ):
            raise ValueError(f"{name} lens or native resolution mismatch")
    return tl, meta


def intersect(origin: np.ndarray, direction: np.ndarray, plane: np.ndarray) -> np.ndarray | None:
    """Intersect a ray with z = ax + by + c, rejecting non-forward or grazing hits."""
    # Com n = (−a, −b, 1), o plano escreve-se n · X = c. Ao substituir X pela equação
    # do raio, o produto n · direção fica no denominador.
    normal = np.array([-plane[0], -plane[1], 1.0])
    denom = normal @ direction
    # Junto ao horizonte, um erro de poucos píxeis pode deslocar a interseção vários metros.
    if not np.isfinite(denom) or denom >= -1e-6 * np.linalg.norm(direction):
        return None
    depth = (plane[2] - normal @ origin) / denom
    # O raio não é unitário. Multiplicar pela norma dá a distância em metros para aplicar o limite de 36 m.
    if not 0 < depth * np.linalg.norm(direction) <= 36:
        return None
    return origin + depth * direction


def estimate(cam, T, raw_uv, plane):
    """Unproject raw contact, independently perturb pitch (°), height (m) and row (px)."""
    u, v = raw_uv
    if not (0 <= u < cam.size[0] and 0 <= v < cam.size[1]):
        return None, 4.0
    # No vídeo original, um desvio de três linhas tem efeitos diferentes no centro e na periferia da lente.
    centre, above, below = cam.rays([[u, v], [u, v - 3], [u, v + 3]], raw=True)

    def hit(ray, dz=0.0, pitch=0.0):
        # A inclinação varia em torno do eixo X da câmara. A altura varia ao longo de Z no mundo.
        d = T[:3, :3] @ Rotation.from_euler("x", pitch, degrees=True).apply(ray)
        return intersect(T[:3, 3] + [0, 0, dz], d, plane)

    xyz = hit(centre)
    if xyz is None:
        return None, 4.0
    variants = [
        hit(centre, pitch=-0.5),
        hit(centre, pitch=0.5),
        hit(centre, dz=-0.05),
        hit(centre, dz=0.05),
        hit(above),
        hit(below),
    ]
    if any(p is None for p in variants):
        return None, 4.0
    # O maior desvio entre os seis ensaios e o contacto inicial dá uma medida de sensibilidade em metros.
    shift = float(max(np.linalg.norm(p - xyz) for p in variants))
    return (xyz.tolist() if shift <= 4 else None), shift


def observations(name, tl, lens, times, poses, planes):
    """Compose the camera pose once at the synchronized exposure, in world metres."""
    folder = MASKS / name
    doc = read(folder / "frames.json")
    check_detector(doc, name)
    records = []
    cam = camera(lens)
    for i, (f, expected) in enumerate(zip(doc["frames"], timing(name), strict=True)):
        if (
            f["index"] != i
            or f["tracker_frame"] != i + 1
            or tuple(f["size"]) != cam.size
            or any(f[k] != v for k, v in expected.items())
        ):
            raise ValueError(f"{name} frame or tracker mismatch {i}")
        # Só interpolamos a pose se houver um instante comum com a frontal dentro do intervalo conhecido.
        if f["t"] is not None and times[0] <= f["t"] <= times[-1]:
            records.append(f)
    # T_ego_cam leva o ponto da câmara para o veículo. A pose interpolada leva-o daí para o mundo.
    extr = np.reshape(tl["cameras"][name]["T_ego_cam"], (4, 4))
    transforms = interpolate(times, poses, [f["t"] for f in records]) @ extr
    result = []
    last = {}
    for f, T in zip(records, transforms, strict=True):
        t = f["t"]
        # Os três coeficientes do plano variam com o percurso. Usamos os valores no instante da exposição.
        slope = np.array([np.interp(t, times, col) for col in planes.T])
        kept = clean(f["detections"], folder, last, f["index"])
        frame = []
        for d in kept:
            key = d["track"]
            xy = d["xyxy"]
            # Uma caixa sobreposta que desça mais na imagem pode tapar as rodas da outra.
            occluded = any(k is not d and k["xyxy"][3] > xy[3] and overlap(xy, k["xyxy"]) > 0.18 for k in kept)
            # support é o contacto visível com o chão. O centro da base, xyz, resulta do ajuste 3D.
            support, uncertainty = None, 4.0
            if key and d["contact_px"] and d["label"] in VEHICLES:
                support, uncertainty = estimate(cam, T, d["contact_px"], slope)
            frame.append(
                dict(
                    camera=name,
                    seq=f["frame_seq_no"],
                    index=f["index"],
                    pts=f["pts"],
                    t=t,
                    T=T,
                    cam=cam,
                    plane=slope,
                    occluded=occluded,
                    native_id=key,
                    mask=str(folder / d["mask"]),
                    support=support,
                    uncertainty=uncertainty,
                    id=key,
                    xyz=None,
                    motion="unknown",
                    **{k: d[k] for k in ("label", "xyxy", "confidence", "contact_px", "lab")},
                )
            )
        reconnect(frame, last, lambda r: cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE))
        result.extend(frame)
    return result, doc["frames"]


# Duas posições em instantes distintos permitem propor uma velocidade constante no plano XY.
def ransac_line(t, p):
    """Maximum consensus among all pairs of at most 32 samples. Refit the inliers."""
    tc = t - t[0]
    best, best_key = np.ones(len(t), bool), (-1, 0.0)
    for i, j in combinations(range(len(t)), 2):
        if tc[j] == tc[i]:
            continue
        v = (p[j] - p[i]) / (tc[j] - tc[i])
        error = np.linalg.norm(p - (p[i] + (tc - tc[i])[:, None] * v), axis=1)
        inliers = error < 1.5
        # Em caso de empate no número de pontos a menos de 1,5 m, ganha a reta com menor erro acumulado.
        key = (int(inliers.sum()), -float(error[inliers].sum()))
        if key > best_key:
            best, best_key = inliers, key
    # A primeira linha da solução dá a posição em t[0] e a segunda dá a velocidade em m/s.
    A = np.column_stack([np.ones(best.sum()), tc[best]])
    return np.linalg.lstsq(A, p[best], rcond=None)[0]


def corners(centres, yaw, dims):
    local = SIGNS * dims
    c, s = np.cos(yaw), np.sin(yaw)
    # Nas curvas há um ângulo por instante. A rotação em torno de Z mantém a altura dos vértices.
    if np.ndim(yaw):
        rotated = np.empty((len(c), 8, 3))
        rotated[:, :, 0] = np.outer(c, local[:, 0]) - np.outer(s, local[:, 1])
        rotated[:, :, 1] = np.outer(s, local[:, 0]) + np.outer(c, local[:, 1])
        rotated[:, :, 2] = local[:, 2]
        return np.asarray(centres)[:, None, :] + rotated
    return np.asarray(centres)[..., None, :] + local @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def boxes(rows, xyz, yaw, dims):
    """Project a single physical box into every original, distorted sensor."""
    T = np.array([r["T"] for r in rows])
    # Para inverter a pose, subtraímos a posição da câmara e desfazemos a rotação.
    # Os vértices estão em linhas, por isso multiplicamos por R à direita.
    camera_points = (corners(xyz, yaw, dims) - T[:, None, :3, 3]) @ T[:, :3, :3]
    front = camera_points[:, :, 2].min(1) > 0.05
    # O limite evita projeções com profundidade nula. No fim anulamos as caixas que falharam o teste.
    camera_points[:, :, 2] = np.maximum(camera_points[:, :, 2], 0.05)
    uv = np.empty((len(rows), 8, 2))
    names = np.array([r["camera"] for r in rows])
    # Agrupamos por câmara para aplicar a cada conjunto de vértices o modelo de lente correto.
    for name in set(names):
        ids = np.flatnonzero(names == name)
        cam = rows[ids[0]]["cam"]
        uv[ids] = cam.project(camera_points[ids].reshape(-1, 3), raw=True).reshape(-1, 8, 2)
    wh = np.array([r["cam"].size for r in rows])
    bounds = np.c_[uv.min(1), uv.max(1)]
    bounds[~front] = 0
    return np.clip(bounds, 0, np.tile(wh, 2))


def reliable(r):
    w, h = r["cam"].size
    x, y, u, v = r["xyxy"]
    # Caixas cortadas, muito pequenas ou tapadas dão pouca informação sobre as dimensões reais.
    return min(x, y, w - u, h - v) > 3 and min(u - x, v - y) > 15 and r["contact_px"] is not None and not r["occluded"]


def fit_inputs(sample):
    target = np.array([r["xyxy"] for r in sample])
    wh = target[:, 2:] - target[:, :2]
    planes = np.array([r["plane"] for r in sample])
    sigma = np.minimum([r["uncertainty"] for r in sample], 4)
    origin = np.array([r["T"][:3, 3] for r in sample])
    return target, wh, planes, sigma, origin


def ground_residual(xyz, planes, sigma, origin):
    """Weak bottom contact, with uncertainty growing with range and ray sensitivity."""
    # O resíduo é o desnível vertical entre a base e a estrada. O peso diminui com a distância
    # e quando a posição do contacto varia muito nos ensaios de sensibilidade.
    floor = xyz[:, 2] - np.sum(planes * np.c_[xyz[:, :2], np.ones(len(xyz))], axis=1)
    return floor / (0.10 + 0.014 * np.linalg.norm(xyz - origin, axis=1) + 0.10 * sigma)


def angular_range(r, dims):
    """Initial range from angular height and the bottom ray. Never a measurement."""
    cam, T = r["cam"], r["T"]
    x, y, u, v = r["xyxy"]
    rays = cam.rays([[(x + u) / 2, y], [(x + u) / 2, v]], raw=True)
    # Com os raios em z = 1, a altura aparente é aproximadamente a altura real dividida pela profundidade.
    dist = dims[2] / max(0.005, np.linalg.norm(rays[0] - rays[1]))
    ray = T[:3, :3] @ rays[1]
    return ray, dist


def seed(r, dims):
    ray, dist = angular_range(r, dims)
    p = r["T"][:3, 3] + dist * ray
    if r["support"] is not None:
        hit = np.asarray(r["support"])
        # O contacto costuma ficar no lado visível do veículo. Avançamos 40 % do comprimento ao longo
        # do raio para obter uma primeira aproximação ao centro da base.
        p = hit + ray / np.linalg.norm(ray) * dims[0] * 0.4
    p[2] = np.dot(r["plane"], [*p[:2], 1])
    return p


def solve(rows, dims, moving):
    """One bounded box per identity. Fit static or constant world velocity."""
    # Usamos até 32 observações no ajuste. O seguimento continua a receber todas as imagens.
    sample = [rows[i] for i in np.linspace(0, len(rows) - 1, min(32, len(rows)), dtype=int)]
    times = np.array([r["t"] for r in sample])
    # Usar o instante médio como referência reduz a dependência entre posição e velocidade.
    epoch = float(np.mean(times))
    dt = times - epoch
    target, wh, planes, sigma, origin = fit_inputs(sample)
    # Normalizamos os erros pela largura e altura da caixa. A escala mínima é de quatro píxeis.
    scale = np.maximum(4, wh * 0.09)
    initial = np.array([seed(r, dims) for r in sample])
    # Quanto mais sensível for a estimativa de distância, menos pesa esta imagem no ajuste.
    weight = np.sqrt(1 + sigma * 0.45)
    if moving:
        p0, v = ransac_line(times, initial[:, :2])
        xy = p0 + v * (epoch - times[0])
        v = np.clip(v, -22, 22)
        axes = [np.arctan2(v[1], v[0])]
    else:
        xy = np.median(initial[:, :2], axis=0)
        # Sem velocidade para indicar a orientação, testamos quatro eixos. A caixa repete-se após meia volta.
        axes = np.arange(4) * np.pi / 4
    z = np.median(initial[:, 2])

    def decode(param):
        centre = param[:3]
        yaw = param[3]
        # A exponencial mantém as dimensões positivas e permite ajustar desvios relativos a cada classe.
        size = dims * np.exp(param[4:7])
        velocity = np.r_[param[7:9], param[9]] if moving else np.zeros(3)
        return centre, velocity, yaw, size

    def objective(param):
        centre, velocity, yaw, size = decode(param)
        xyz = centre + dt[:, None] * velocity
        projected = boxes(sample, xyz, yaw, size)
        image = ((projected - target) / np.tile(scale, 2)) / weight[:, None]
        # Penalizamos alterações excessivas das dimensões para evitar compensar um erro de distância
        # com um veículo demasiado grande ou demasiado pequeno.
        priors = param[4:7] / np.array([0.14, 0.11, 0.14])
        # A projeção no eixo transversal mede o deslizamento lateral. Esperamos pouca velocidade vertical.
        lateral = np.dot(velocity[:2], [-np.sin(yaw), np.cos(yaw)])
        return np.r_[
            image.ravel(),
            ground_residual(xyz, planes, sigma, origin),
            priors * np.sqrt(len(sample) / 8),
            lateral / 0.55,
            velocity[2] / 0.7,
        ]

    lo = np.r_[[-np.inf] * 4, [-0.28] * 3]
    hi = np.r_[[np.inf] * 4, [0.28] * 3]
    if moving:
        lo, hi = np.r_[lo, -25, -25, -3], np.r_[hi, 25, 25, 3]
    solutions = []
    for axis in axes:
        start = np.r_[xy, z, axis, np.zeros(3)]
        if moving:
            start = np.r_[start, v, 0]
        # A perda soft_l1 limita a influência de deteções muito afastadas da projeção prevista.
        solutions.append(
            least_squares(objective, start, bounds=(lo, hi), loss="soft_l1", max_nfev=38, ftol=1e-5, xtol=1e-5)
        )
    result = min(solutions, key=lambda s: s.cost)
    centre, velocity, yaw, size = decode(result.x)
    # Uma rotação de π dá a mesma caixa. Escolhemos o sentido que acompanha o movimento.
    if moving and velocity[:2] @ [np.cos(yaw), np.sin(yaw)] < 0:
        yaw += np.pi
    return {
        "centre": centre.tolist(),
        "velocity": velocity.tolist(),
        "yaw_rad": float(np.arctan2(np.sin(yaw), np.cos(yaw))),
        "dimensions_m": size.tolist(),
        "epoch": epoch,
        "cost": float(result.cost) / len(sample),
    }


def fit_curve(train, dims):
    """Continuous centre and heading for a long manoeuvre, fitted in the raw cameras."""
    # Numa manobra longa, uma só velocidade pode descrever mal uma curva. Usamos uma B-spline
    # cúbica com nós espaçados cerca de um segundo e até cinco imagens por segundo, em média.
    start, end = train[0]["t"], train[-1]["t"]
    span = end - start
    sample = [train[i] for i in np.linspace(0, len(train) - 1, min(len(train), int(5 * span) + 1), dtype=int)]
    times = np.array([r["t"] for r in sample])
    steps = int(np.ceil(span))
    knots = np.linspace(start, end, steps + 1)
    # A repetição dos nós nas extremidades faz a curva passar pelo primeiro e pelo último ponto de controlo.
    knots = np.r_[np.repeat(start, 3), knots, np.repeat(end, 3)]
    count = len(knots) - 4
    basis = BSpline(knots, np.eye(count), 3)
    # B avalia a trajetória. D e A dão as derivadas de primeira e segunda ordem em relação ao tempo.
    B, D, A = [basis(times, nu=order) for order in range(3)]
    target, wh, planes, sigma, origin = fit_inputs(sample)
    # Começamos pela altura aparente e pela altura típica da classe. Assim, um raio quase paralelo
    # ao chão não condiciona toda a estimativa inicial.
    rough = []
    for r in sample:
        ray, dist = angular_range(r, dims)
        rough.append(r["T"][:3, 3] + (dist + 0.45 * dims[0]) * ray)
    # Ao juntar A e um alvo nulo ao sistema, favorecemos um percurso inicial com pouca aceleração.
    seed_xyz = np.linalg.lstsq(np.vstack([B, A]), np.vstack([rough, np.zeros_like(rough)]), rcond=None)[0]
    v0 = D @ seed_xyz
    # Ao atravessar ±π, a orientação deve variar continuamente para evitar uma volta artificial.
    yaw = np.unwrap(np.arctan2(v0[:, 1], v0[:, 0]))
    seed_yaw = np.linalg.lstsq(np.vstack([B, D]), np.r_[yaw, np.zeros(len(yaw))], rcond=None)[0]
    initial = np.r_[np.c_[seed_xyz, seed_yaw].ravel(), np.zeros(3)]
    scale = np.tile(np.maximum(4, wh * 0.07), 2) * np.sqrt(1 + 0.25 * sigma)[:, None]

    def objective(params):
        # Cada ponto de controlo reúne X, Y, Z e orientação. As dimensões mantêm-se ao longo da curva.
        controls = params[:-3].reshape(-1, 4)
        path = B @ controls
        xyz, heading = path[:, :3], path[:, 3]
        size = dims * np.exp(params[-3:])
        image = (boxes(sample, xyz, heading, size) - target) / scale
        floor = ground_residual(xyz, planes, sigma, origin)
        vx, vy, vz, rate = (D @ controls).T
        # No referencial do veículo, penalizamos o deslizamento lateral e a marcha atrás.
        # A velocidade para a frente pode variar ao longo da manobra.
        lateral = -vx * np.sin(heading) + vy * np.cos(heading)
        forward = vx * np.cos(heading) + vy * np.sin(heading)
        acceleration = (A @ controls) / [2.0, 2.0, 0.8, 0.7]
        res = np.c_[image, floor, lateral / 0.35, np.minimum(0, forward) / 0.35, vz / 0.7, rate / 0.45, acceleration]
        return np.r_[res.ravel(), params[-3:] / [0.14, 0.11, 0.14] * np.sqrt(len(times) / 8)]

    # Cada amostra depende de até quatro pontos de controlo e das três dimensões do veículo.
    local = (abs(B) + abs(D) + abs(A)) > 0
    # Indicamos quais os pontos de controlo que afetam os 13 resíduos de cada imagem. Isto permite
    # ao otimizador evitar cálculos em entradas do jacobiano que são sempre nulas.
    structure = np.kron(local, np.ones((13, 4), bool))
    jac = np.ones((len(structure) + 3, len(initial)), bool)
    jac[:-3, :-3] = structure
    jac[-3:, :-3] = False
    limit = np.r_[np.full(4 * count, np.inf), [0.28] * 3]
    opt = least_squares(
        objective,
        initial,
        bounds=(-limit, limit),
        loss="soft_l1",
        jac_sparsity=jac,
        x_scale="jac",
        max_nfev=60,
        ftol=1e-5,
    )
    control = opt.x[:-3].reshape(-1, 4)
    speeds = np.linalg.norm((D @ control)[:, :2], axis=1)
    return {
        "knots": knots.tolist(),
        "controls": control.tolist(),
        "dimensions_m": (dims * np.exp(opt.x[-3:])).tolist(),
        "yaw_rad": float(control[0, 3]),
        "median_speed": float(np.median(speeds)),
        "peak_speed": float(speeds.max()),
        "peak_turn_rate": float(np.max(abs((D @ control)[:, 3]))),
        "peak_acceleration": float(np.linalg.norm((A @ control)[:, :2], axis=1).max()),
    }


def score(fit, rows):
    times = np.array([r["t"] for r in rows])
    if "controls" in fit:
        knots = fit["knots"]
        # Fora do intervalo ajustado usamos a posição do extremo mais próximo da curva.
        path = BSpline(knots, fit["controls"], 3)(np.clip(times, knots[0], knots[-1]))
        xyz, yaw = path[:, :3], path[:, 3]
    else:
        xyz = np.asarray(fit["centre"]) + (times - fit["epoch"])[:, None] * fit["velocity"]
        yaw = fit["yaw_rad"]
    projected = boxes(rows, xyz, yaw, fit["dimensions_m"])
    target = np.array([r["xyxy"] for r in rows])
    return overlap(target, projected), xyz, np.broadcast_to(yaw, len(rows))


def measure(fit, valid):
    iou, _, _ = score(fit, valid)
    # A mediana resume o ajuste típico. O percentil 20 revela se há muitas projeções fracas.
    fit.update(held_iou=float(np.median(iou[2::5])), iou=float(np.median(iou)), p20=float(np.percentile(iou, 20)))


def estimate_track(rows, templates):
    """Abstain on weak support or ambiguous static versus moving evidence."""
    label = Counter(r["label"] for r in rows).most_common(1)[0][0]
    valid = [r for r in rows if reliable(r)]
    span = valid[-1]["t"] - valid[0]["t"] if valid else 0
    out = {"label": label, "motion": "unknown", "span_s": span, "usable": len(valid)}
    if label not in VEHICLES or len(valid) < 9 or span < 0.36:
        return out
    # Reservamos a terceira imagem de cada grupo de cinco para comparar previsões em dados fora do ajuste.
    train = [r for i, r in enumerate(valid) if i % 5 != 2]
    static = solve(train, np.array(templates[label]), False)
    moving = solve(train, np.array(templates[label]), True)
    for fit in (static, moving):
        measure(fit, valid)
    out.update(static=static, moving=moving)
    speed = np.linalg.norm(moving["velocity"][:2])
    improvement = static["cost"] - moving["cost"]
    typical = np.median([r["uncertainty"] for r in valid])
    out.update(speed=float(speed), uncertainty=float(typical))
    # A mudança do lado visível de um carro parado também desloca a caixa na imagem.
    # Exigimos um deslocamento superior à incerteza e uma melhoria nas imagens reservadas.
    advantage = moving["held_iou"] - static["held_iou"]
    # baseline mede a deslocação da câmara e displacement a deslocação estimada do veículo observado.
    baseline = np.linalg.norm(valid[0]["T"][:3, 3] - valid[-1]["T"][:3, 3])
    displacement = speed * span
    static_supported = (
        static["iou"] > 0.73 and static["held_iou"] > 0.70 and static["p20"] > 0.57 and static["cost"] < 2.1
    )
    if (
        static_supported
        and span >= 0.5
        and baseline > 1.0
        and (
            speed < 0.55
            or improvement < 0.18
            or (advantage < 0.11 and (displacement < max(2.0, 2 * typical) or static["p20"] > 0.70))
        )
    ):
        out["motion"] = "stationary"
    elif (
        moving["iou"] > 0.66
        and moving["p20"] > 0.42
        and 1.0 < speed < 22
        and span >= 0.8
        and displacement > max(2.0, 1.5 * typical)
        and advantage > 0.14
        and not static_supported
        and improvement > 0.35
        and moving["cost"] < 0.60 * static["cost"]
    ):
        out["motion"] = "moving"
    # Só tentamos uma curva em percursos longos e bem amostrados, com indícios de movimento.
    if (
        span > 8
        and len(train) > 3 * span
        and static["held_iou"] < 0.45
        and advantage > 0.14
        and valid[0]["camera"] != "back"
        and moving["held_iou"] > 0.4
    ):
        curve = fit_curve(train, np.asarray(templates[label]))
        measure(curve, valid)
        out["curve"] = curve
        # Além de melhorar a previsão, a curva tem de respeitar limites de velocidade, rotação e aceleração.
        if (
            curve["held_iou"] > max(0.73, moving["held_iou"] + 0.08)
            and curve["p20"] > 0.57
            and curve["median_speed"] > 1
            and curve["peak_speed"] < 22
            and curve["peak_turn_rate"] < 1.2
            and curve["peak_acceleration"] < 7
            and np.max(np.abs(np.log(np.asarray(curve["dimensions_m"]) / templates[label]))) < 0.279
        ):
            out.update(motion="moving", use_curve=True, speed=curve["median_speed"])
    return out


def chosen(result):
    if result["motion"] == "unknown":
        return None
    if result.get("use_curve"):
        return result["curve"]
    return result["joint"] if "joint" in result else result["static" if result["motion"] == "stationary" else "moving"]


def apply_fit(rows, fit):
    model = chosen(fit)
    if not model:
        return
    iou, xyz, angles = score(model, rows)
    times = np.array([r["t"] for r in rows if reliable(r)])
    for r, p, angle, agreement in zip(rows, xyz, angles, iou, strict=True):
        r["box_iou"] = float(agreement)
        if agreement < 0.35:
            continue
        if fit["motion"] == "moving" and not reliable(r):
            # Aceitamos observações pouco fiáveis apenas entre duas boas observações próximas
            # no tempo, desde que a caixa projetada ainda coincida bem com a deteção.
            j = np.searchsorted(times, r["t"])
            if j == 0 or j == len(times) or times[j] - times[j - 1] > 0.15 or agreement < 0.5:
                continue
        r.update(motion=fit["motion"], xyz=p.tolist(), yaw_rad=float(angle), dimensions_m=model["dimensions_m"])


def link_stationary(groups, fits, templates):
    """One shared world box, only after mutual cross-camera validation."""
    valid = {}
    descriptors = {}
    possible = {}
    for key, fit in fits.items():
        rows = groups[key]
        # Uma observação inconclusiva ainda pode beneficiar de outra vista, desde que haja
        # um ajuste estático razoável e não existam indícios fortes de movimento.
        if (
            "static" not in fit
            or fit["motion"] == "moving"
            or rows[0]["camera"] == "back"
            or fit["static"]["iou"] < 0.60
            or (
                fit["speed"] > 1
                and fit["moving"]["held_iou"] - fit["static"]["held_iou"] > 0.14
                and fit["speed"] * fit["span_s"] > max(2.0, 1.5 * fit["uncertainty"])
            )
        ):
            continue
        sample = [r for r in rows if reliable(r)]
        colors = [r["lab"] for r in sample if r["lab"]]
        if len(colors) < 8:
            continue
        valid[key] = sample
        descriptors[key] = np.median(colors, axis=0)
        possible[key] = []
    for a, b in combinations(valid, 2):
        first, second = valid[a], valid[b]
        if first[0]["camera"] == second[0]["camera"] or not compatible(fits[a]["label"], fits[b]["label"]):
            continue
        left, right = fits[a]["static"], fits[b]["static"]
        distance = np.linalg.norm(np.subtract(left["centre"], right["centre"]))
        # Um intervalo negativo indica que os períodos de observação das duas câmaras se sobrepõem.
        gap = max(first[0]["t"], second[0]["t"]) - min(first[-1]["t"], second[-1]["t"])
        if distance > 2.6 or gap > (3.2 if distance < 0.50 else 1.8):
            continue
        prior = np.asarray(left["dimensions_m"]) / right["dimensions_m"]
        if np.max(abs(np.log(prior))) > np.log(1.65):
            continue
        diff = (descriptors[a] - descriptors[b]).reshape(3, 3)
        # A luminosidade L pode variar entre câmaras. Damos mais peso às componentes de cor a e b.
        if np.linalg.norm(diff * [0.35, 1, 1], axis=1).mean() > 26:
            continue
        possible[a].append(b)
        possible[b].append(a)
    # A correspondência tem de ser única nos dois sentidos. Para juntar uma terceira vista,
    # exigimos que seja compatível com todos os elementos do grupo.
    for a in sorted(valid, key=lambda k: fits[k]["static"]["iou"], reverse=True):
        if "association" in fits[a]:
            continue
        members = [a]
        for b in possible[a]:
            if "association" in fits[b] or any(b not in possible[k] for k in members):
                continue
            if any(
                sum(valid[m][0]["camera"] == valid[y][0]["camera"] for m in possible[x]) != 1
                for x, y in [(a, b), (b, a)]
            ):
                continue
            members.append(b)
        if len(members) < 2 or not any(fits[key]["motion"] == "stationary" for key in members):
            continue
        # Usamos o mesmo número de amostras por câmara para equilibrar o peso das diferentes vistas.
        train = []
        for key in members:
            rows = valid[key]
            train.extend(rows[i] for i in np.linspace(0, len(rows) - 1, 32 // len(members), dtype=int))
        label = Counter(fits[k]["label"] for k in members).most_common(1)[0][0]
        shared = solve(train, np.asarray(templates[label]), False)
        quality = {k: float(np.median(score(shared, valid[k])[0])) for k in members}
        # Uma única vista pode deixar dúvidas sobre a orientação da caixa. A projeção conjunta
        # tem de explicar as deteções em cada câmara, incluindo a que tem pior resultado.
        if any(value < 0.70 and value < max(0.63, fits[k]["static"]["iou"] - 0.17) for k, value in quality.items()):
            continue
        shared["iou"] = min(quality.values())
        association = a + "/joint"
        for key in members:
            fits[key].update(association=association, joint=shared, motion="stationary", label=label)


def reject_interpenetration(rows, fits):
    """Refuse mutually impossible poses. An overlap is not an identity link."""
    by_frame = defaultdict(dict)
    for r in rows:
        if r["xyz"] is not None and r["label"] in CARS:
            # Várias câmaras podem observar a mesma caixa. Contamos cada associação uma só vez por instante.
            by_frame[r["seq"]][r.get("association") or r["id"]] = r
    rejected = set()
    incompatible_static = set()
    for seq, active in by_frame.items():
        for (a, x), (b, y) in combinations(active.items(), 2):
            size = min(x["dimensions_m"][2], y["dimensions_m"][2])
            if abs(x["xyz"][2] - y["xyz"][2]) > size:
                continue
            # Comparamos as bases em XY. A fração ocupada usa a área da menor caixa para detetar
            # também o caso em que uma fica quase toda dentro da outra.
            p, q = [corners(r["xyz"], r["yaw_rad"], r["dimensions_m"])[:4, :2].astype(np.float32) for r in (x, y)]
            area = cv2.intersectConvexConvex(p, q)[0]
            ratio = area / min(cv2.contourArea(p), cv2.contourArea(q))
            if ratio <= 0.40:
                continue
            score = []
            for r in (x, y):
                fit = fits[r["id"]]
                best = chosen(fit)
                score.append(best.get("held_iou", best.get("iou", r["box_iou"])))
            # Só conservamos a melhor estimativa se a diferença de qualidade ultrapassar 0,1.
            # Num empate ou perto dele, rejeitamos as duas posições nesse instante.
            weak = [key for key, v in zip((a, b), score, strict=True) if v <= min(score) + 0.1]
            rejected.update((seq, key) for key in weak)
            if x["motion"] == y["motion"] == "stationary":
                # Se ambas as caixas são fixas, o conflito estende-se a todo o percurso.
                incompatible_static.update(weak)
    for r in rows:
        key = r.get("association") or r["id"]
        if key in incompatible_static:
            fits[r["id"]].update(motion="unknown", reason="incompatible stationary footprints")
        if key in incompatible_static or (r["seq"], key) in rejected:
            r.update(motion="unknown", xyz=None, yaw_rad=None, dimensions_m=None, reject="occupied")


def appearance_features(image, row):
    """SIFT inside the eroded instance. No pixels or descriptors leave this comparison."""
    x, y, u, v = np.rint(row["xyxy"]).astype(int)
    mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE)[y:v, x:u]
    # A erosão afasta os pontos de interesse do contorno, onde é fácil apanhar textura do fundo.
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8), borderValue=0)
    gray = cv2.cvtColor(image[y:v, x:u], cv2.COLOR_BGR2GRAY)
    points, features = cv2.SIFT_create(500).detectAndCompute(gray, mask)
    if len(points) < 2:
        return None
    return np.array([a.pt for a in points]) / [u - x, v - y], features


def matching_cells(a, b):
    """Count spatially distinct reciprocal matches in normalized vehicle coordinates."""
    if a is None or b is None:
        return 0

    def pairs(x, y):
        return {
            p.queryIdx: p.trainIdx
            for p, q in cv2.BFMatcher().knnMatch(x[1], y[1], k=2)
            # O melhor candidato tem de se distinguir claramente do segundo mais próximo.
            if p.distance < 0.75 * q.distance
        }

    back = pairs(b, a)
    points = [a[0][i] for i, j in pairs(a, b).items() if back.get(j) == i and np.linalg.norm(a[0][i] - b[0][j]) < 0.12]
    if not points:
        return 0
    # Contar células ocupadas numa grelha 12 × 12 evita que muitos pontos no mesmo farol decidam a associação.
    return len(np.unique((np.asarray(points) * 12).astype(int), axis=0))


def describe(name, left, right):
    descriptors = {
        row["pts"]: appearance_features(image, row)
        for row, image in frames_at(videos(SOURCE)[name], left + right, seek=True)
    }
    return [[descriptors[r["pts"]] for r in fragment] for fragment in (left, right)]


def link_reappearances(groups, fits):
    """Group two disjoint moving fragments. Neither extrapolate nor change their local IDs."""

    # Procuramos até quatro imagens de cada lado da interrupção. A textura tem de coincidir
    # em várias imagens, mesmo que o ponto de vista tenha mudado.
    def select(rows, edge, sign):
        out = []
        for offset in (0.4, 1.2, 2, 2.8):
            target = edge["t"] + sign * offset
            r = min(rows, key=lambda sample: abs(sample["t"] - target))
            if abs(r["t"] - target) < 0.1 and not r["occluded"]:
                out.append(r)
        return out

    moving = {
        k: [r for r in rows if r["xyz"] is not None] for k, rows in groups.items() if fits[k]["motion"] == "moving"
    }
    candidates = []
    for a, left in moving.items():
        for b, right in moving.items():
            if not left or not right or groups[a][-1]["t"] >= groups[b][0]["t"]:
                continue
            end, start = left[-1], right[0]
            gap = start["t"] - end["t"]
            if gap > 4 or end["camera"] != start["camera"] or fits[a]["label"] != fits[b]["label"]:
                continue
            delta = np.subtract(start["xyz"], end["xyz"])[:2]
            # O deslocamento durante a ausência deve ser compatível com a orientação nos dois extremos.
            speed = np.linalg.norm(delta) / gap
            if not 1 < speed < 20 or any(
                np.cos(r["yaw_rad"] - np.arctan2(delta[1], delta[0])) < 0.7 for r in (end, start)
            ):
                continue
            if np.max(abs(np.log(np.divide(end["dimensions_m"], start["dimensions_m"])))) > 0.2:
                continue

            before, after = select(left, end, -1), select(right, start, 1)
            if min(len(before), len(after)) < 2:
                continue
            x, y = describe(end["camera"], before, after)
            votes = np.array([[matching_cells(p, q) for q in y] for p in x])
            strong = votes >= 4
            # Exigimos pelo menos duas imagens de cada lado com correspondências em quatro ou mais células.
            if min(strong.any(0).sum(), strong.any(1).sum()) >= 2:
                candidates.append((a, b))
    # Se um fragmento pertencer a vários pares possíveis, deixamos a associação por resolver.
    frequency = Counter(k for pair in candidates for k in pair)
    for a, b in candidates:
        if frequency[a] == frequency[b] == 1:
            fits[a]["association"] = fits[b]["association"] = a


def export_track(key, rows, fit):
    """Keep local observations separate, even when a shared box was validated."""
    model = chosen(fit)
    # Na ausência de um modelo 3D aceite, só podemos mostrar o ponto de contacto observado.
    field = "xyz" if model else "support"
    if model and "controls" in model:
        positions = [[r["t"], *r[field], r["yaw_rad"]] for r in rows if r[field] is not None]
    else:
        positions = [[r["t"], *r[field]] for r in rows if r[field] is not None]
    if not positions:
        return None
    blocked = [r["t"] for r in rows if r[field] is None]
    # Um salto no índice local ou na sequência comum indica uma lacuna. Marcamos o ponto médio
    # para o visualizador não interpolar através dela.
    blocked.extend(
        (a["t"] + b["t"]) * 0.5 for a, b in pairwise(rows) if b["index"] != a["index"] + 1 or b["seq"] != a["seq"] + 1
    )
    if any(b[0] <= a[0] for a, b in pairwise(positions)):
        raise ValueError(f"Overlapping identities {key}")
    return {
        "id": key,
        "label": fit["label"],
        "motion": fit["motion"],
        "association": fit.get("association"),
        "anchor": "ground_center" if model else "visible_support",
        "asset_id": None,
        "source": "estimated",
        "display_yaw": False,
        "positions": positions,
        "unavailable": sorted(blocked),
        "dimensions_m": model["dimensions_m"] if model else None,
        "yaw_rad": model["yaw_rad"] if model else None,
        "yaw_source": "axis" if fit["motion"] == "stationary" else "velocity" if model else None,
    }


def highlights(frames, rendered):
    """Choose real timestamps with a supported vehicle in front of the chase camera."""
    scores = Counter()
    by_time = {f["t"]: f for f in frames}
    for track in rendered:
        if track["motion"] == "unknown":
            continue
        for t, x, y, z, *_ in track["positions"]:
            if t not in by_time:
                continue
            T = np.reshape(by_time[t]["T_we"], (4, 4))
            # No referencial do veículo das câmaras, X aponta para a frente e Y para a esquerda.
            ahead, left = (T[:3, :3].T @ (np.array([x, y, z]) - T[:3, 3]))[:2]
            if 1 < ahead < 22 and abs(left) < 6:
                scores[t] += (2 if track["label"] == "car" else 1) / (1 + abs(ahead - 8) / 9 + abs(left) / 6)
    selected = []
    for t, _ in scores.most_common():
        # O intervalo mínimo de dois segundos evita escolher várias imagens seguidas da mesma passagem.
        if all(abs(t - other) >= 2 for other in selected):
            selected.append(t)
    return selected


def previews(tl, detections, by_image):
    """Reuse view exposures verbatim. No extra inference on timeline keyframes."""
    palette = [(195, 242, 65, 136), (55, 187, 255, 140), (255, 145, 120, 143), (213, 127, 244, 145)]
    for name in tl["cameras"]:
        source = MASKS / name
        frames = detections[name]
        indexed = {f["frame_seq_no"]: f for f in frames}
        for frame in tl["frames"]:
            if name not in frame["views"]:
                continue
            seq = frame["frame_seq_no"]
            view = frame["views"][name]
            for field in ("boxes", "instances", "valid"):
                view.pop(field, None)
            if seq not in indexed:
                continue
            f = indexed[seq]
            if f["t"] != frame["t"] or any(view[k] != f[k] for k in ("pts", "local_t", "index")):
                raise ValueError(f"Exposure mismatch {name} {seq}")
            view["boxes"] = []
            base = f"full/p3/{name}-{seq}"
            view["valid"] = base + ".png"
            shutil.copyfile(source / f["valid"], SCENE / view["valid"])
            alpha = np.zeros((622, 960, 4), np.uint8)
            for i, r in enumerate(by_image[name, seq]):
                view["boxes"].append(
                    dict(track=r["id"], **{k: r[k] for k in ("label", "xyxy", "confidence", "motion")})
                )
                mask = binary(Path(r["mask"]), tuple(f["size"]))
                # A pré-visualização usa o vizinho mais próximo para manter a máscara binária após a redução.
                mask = cv2.resize(mask, (960, 622), interpolation=cv2.INTER_NEAREST)
                number = int(r["id"].split("/")[-1].split("@")[0]) if r["id"] else i
                alpha[mask > 0] = palette[number % len(palette)]
            if view["boxes"]:
                view["instances"] = base + "-instances.png"
                save_image(SCENE / view["instances"], alpha)


def fit():
    """Generate an overlay alongside the reference demo without modifying the accepted replay."""
    dest = SCENE / "full"
    if (dest / "semantic.json").exists():
        raise FileExistsError(dest)
    tl, meta = inputs()
    times = np.array([f["t"] for f in tl["frames"]])
    poses = np.reshape([f["T_we"] for f in tl["frames"]], (-1, 4, 4))
    planes = np.array([plane(f) for f in tl["frames"]])
    rows = []
    detections = {}
    groups = defaultdict(list)
    by_image = defaultdict(list)
    for name in CAMERAS:
        records, detections[name] = observations(name, tl, meta["cameras"][name], times, poses, planes)
        rows.extend(records)
        print(name, len(records), "observations", flush=True)
    # A pré-visualização precisa de todas as deteções por imagem. O ajuste agrupa apenas veículos com ID.
    for r in rows:
        by_image[r["camera"], r["seq"]].append(r)
        if r["id"] and r["label"] in VEHICLES:
            groups[r["id"]].append(r)
    fits = {}
    for key, track in groups.items():
        result = estimate_track(track, TEMPLATES)
        # Sem confirmação do sincronismo da câmara traseira, o movimento fica por classificar.
        if track[0]["camera"] == "back":
            result.update(motion="unknown", reason="rear synchronization unverified")
        fits[key] = result
    link_stationary(groups, fits, TEMPLATES)
    for key, track in groups.items():
        for r in track:
            r["association"] = fits[key].get("association")
        apply_fit(track, fits[key])
    reject_interpenetration(rows, fits)
    link_reappearances(groups, fits)

    (dest / "p3").mkdir(parents=True, exist_ok=True)
    previews(tl, detections, by_image)
    tracks = [export_track(k, g, fits[k]) for k, g in groups.items()]
    # Mesmo numa trajetória aceite podem faltar centros. Guardamos os contactos desses instantes à parte.
    for k, g in groups.items():
        result = fits[k]
        if chosen(result):
            omitted = [r for r in g if r["xyz"] is None]
            fallback = {"label": result["label"], "motion": "unknown", "association": result.get("association", k)}
            tracks.append(export_track(k + "/contact", omitted, fallback))
    tracks = [tr for tr in tracks if tr is not None]
    exposures = [f["t"] for f in detections["front"] if f["t"] is not None]
    # A janela de reprodução fica limitada ao intervalo comum às exposições frontais e às poses.
    bounds = [max(min(exposures), tl["frames"][0]["t"]), min(max(exposures), tl["frames"][-1]["t"])]
    selected = highlights(tl["frames"], tracks)
    tl.update(
        motionCorrection=True,
        motionWindows=[bounds],
        trafficTimes=sorted(selected),
        trafficStart=selected[0] if selected else bounds[0],
    )
    save_json(dest / "timeline.json", tl, compact=True)
    save_json(dest / "semantic.json", {"world": tl["world"], "models": {}, "tracks": tracks, "max_gap_s": 0.10})
    print(dest, len(tracks), "tracks")


def canonical_hash(value):
    # Ordenar as chaves evita que a ordem dos campos no JSON altere a assinatura dos dados.
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify(web):
    """Check all identities, trajectories, six lenses and poses against the accepted replay."""
    folder = Path(web) / "scene/full"
    scene = folder / "semantic.json"
    semantic = read(scene)
    tl = read(folder / "timeline.json")
    if tl["world"] != semantic["world"] or not tl["motionCorrection"]:
        raise ValueError("Mismatched world or motion profile")
    tracks = semantic["tracks"]
    if len({tr["id"] for tr in tracks}) != len(tracks):
        raise ValueError("Repeated local identity")
    counts = Counter()
    groups = {}
    for tr in tracks:
        poses = np.asarray(tr["positions"])
        if not len(poses) or not np.isfinite(poses).all() or np.any(np.diff(poses[:, 0]) <= 0):
            raise ValueError(f"Unordered or non-finite trajectory {tr['id']}")
        counts[tr["motion"]] += len(poses)
        if tr["motion"] == "stationary":
            group = tr["association"] or tr["id"]
            # O centro de um veículo parado deve manter-se fixo, mesmo quando muda a câmara.
            expected = groups.setdefault(group, poses[0, 1:4])
            if not np.all(poses[:, 1:4] == expected):
                raise ValueError(f"Stationary vehicle drift {group}")
    # Verificamos em separado as trajetórias, a geometria do percurso e a calibração das câmaras.
    frames = [{k: f[k] for k in ("frame_seq_no", "t", "T_we", "slope", "ground")} for f in tl["frames"]]
    if (
        digest(scene) != "15cabdce6964ff202fb3046dd82ac327c6b0521abc76db980b9e34d355152f93"
        or canonical_hash(frames) != "dfb84063dacc898aa001d3f04ce29e6680585a510926575bbdbf168a88ff7f2e"
        or canonical_hash(tl["cameras"]) != "464296c064a7f057acc08b57b1f9ee9a103dcd82ebe2821c448429b81e762cf6"
        or tl["motionWindows"] != [[0.2478, 59.8847]]
    ):
        raise ValueError("Motion, rig or timing differs from accepted full replay")
    return {
        "keyframes": len(frames),
        "tracks": dict(Counter(tr["motion"] for tr in tracks)),
        "stationary_groups": len(groups),
        "local_samples": dict(counts),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("fit", help="fit tracks using restored or inferred masks")
    check = commands.add_parser("verify", help="verify the frozen full replay")
    check.add_argument("web", nargs="?", type=Path, default=Path("demo"))
    args = parser.parse_args(argv)
    if args.action == "verify":
        print(verify(args.web))
    else:
        cv2.setNumThreads(1)
        fit()
