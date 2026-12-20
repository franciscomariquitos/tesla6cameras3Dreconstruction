"""Camera models, coordinate transformations and image preparation for Oeiras.

The projection routines relate world points to pixels in the original distorted
images or in a rectified pinhole view. A stored camera pose maps camera
coordinates into the world. The renderer uses its inverse and shifts the principal
point by half a pixel to account for the difference between OpenCV and gsplat
pixel centres.

The preparation stage pairs each selected exposure with its calibrated pose and
native validity mask. A rectified pixel is valid only when all four source pixels
used for bilinear interpolation are valid. The module saves the images, masks and
camera parameters in a common layout. Splitting by SEI sequence number keeps
simultaneous views from different cameras in the same partition.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from shared.utils import (
    CLIP,
    MAP,
    MASKS,
    ROOT,
    SOURCE,
    binary,
    digest,
    frames_at,
    read,
    save_image,
    save_json,
    survey_frames,
    videos,
)

# Na câmara, os eixos apontam para a direita, para baixo e para a frente.
# No veículo (FLU), apontam para a frente, para a esquerda e para cima.
OPTICAL_TO_FLU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
# No Three.js a altura passa para Y. A inversão do sinal do novo Z evita uma reflexão.
WORLD_TO_THREE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)


def transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Construct one or a batch of proper rigid transforms."""
    R = np.asarray(R, float)
    # A ortogonalidade por si só também admite reflexões. O determinante +1 exclui-as.
    if not (
        np.allclose(R.swapaxes(-1, -2) @ R, np.eye(3), atol=1e-6)
        and np.allclose(np.linalg.det(R), 1)
        and np.isfinite(p).all()
    ):
        raise ValueError("Invalid rotation or position")
    # Os pontos são transformados por R @ X + p. A última linha mantém a coordenada homogénea.
    T = np.broadcast_to(np.eye(4), R.shape[:-2] + (4, 4)).copy()
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    return T


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]
    fisheye: bool

    def scaled(self, size: tuple[int, int]) -> Camera:
        w, h = size
        # A distância focal e o ponto principal estão em píxeis. A distorção da lente mantém-se.
        K = np.diag([w / self.size[0], h / self.size[1], 1]) @ self.K
        return Camera(K, self.dist, size, self.fisheye)

    def maps(self, size, K=None):
        """For each rectified centre, return its native distorted pixel position."""
        if K is None:
            K = self.scaled(size).K
        # self.K descreve a imagem de origem e K define o enquadramento da imagem retificada.
        init = cv2.fisheye.initUndistortRectifyMap if self.fisheye else cv2.initUndistortRectifyMap
        return init(self.K, self.dist, np.eye(3), K, size, cv2.CV_32FC1)

    def project(self, xyz: np.ndarray, raw: bool = False) -> np.ndarray:
        """Camera-space XYZ to pixels. Behind-camera projections are undefined."""
        xyz = np.asarray(xyz, float).reshape(-1, 1, 3)
        if np.any(xyz[..., 2] <= 0):
            raise ValueError("Behind camera")
        # Para comparar com uma deteção no vídeo original, é preciso incluir a distorção da lente.
        if raw:
            project = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
            return project(xyz, np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
        # Cada ponto ocupa uma linha, daí a transposta de K. A divisão por Z dá as coordenadas em píxeis.
        uvw = xyz[:, 0] @ self.K.T
        return uvw[:, :2] / uvw[:, 2:]

    def rays(self, uv: np.ndarray, raw: bool = False) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        if raw:
            undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
            # Com P=K, o OpenCV devolve os pontos corrigidos ainda em píxeis.
            uv = undistort(uv.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        # O raio tem a forma (x, y, 1). O fator que o multiplica é a profundidade ao longo do eixo ótico.
        return np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T


def interpolate(frames, poses, targets):
    """Spherical interpolation of orientation and linear interpolation of metric position."""
    targets = np.asarray(targets)
    if np.any(targets < frames[0]) or np.any(targets > frames[-1]):
        raise ValueError("Samples outside the pose interval")
    # Interpolar as entradas de R uma a uma poderia fazer os eixos perder a ortogonalidade.
    rotation = Slerp(frames, Rotation.from_matrix(poses[:, :3, :3]))(targets)
    position = np.column_stack([np.interp(targets, frames, p) for p in poses[:, :3, 3].T])
    return transform(rotation.as_matrix(), position)


def plane(frame):
    """The two slopes in native_view.contact are along the car, then to its left."""
    T = np.reshape(frame["T_we"], (4, 4))
    # A primeira coluna de T aponta para a frente do carro. A sua projeção em XY fixa a orientação.
    x, y = T[:2, 0] / np.linalg.norm(T[:2, 0])
    # As colunas (x, y) e (−y, x) permitem exprimir os declives locais nos eixos do mundo.
    grad = np.array([[x, -y], [y, x]]) @ frame["slope"]
    # Em z = ax + by + c, escolhemos c para que o plano passe à cota do solo sob o veículo.
    return np.r_[grad, frame["ground"] - grad @ T[:2, 3]]


def camera(f):
    return Camera(np.array(f["K"]), np.array(f["dist"]), tuple(f["size"]), f["lens"] == "opencv_fisheye")


def mapas_distorcao(calib, largura):
    """Metric reconstruction uses half-pixel resizing, unlike the stored base training K."""
    w, h = map(int, calib["image_size"].ravel())
    size = largura, round(h * largura / w)
    cam = Camera(calib["K"], calib["dist"].ravel(), (w, h), str(calib["model"].item()) == "opencv_fisheye")
    # Arredondar a altura pode dar escalas ligeiramente diferentes nos dois eixos.
    scale = np.array(size) / [w, h]
    K = cam.K.copy()
    K[:2] *= scale[:, None]
    # Ao redimensionar pelos centros dos píxeis, u passa a (u + 0,5) × escala − 0,5. O mesmo vale para v.
    K[:2, 2] += (scale - 1) / 2
    return (*cam.maps(size, K), scale)


SIZE = (768, 498)

TRAIN_CAMERAS = ("front", "right_pillar", "left_repeater", "right_repeater")
# A separação é por número de sequência. Todas as câmaras reservam os mesmos instantes para teste.
HELD = {79975, 80101, 80245, 80569, 80623, 80731, 80749, 81235, 81325, 81415, 81685, 81775, 81865}


def rectification(cam):
    # Nas câmaras laterais usamos uma câmara virtual com distância focal de 410 px.
    # Na frontal mantemos o enquadramento original à resolução de treino.
    K = np.array([[410, 0, 383.5], [0, 410, 248.5], [0, 0, 1.0]]) if cam.fisheye else cam.scaled(SIZE).K
    maps = cam.maps(SIZE, K)
    # O gradiente vem por ordem de linha e coluna. Um determinante negativo no jacobiano
    # indicaria uma inversão local do mapa e um valor nulo indicaria perda de uma dimensão.
    dy, dx = np.gradient(maps[0])
    ey, ex = np.gradient(maps[1])
    if not np.all(dx * ey - dy * ex > 0):
        raise ValueError("Folded or non-finite rectification")
    return K, maps


def sampling_grid(cam, maps):
    """Index the top left of each bilinear source footprint once for the stream."""
    x, y = maps
    w, h = cam.size
    # A interpolação também precisa do vizinho à direita e do vizinho de baixo.
    valid = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    index = np.floor(y).astype(int) * w + np.floor(x).astype(int)
    # O índice zero permite consultar a grelha em segurança. A máscara inside exclui estes casos.
    index[~valid] = 0
    return (x, y), valid, index


def rectify(image, mask, grid):
    """Require all four source pixels for every retained bilinear RGB sample."""
    maps, inside, index = grid
    # Com a âncora no canto superior esquerdo, a erosão testa precisamente o bloco 2 × 2
    # que contribui para a cor. Basta um píxel inválido para rejeitar a amostra.
    footprint = cv2.erode(mask, np.ones((2, 2), "u1"), anchor=(0, 0))
    keep = footprint.ravel()[index]
    keep[~inside] = 0
    photo = cv2.remap(image, *maps, cv2.INTER_LINEAR)
    photo[keep == 0] = 0
    return photo, keep


def observations(name, manifest, cam, training_only=False):
    """Associate survey anchors, decoded packets and full-rate inference by exact identity."""
    video = videos(SOURCE)[name]
    decoded = read(ROOT / "input" / f"{name}-decode.json")
    masks = MASKS / name
    if manifest["clip"] != CLIP or digest(video) != decoded["sha256"] or decoded["size"] != list(cam.size):
        raise ValueError(f"Unverified video {name}")
    lit = binary(ROOT / "input" / f"{name}-raw-lit.png", cam.size)
    # O número de sequência liga cada pose à máscara correspondente, mesmo que haja falhas no vídeo.
    masks_by_seq = {}
    anchors = []
    for f, row in survey_frames(manifest, name, decoded):
        if not f["trajectory_knot"] or (training_only and f["seq"] in HELD):
            continue
        if f["seq"] in masks_by_seq:
            raise ValueError("Duplicate SEI")
        anchors.append(f)
        masks_by_seq[f["seq"]] = masks / row["valid"]
    for f, image in frames_at(video, anchors):
        if f["time_base"] != decoded["time_base"]:
            raise ValueError("Inconsistent time base")
        # Cruzamos a zona útil do sensor com a máscara que exclui pessoas e veículos.
        yield f, image, binary(masks_by_seq[f["seq"]], cam.size) & lit


def prepare():
    """Write the same split, image geometry and ordering as the accepted fit."""
    manifest = read(ROOT / "manifest.json")
    views = []
    for name in TRAIN_CAMERAS:
        cam = camera(manifest["cameras"][name])
        # Como a calibração é fixa, reutilizamos os mesmos mapas em todas as imagens desta câmara.
        K, maps = rectification(cam)
        grid = sampling_grid(cam, maps)
        for f, image, valid in observations(name, manifest, cam):
            seq = f["seq"]
            key = f"{name}-{seq}"
            photo, mask = rectify(image, valid, grid)
            save_image(MAP / f"photos/{key}.png", photo)
            save_image(MAP / f"validity/{key}.png", mask)
            views.append(
                dict(
                    key=key,
                    camera=name,
                    seq=seq,
                    pts=f["pts"],
                    index=f["index"],
                    split="test" if seq in HELD else "train",
                    T_world_cam=f["T_world_cam"],
                    K=K.tolist(),
                    width=SIZE[0],
                    height=SIZE[1],
                    knot=True,
                )
            )
    save_json(MAP / "views.json", sorted(views, key=lambda r: (r["seq"], r["camera"])))


def raster_intrinsics(K: np.ndarray) -> np.ndarray:
    """Convert OpenCV integer centres to gsplat v1.5.3's half-integer grid."""
    shifted = np.array(K, dtype=np.float32, copy=True)
    # A origem da grelha muda meio píxel. Só o ponto principal sofre esta translação.
    shifted[:2, 2] += 0.5
    return shifted


def render_camera(row, device):
    """The renderer consumes a world-to-camera transform and half-pixel intrinsics."""
    import torch

    # A pose guardada leva pontos da câmara para o mundo. A projeção percorre o caminho inverso.
    view = np.linalg.inv(np.array(row["T_world_cam"])).astype("f")
    return (
        torch.as_tensor(view, device=device),
        torch.as_tensor(raster_intrinsics(row["K"]), device=device),
        row["width"],
        row["height"],
    )


def homogeneous_pixels(points, cam):
    view, k, _, _ = cam
    pos = points @ view[:3, :3].T + view[:3, 3]
    # A profundidade em separado permite filtrar os pontos antes da divisão em perspetiva.
    return pos @ k.T, pos[:, 2]
