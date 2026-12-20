"""Metric reconstruction of the Oeiras route from the six-camera rig (Person 1).

The calibration stages estimate lens parameters and the relative poses of the
cameras. Temporal stereo uses SIFT correspondences and robust epipolar estimation
to recover relative motion. Vehicle telemetry supplies the metric scale. The
shared SEI sequence number identifies corresponding exposures across cameras,
whereas each video has its own zero-based frame index.

The final stages refine intermediate poses between fixed anchors, reject masked
observations and check triangulated points in a third view. Fusion groups the
retained RGB observations into 1 cm voxels and exports the registered cloud in PLY
and MAT formats.

The default option --fase todas resumes from an existing dense reference and runs
the pose and cloud stages. G maps camera coordinates to the world frame.
T_frente_c maps camera c to the front camera. Distances are in metres and image
coordinates are in pixels.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
from shared.cameras import interpolate, mapas_distorcao, transform
from scipy.integrate import cumulative_trapezoid
from scipy.io import loadmat, savemat
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, minimize
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shared.utils import digest, frame_index, indice_descodificavel, rows

# Esta ordem define os identificadores das câmaras nos MAT e os bits da máscara de cada voxel.
CAMERAS = ("front", "right_pillar", "left_pillar", "right_repeater", "left_repeater", "back")


def projeto(pasta):
    """Estrutura dos dados de trabalho da Pessoa 1. Cada fase pode retomar a anterior."""
    global ROOT, BASE, PASTA, PERCURSO, TELEMETRIA, BASELINES, SIFT, SAIDA_LOWE
    global ESTRADA, FACHADAS, SAIDA, ORIGEM, MASCARAS
    ROOT = pasta.expanduser().resolve()
    # Cada etapa lê os resultados da anterior a partir desta cópia do projeto.
    BASE = ROOT / "resultados_base_oeiras"
    PASTA = ROOT / "resultados_validacao_marcos/novas_marcacoes"
    PERCURSO = ROOT / "resultados_percurso_oeiras"
    TELEMETRIA = PERCURSO / "telemetria"
    BASELINES = TELEMETRIA / "reconstrucao_baselines"
    SIFT = BASELINES / "densificada_passo6"
    SAIDA_LOWE = SIFT / "lowe_08"
    ESTRADA = SIFT / "estrada_densa"
    FACHADAS = SAIDA_LOWE / "fachadas"
    SAIDA = SAIDA_LOWE / "densificacao_geometrica"
    ORIGEM = SAIDA_LOWE / "oeiras_fachadas_densas.mat"
    MASCARAS = ROOT / "mascaras_segmentacao/Oeiras_person1_masks_fullrate.zip"


def calibracao(c, **kwargs):
    cal = loadmat(ROOT / "calib2/calibracao" / f"K_{c}.mat", **kwargs)
    K = cal["K"]
    # Com a última linha de K igual a [0, 0, 1], a projeção preserva a profundidade até à divisão final.
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError(f"Intrínsecos inválidos para {c}.")
    if not np.isfinite(cal["dist"]).all() or np.size(cal["image_size"]) != 2:
        raise ValueError(f"Calibração inválida para {c}.")
    modelo = str(np.asarray(cal["model"]).item())
    # É o modelo da lente que determina como interpretar os coeficientes de distorção.
    if modelo not in ("opencv_pinhole", "opencv_fisheye") or (modelo == "opencv_fisheye" and np.size(cal["dist"]) != 4):
        raise ValueError(f"Modelo de distorção inválido para {c}.")
    return cal


def gravar(path, colunas, registos):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(colunas)
        w.writerows(registos)


def videos_oeiras():
    return {c: next((ROOT / "oeiras").glob(f"*15-14-37-{c}.mp4")) for c in CAMERAS}


# 1. Tabuleiro plano de 24 mm e modelos pinhole e fisheye.


W, H = 2896, 1876
# Contamos os cantos interiores do tabuleiro. A origem fica no primeiro canto e todos têm Z igual a zero.
BOARD = (9, 6)
SQUARE_SIZE_MM = 24.0
OBJ = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
OBJ[:, :2] = np.mgrid[0 : BOARD[0], 0 : BOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE_MM
# Na frontal, rad1 deixa apenas k1 livre na distorção. O ajuste preliminar também estima k2, p1 e p2.
FLAGS = {"rad1": cv.CALIB_FIX_K3 | cv.CALIB_FIX_K2 | cv.CALIB_ZERO_TANGENT_DIST, "rad2tan": cv.CALIB_FIX_K3}
SIZE = (1448, 938)
PASTAS_CALIBRACAO = {
    "front": "front",
    "left_pillar": "leftpill",
    "right_pillar": "rightpill",
    "right_repeater": "rightrepeater",
    "left_repeater": "leftrepeater",
    "back": "rear",
}


def find_corners(gray):
    # Procurar a meia resolução poupa tempo. O refinamento usa toda a informação da imagem original.
    small = cv.resize(gray, (W // 2, H // 2), interpolation=cv.INTER_AREA)
    ok, corners = cv.findChessboardCorners(
        small, BOARD, cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_FAST_CHECK
    )
    if not ok:
        return None
    # Ao duplicar a escala, o centro do primeiro píxel passa de 0 para 0,5.
    return cv.cornerSubPix(
        gray,
        (corners * 2 + 0.5).astype(np.float32),
        (9, 9),
        (-1, -1),
        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.001),
    )


def fit_pinhole(pts, idx, flag):
    return cv.calibrateCameraExtended(
        [OBJ] * len(idx),
        [pts[i] for i in idx],
        (W, H),
        None,
        None,
        flags=flag | cv.CALIB_USE_LU,
        criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 60, 1e-8),
    )


def score(pts, result, idx):
    _, K, d, *_ = result
    errors = []
    # Com K e a distorção fixos, voltamos a estimar a pose do tabuleiro em cada vista.
    # Assim também conseguimos medir o erro das vistas que ficaram fora do ajuste inicial.
    for i in idx:
        ok, r, t = cv.solvePnP(OBJ, pts[i], K, d)
        if not ok:
            errors.append(np.inf)
            continue
        pred, _ = cv.projectPoints(OBJ, r, t, K, d)
        errors.append(np.sqrt(np.mean(np.sum((pred - pts[i]) ** 2, axis=-1))))
    return np.array(errors)


def fit_fisheye(pts, ids, initial_K=None, initial_D=None):
    w, h = SIZE
    pp = [pts[i].reshape(1, -1, 2).astype(np.float64) for i in ids]
    oo = [OBJ.reshape(1, -1, 3).astype(np.float64) for _ in ids]
    # K e D são ajustados a partir dos cantos detetados.
    K = np.array([[w * 0.4, 0, w / 2], [0, w * 0.4, h / 2], [0, 0, 1.0]], np.float64)
    D = np.zeros((4, 1), np.float64)
    if initial_K is not None:
        K = initial_K.copy()
    if initial_D is not None:
        D = initial_D.copy()
    # O modelo fisheye volta a calcular a pose de cada vista à medida que os intrínsecos mudam.
    rms, K, D, rv, tv = cv.fisheye.calibrate(
        oo,
        pp,
        SIZE,
        K,
        D,
        flags=(cv.fisheye.CALIB_USE_INTRINSIC_GUESS | cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv.fisheye.CALIB_FIX_SKEW),
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 60, 1e-8),
    )
    errors = []
    for p, r, t in zip(pp, rv, tv):
        q, _ = cv.fisheye.projectPoints(OBJ.reshape(1, -1, 3).astype(np.float64), r, t, K, D)
        errors.append(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=-1))))
    return rms, K, D, np.asarray(errors)


def fit_side(pts):
    if len(pts) < 12:
        raise RuntimeError("Too few valid checkerboard detections (minimum 12).")
    ids = np.arange(len(pts))
    rms, K, D, errors = fit_fisheye(pts, ids)
    # A mediana dá uma referência pouco sensível a deteções falhadas. Os limites estão em píxeis.
    threshold = max(0.65, min(1.5, float(np.median(errors) * 3)))
    good = ids[errors <= threshold]
    # Reter todas se a rejeição deixar menos de doze vistas.
    if len(good) < 12:
        good = ids
    rms, K, D, errors = fit_fisheye(pts, good)
    return rms, K, D, errors, good


def fit_front(points):
    if len(points) < 20:
        raise ValueError("São necessárias pelo menos 20 vistas da frontal.")
    indices = np.arange(len(points))
    # Usamos vistas alternadas para obter uma primeira estimativa da lente.
    initial = fit_pinhole(points, indices[::2], FLAGS["rad2tan"])
    error = score(points, initial, indices)
    median = np.median(error)
    # O fator 1,4826 põe o desvio absoluto mediano na escala do desvio padrão para erros gaussianos.
    limit = np.clip(median + 3 * 1.4826 * np.median(np.abs(error - median)), 1.5, 3.0)
    good = indices[error <= limit]
    if len(good) < 10:
        raise ValueError("Vistas frontais aceites insuficientes.")
    rms, K, dist, *_, errors = fit_pinhole(points, good, FLAGS["rad1"])
    return rms, K, dist, errors.ravel(), good


def rear_sample_count(path, duration_s):
    interval_s = 2.5 if path.name.split("_")[-1].startswith("21-") else 2.0
    return max(3, int(np.ceil(duration_s / interval_s)))


def fit_rear(points):
    # A traseira usa uma focal inicial mais curta e rejeição a 1 px.
    if len(points) < 12:
        raise ValueError("São necessárias pelo menos 12 vistas da traseira.")
    w, h = SIZE
    f0 = w / np.pi
    initial = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1.0]])
    ids = np.arange(len(points))
    _, K, dist, errors = fit_fisheye(points, ids, initial_K=initial)
    good = ids[errors <= 1.0]
    if len(good) < 12:
        raise ValueError("Menos de 12 vistas da traseira passaram o limite de 1 px.")
    # A segunda passagem parte dos valores já estimados e usa apenas as vistas aceites.
    rms, K, dist, errors = fit_fisheye(points, good, initial_K=K, initial_D=dist)
    return rms, K, dist, errors, good


def cantos_fisheye(gray):
    scale = min(1.0, 1000 / gray.shape[1])
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    ok, q = cv.findChessboardCornersSB(small, BOARD, 0)
    # Se o padrão for demasiado pequeno na imagem reduzida, ainda o podemos detetar à resolução original.
    if not ok:
        ok, q = cv.findChessboardCornersSB(gray, BOARD, 0)
    else:
        q = q / scale
    if ok:
        q = cv.cornerSubPix(
            gray, q.astype(np.float32), (3, 3), (-1, -1), (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 25, 0.01)
        )
        return q
    return None


def intrinsecos():
    output = ROOT / "calib2/calibracao"
    output.mkdir(parents=True, exist_ok=True)
    # Verificamos todos os destinos antes de gravar, para evitar misturar duas calibrações.
    for c in PASTAS_CALIBRACAO:
        mat = output / f"K_{c}.mat"
        if mat.exists():
            raise FileExistsError(mat)
    for camera, folder in PASTAS_CALIBRACAO.items():
        fisheye = camera != "front"
        size = SIZE if fisheye else (W, H)
        points = []
        paths = sorted((ROOT / "calib2" / folder).glob(f"*-{camera}.mp4"))
        if not paths:
            raise FileNotFoundError(f"Sem vídeos para {camera} em {folder}.")
        for path in paths:
            cap = cv.VideoCapture(str(path))
            try:
                fps = cap.get(cv.CAP_PROP_FPS)
                total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
                dims = tuple(int(cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT))
                if not cap.isOpened() or fps <= 0 or total < 2 or dims != size:
                    raise ValueError(f"Vídeo inválido: {path} ({dims})")
                # Espaçamos as vistas ao longo de cada vídeo para evitar repetir a mesma pose do tabuleiro.
                if fisheye:
                    views = (
                        rear_sample_count(path, total / fps)
                        if camera == "back"
                        else max(3, min(18, int(total / fps / 3) + 1))
                    )
                    prop = cv.CAP_PROP_POS_FRAMES
                    times = np.unique(np.linspace(0, total - 2, views).astype(int))
                else:
                    # Na frontal procuramos por tempo, a partir de meio segundo. O OpenCV recebe milissegundos.
                    prop = cv.CAP_PROP_POS_MSEC
                    times = np.arange(0.5, total / fps, 1.0) * 1000
                for pos in times:
                    cap.set(prop, float(pos))
                    ok, frame = cap.read()
                    if ok:
                        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                        q = cantos_fisheye(gray) if fisheye else find_corners(gray)
                        if q is not None:
                            points.append(q)
            finally:
                cap.release()
        solve = {"front": fit_front, "back": fit_rear}.get(camera, fit_side)
        rms, K, dist, errors, good = solve(np.asarray(points, dtype=np.float32))
        mat = {
            "K": K,
            "dist": dist.reshape(1, -1),
            "image_size": size,
            "rms_px": rms,
            "model": "opencv_fisheye" if fisheye else "opencv_pinhole",
            "n_views": len(good),
            "view_errors_px": errors,
        }
        # Guardamos também D em coluna para o passar diretamente às funções fisheye do OpenCV.
        if fisheye:
            mat["D"] = dist.reshape(4, 1)
        savemat(output / f"K_{camera}.mat", mat)


# 2. Extrínsecos por pares sincronizados. O referencial comum é a traseira.


PAIRS = {
    "right": ("right_pillar", "right_repeater"),
    "left": ("left_pillar", "left_repeater"),
    "rightrear": ("right_repeater", "back"),
    "leftrear": ("left_repeater", "back"),
}
# O tamanho do quadrado fixa a escala das translações. Daqui em diante usamos metros.
BOARD_METRES = np.ascontiguousarray(OBJ.reshape(1, -1, 3), dtype=np.float64) / 1000


def read_frame(cap, index_entry):
    i, pts = index_entry
    # O MP4 tem cadência variável. Um seek por índice pode aterrar noutro PTS.
    # Aproxima-se antes do alvo e confirma-se o PTS antes de descodificar os píxeis.
    for margin in (8, 60):
        start = max(0, i - margin)
        if not cap.set(cv.CAP_PROP_POS_FRAMES, start):
            continue
        for _ in range(margin * 2 + 3):
            if not cap.grab():
                break
            actual_pts = cap.get(cv.CAP_PROP_POS_MSEC)
            if actual_pts > pts + 0.5:
                break
            if abs(actual_pts - pts) <= 0.5:
                ok, image = cap.retrieve()
                if ok and image.shape[1::-1] == SIZE:
                    return image
                break
    raise RuntimeError(f"Frame {i} não coincide com o pacote SEI ({pts:.3f} ms).")


def corners_of(gray):
    scale = 1000 / gray.shape[1]
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    classic_flags = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv.findChessboardCorners(small, BOARD, classic_flags)
    if ok:
        corners = corners / scale
    # Se o detetor clássico falhar, ainda tentamos o método SB na imagem reduzida.
    else:
        ok, corners = cv.findChessboardCornersSB(small, BOARD, cv.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            corners = corners / scale
        else:
            ok, corners = cv.findChessboardCorners(gray, BOARD, classic_flags)
    if not ok:
        return None
    return corners


def refine(gray, corners):
    return (
        cv.cornerSubPix(gray, corners, (3, 3), (-1, -1), (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 25, 0.01))
        .reshape(1, -1, 2)
        .astype(np.float64)
    )


def rear_detector(intrinsics, side):
    # Uma câmara virtual aponta para a zona de sobreposição com o repetidor.
    # O ajuste usa os cantos devolvidos à imagem fisheye original.
    K, D = intrinsics
    virtual_K = np.array([[950.0, 0, 500.0], [0, 950.0, 350.0], [0, 0, 1.0]])
    R = Rotation.from_euler("y", side * 72, degrees=True).as_matrix()
    maps = cv.fisheye.initUndistortRectifyMap(K, D, R, virtual_K, (1000, 700), cv.CV_32FC1)

    def detect(gray):
        virtual = cv.remap(gray, *maps, cv.INTER_LINEAR)
        corners = corners_of(virtual)
        if corners is None:
            return None
        # Um canto na imagem virtual define uma direção. Como o centro ótico é o mesmo,
        # basta rodar esse raio para o referencial da traseira e aplicar a distorção da lente.
        rays = np.ones((len(corners), 3))
        rays[:, :2] = (corners.reshape(-1, 2) - virtual_K[:2, 2]) / virtual_K.diagonal()[:2]
        rays = rays @ R
        if rays[:, 2].min() <= 0:
            return None
        points, _ = cv.fisheye.projectPoints(rays.reshape(1, -1, 3), np.zeros(3), np.zeros(3), K, D)
        return points.reshape(-1, 1, 2).astype(np.float32)

    return detect


def find_pair(images, edge_side, detect_rear):
    a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]
    points_a = None
    if edge_side:
        # A zona comum à traseira e ao repetidor é estreita. Ampliamos só a margem desse lado.
        width = 330
        x = SIZE[0] - width if edge_side > 0 else 0
        y = 140
        enlarged = cv.resize(a[y:690, x : x + width], None, fx=2.0, fy=2.0, interpolation=cv.INTER_CUBIC)
        points_a = corners_of(enlarged)
        if points_a is not None:
            # Desfazemos a ampliação antes de somar a origem do recorte.
            points_a = points_a / 2 + np.array([x, y], dtype=np.float32)
    if points_a is None:
        points_a = corners_of(a)
    points_b = None
    if detect_rear is not None:
        points_b = detect_rear(b)
    if points_b is None:
        points_b = corners_of(b)
    return [refine(gray, points) if points is not None else None for gray, points in ((a, points_a), (b, points_b))]


def collect(folder, cameras, intrinsics, interval):
    views = []
    edge_side = {"rightrear": 1, "leftrear": -1}.get(folder.name, 0)
    detect_rear = rear_detector(intrinsics[1], edge_side) if edge_side else None
    for clip in sorted(p for p in folder.iterdir() if p.is_dir()):
        paths = []
        for camera in cameras:
            files = sorted(clip.glob(f"*-{camera}.mp4"))
            if len(files) != 1:
                raise ValueError(f"Esperava um vídeo de {camera} em {clip}.")
            paths.extend(files)
        indices = [frame_index(p) for p in paths]
        # A mesma sequência SEI pode corresponder a posições diferentes nos dois vídeos.
        common = sorted(indices[0].keys() & indices[1].keys())
        if not common:
            raise RuntimeError(f"Os vídeos em {clip} não têm IDs SEI em comum.")
        print(f"{folder.name}/{clip.name}: {len(common)} frames sincronizados por SEI.", flush=True)
        caps = [cv.VideoCapture(str(p), cv.CAP_FFMPEG) for p in paths]
        first = len(views)
        sampled = 0
        missed = []
        # A primeira câmara marca o ritmo da amostragem. Cada leitura usa o PTS do respetivo vídeo.
        next_time = indices[0][common[0]][1] + 1000
        try:
            for seq in common:
                pts = indices[0][seq][1]
                if pts < next_time:
                    continue
                next_time += interval * 1000
                try:
                    images = [read_frame(cap, index[seq]) for cap, index in zip(caps, indices)]
                except RuntimeError as error:
                    missed.append((seq, str(error)))
                    continue
                corners = find_pair(images, edge_side, detect_rear)
                sampled += 1
                if all(points is not None for points in corners):
                    views.append((clip.name, seq, *corners))

        finally:
            for cap in caps:
                cap.release()
        print(f"{folder.name}/{clip.name}: {len(views) - first}/{sampled} deteções duplas.", flush=True)
        if missed:
            print(
                f"{folder.name}/{clip.name}: {len(missed)} pares sem descodificação "
                f"correspondente ao PTS. Primeiro: {missed[0]}",
                flush=True,
            )
    return views


def project(T, intrinsics):
    rvec = cv.Rodrigues(T[:3, :3])[0]
    tvec = np.ascontiguousarray(T[:3, 3])
    return cv.fisheye.projectPoints(BOARD_METRES, rvec, tvec, *intrinsics)[0]


def rms(a, b):
    return np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1)))


def pose(points, intrinsics):
    normalized = cv.fisheye.undistortPoints(points, *intrinsics).reshape(-1, 2)
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    # Perto das margens, a inversão da distorção pode falhar. Voltamos a projetar
    # cada raio e só usamos os cantos que regressam a menos de 0,1 px da posição medida.
    reprojection = cv.fisheye.projectPoints(rays.reshape(1, -1, 3), np.zeros(3), np.zeros(3), *intrinsics)[0]
    valid = np.linalg.norm(reprojection - points, axis=-1).ravel() < 0.1
    if valid.sum() < 30:
        return None
    rays = rays[valid]
    # Rodamos o eixo ótico para o centro do padrão antes de dividir pela profundidade.
    direction = np.mean(rays / np.linalg.norm(rays, axis=1, keepdims=True), axis=0)
    direction /= np.linalg.norm(direction)
    virtual = Rotation.align_vectors([[0, 0, 1.0]], [direction])[0].as_matrix()
    centred = rays @ virtual.T
    xy = np.ascontiguousarray((centred[:, :2] / centred[:, 2, None]).reshape(-1, 1, 2))
    # As coordenadas já estão normalizadas, por isso o PnP recebe a matriz identidade.
    ok, r, t = cv.solvePnP(BOARD_METRES[0, valid], xy, np.eye(3), None)
    if not ok:
        return None
    # Desfazemos a rotação virtual tanto na orientação como na posição do tabuleiro.
    T = transform(virtual.T @ cv.Rodrigues(r)[0], (virtual.T @ t).ravel())
    depths = BOARD_METRES[0, valid] @ T[2, :3] + T[2, 3]
    if depths.min() <= 0:
        return None
    observed = points[:, valid]
    # Se a aproximação inicial for fraca, minimizamos o erro diretamente na imagem fisheye.
    if rms(project(T, intrinsics)[:, valid], observed) > 1.5:

        def residual(x):
            estimate = transform(cv.Rodrigues(x[:3])[0], x[3:])
            return (project(estimate, intrinsics)[:, valid] - observed).ravel()

        guess = np.r_[cv.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]]
        solution = least_squares(residual, guess, loss="soft_l1", max_nfev=40)
        T = transform(cv.Rodrigues(solution.x[:3])[0], solution.x[3:])
    depths = BOARD_METRES[0, valid] @ T[2, :3] + T[2, 3]
    if depths.min() <= 0 or rms(project(T, intrinsics)[:, valid], observed) > 3:
        return None
    return T, valid


def prepare(views, intrinsics):
    # Num tabuleiro sem marcadores, inverter linhas e colunas dá a mesma imagem.
    # Resolve-se essa ambiguidade procurando a transformação que se repete.
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    flip[:2, 3] = BOARD_METRES[0, -1, :2]
    prepared = []
    candidates = []
    for group, seq, a, b in views:
        pa, pb = pose(a, intrinsics[0]), pose(b, intrinsics[1])
        if pa is not None and pb is not None:
            pa, mask_a = pa
            pb, mask_b = pb
            pa_inv = np.linalg.inv(pa)
            prepared.append((group, seq, a, b, pa, mask_a, mask_b))
            # A pose em A leva o tabuleiro a A. A sua inversa permite passar de A a B pelo tabuleiro.
            candidates.append((pb @ pa_inv, pb @ flip @ pa_inv))
    if not candidates:
        raise ValueError("Nenhuma vista com poses válidas nas duas câmaras.")
    return prepared, np.asarray(candidates)


def refine_stereo(T, board_poses, objects, a, b, intrinsics):
    """Ajuste em píxeis para vistas em que nem todos os cantos são válidos."""

    def parameters(pose_matrix):
        return np.r_[cv.Rodrigues(pose_matrix[:3, :3])[0].ravel(), pose_matrix[:3, 3]]

    def matrix(x):
        return transform(cv.Rodrigues(x[:3])[0], x[3:])

    def residual(x):
        # Os primeiros seis parâmetros descrevem a relação fixa entre câmaras.
        # Cada grupo seguinte descreve uma pose do tabuleiro vista por A.
        camera_b = matrix(x[:6])
        errors = []
        for x_board, obj, obs_a, obs_b in zip(x[6:].reshape(-1, 6), objects, a, b):
            board_a = matrix(x_board)
            for pose_matrix, observed, params in zip((board_a, camera_b @ board_a), (obs_a, obs_b), intrinsics):
                rvec = cv.Rodrigues(pose_matrix[:3, :3])[0]
                tvec = np.ascontiguousarray(pose_matrix[:3, 3])
                pixels = cv.fisheye.projectPoints(obj, rvec, tvec, *params)[0]
                errors.append((pixels - observed).ravel())
        return np.concatenate(errors)

    x0 = np.concatenate([parameters(p) for p in (T, *board_poses)])
    # Só os resíduos de B dependem da transformação entre câmaras. Os de cada par
    # dependem apenas da pose do seu tabuleiro, o que torna o jacobiano esparso.
    pattern = lil_matrix((4 * sum(len(obj[0]) for obj in objects), len(x0)), dtype=int)
    row = 0
    for i, obj in enumerate(objects, start=1):
        n = len(obj[0]) * 2
        pattern[row + n : row + 2 * n, :6] = 1
        pattern[row : row + 2 * n, 6 * i : 6 * (i + 1)] = 1
        row += 2 * n
    solution = least_squares(
        residual, x0, jac_sparsity=pattern.tocsr(), x_scale="jac", loss="soft_l1", max_nfev=100, ftol=1e-6
    )
    return matrix(solution.x[:6]), np.sqrt(2 * np.mean(solution.fun**2))


def fit(prepared, candidates, intrinsics, rear_link=False):
    if len(prepared) < 8:
        raise ValueError(f"Só {len(prepared)} vistas, são necessárias pelo menos 8.")
    poses = candidates.reshape(-1, 4, 4)
    rotations = poses[:, :3, :3].reshape(-1, 9)
    # O produto interno das duas listas de nove coeficientes dá o traço da rotação relativa.
    angles = np.arccos(np.clip((rotations @ rotations.T - 1) / 2, -1, 1))
    translation = poses[:, :3, 3]
    distance = np.linalg.norm(translation[:, None] - translation[None, :], axis=2)
    # O tabuleiro ocupa menos píxeis na sobreposição traseira, pelo que a
    # pose monocular é uma inicialização menos precisa para a ordem dos cantos.
    rotation_limit, translation_limit = (10, 0.32) if rear_link else (6, 0.09)
    # O máximo obriga a cumprir os dois limites, mesmo quando um dos erros é muito pequeno.
    cost = np.maximum(angles / np.deg2rad(rotation_limit), distance / translation_limit)
    cost = cost.reshape(len(poses), -1, 2)
    # Contamos no máximo um voto por vista, usando a ordem dos cantos que melhor se ajusta à hipótese.
    best_costs = cost.min(axis=2)
    support = np.sum(best_costs <= 1, axis=1)
    seed = np.lexsort((np.median(best_costs, axis=1), -support))[0]
    keep = best_costs[seed] <= 1
    reverse = cost[seed].argmin(axis=1).astype(bool)
    used = np.flatnonzero(keep)
    if len(used) < 8:
        raise ValueError(f"Só {len(used)} estimativas concordam entre si.")
    objects, a, b, board_poses = [], [], [], []
    for i in used:
        _, _, points_a, points_b, board_pose, mask_a, mask_b = prepared[i]
        # Se trocarmos a ordem em B, a máscara de validade tem de acompanhar os cantos.
        if reverse[i]:
            points_b, mask_b = points_b[:, ::-1], mask_b[::-1]
        mask = mask_a & mask_b
        objects.append(BOARD_METRES[:, mask])
        a.append(points_a[:, mask])
        b.append(points_b[:, mask])
        board_poses.append(board_pose)
    # O ajuste próprio aceita números diferentes de cantos por vista e usa uma perda robusta.
    if rear_link or len({len(obj[0]) for obj in objects}) > 1:
        T, error = refine_stereo(poses[seed], board_poses, objects, a, b, intrinsics)
    else:
        try:
            result = cv.fisheye.stereoCalibrate(
                objects,
                a,
                b,
                *[x.copy() for camera in intrinsics for x in camera],
                SIZE,
                flags=cv.fisheye.CALIB_FIX_INTRINSIC,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 35, 1e-8),
            )
            T, error = transform(result[5], result[6].ravel()), result[0]
        except cv.error:
            T, error = refine_stereo(poses[seed], board_poses, objects, a, b, intrinsics)
    if not np.isfinite(T).all():
        raise ValueError("A calibração estéreo devolveu uma transformação inválida.")
    return T, error, used


def extrinsecos():
    output = ROOT / "extr_calib/calibracao"
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, cameras in PAIRS.items():
        a, b = cameras
        intrinsics = [(data["K"], data["D"].reshape(4, 1)) for data in map(calibracao, cameras)]
        views = collect(ROOT / "extr_calib" / name, cameras, intrinsics, 1.5 if b == "back" else 1.0)
        prepared, candidates = prepare(views, intrinsics)
        T, error, used = fit(prepared, candidates, intrinsics, b == "back")
        results[name] = T
        savemat(
            output / f"T_{a}_para_{b}.mat",
            dict(
                T_B_A=T,
                R=T[:3, :3],
                t_m=T[:3, 3, None],
                centro_A_em_B_m=T[:3, 3, None],
                origem=a,
                destino=b,
                quadrado_m=SQUARE_SIZE_MM / 1000,
                rms_px=error,
                frames_usados=np.array([prepared[i][1] for i in used]),
            ),
        )
    # Para chegar de cada pilar à traseira passamos pelo repetidor do mesmo lado.
    savemat(
        output / "referencial_traseira.mat",
        dict(
            T_back_back=np.eye(4),
            T_back_right_repeater=results["rightrear"],
            T_back_left_repeater=results["leftrear"],
            T_back_right_pillar=results["rightrear"] @ results["right"],
            T_back_left_pillar=results["leftrear"] @ results["left"],
        ),
    )


# 3. Ajuste rígido à frontal por marcos comuns e restrições da montagem.


GRUPO = ("left_pillar", "right_pillar", "left_repeater", "right_repeater", "back")
ESCALA_ROBUSTA_M = 0.30
MARGEM_ORDEM_M = 0.001


def atualizar_pixels(pontos, antiga, atual, fisheye):
    """Converte as anotações feitas na imagem corrigida com calib1 para calib2."""
    K1, D1 = antiga["K"], antiga["dist"].ravel()
    K2, D2 = atual["K"], atual["dist"].ravel()
    # A anotação refere-se ao mesmo píxel do vídeo original nas duas calibrações.
    # Recuperamos esse píxel com o modelo antigo e só depois aplicamos a nova correção.
    rays = np.c_[pontos, np.ones(len(pontos))] @ np.linalg.inv(K1).T
    r, t = np.zeros(3), np.zeros(3)
    if fisheye:
        raw, _ = cv.fisheye.projectPoints(rays.reshape(1, -1, 3), r, t, K1, D1)
        return cv.fisheye.undistortPoints(raw, K2, D2, P=K2).reshape(-1, 2)
    raw, _ = cv.projectPoints(rays, r, t, K1, D1)
    return cv.undistortPoints(raw, K2, D2, P=K2).reshape(-1, 2)


def trajetoria(pasta):
    obs = [r for r in rows(pasta / "comparacao.csv") if r["estado"] == "ok"]
    # A primeira linha descreve um par. É preciso incluir a sua referência para alinhar as poses.
    frames = [int(obs[0]["frame_ref"]), *(int(r["frame"]) for r in obs)]
    seqs = [int(obs[0]["seq_ref"]), *(int(r["seq"]) for r in obs)]
    d = loadmat(pasta / "trajetoria.mat")
    if frames != d["frame_indices"].ravel().tolist():
        raise ValueError(f"Trajetória e CSV incompatíveis em {pasta}.")
    return seqs, d["G_all"]


def medir(camara, frames, colunas, marcas, fr, T, indices):
    atual = calibracao(camara)
    pixels = [np.array([[float(m[f"u_{c}"]), float(m[f"v_{c}"])] for m in marcas]) for c in colunas]
    calibracoes = {m.get("calibracao", "calib1") for m in marcas}
    if calibracoes == {"calib1"}:
        antiga = loadmat(ROOT / "calib1" / f"K_{camara}.mat")
        pixels = [atualizar_pixels(p, antiga, atual, camara != "front") for p in pixels]
    elif calibracoes != {"calib2"}:
        raise ValueError(f"Calibração incompatível nas marcas: {calibracoes}")
    # Os fotogramas anotados são locais a cada vídeo. A interpolação da frontal usa o SEI correspondente.
    poses = interpolate(*fr, [indices[camara][i][0] for i in frames]) @ T
    # A pose leva a câmara ao mundo. Para projetar um ponto do mundo na imagem invertemos esse percurso.
    proj = atual["K"] @ np.linalg.inv(poses)[:, :3]
    return triangular_par(*pixels, *proj, *poses, limiar=np.inf)


def ajuste(parametros):
    R = Rotation.from_rotvec(parametros[3:]).as_matrix() if len(parametros) == 6 else np.eye(3)
    return transform(R, parametros[:3])


def montar_caso(caso, indices):
    nome, caminho, pasta, cameras = caso
    return nome, rows(caminho), trajetoria(pasta), cameras, indices


def medir_camara(caso, i, rig, D):
    _, marcas, fr, cameras, indices = caso
    camara, frames, colunas = cameras[i]
    T = rig[camara]
    # A mesma correção move as cinco câmaras em bloco e preserva as distâncias entre elas.
    if camara != "front":
        T = D @ T
    return medir(camara, frames, colunas, marcas, fr, T, indices)


def avaliar_montagem(caso, rig, D):
    a, ea, aa, va = medir_camara(caso, 0, rig, D)
    b, eb, ab, vb = medir_camara(caso, 1, rig, D)
    # O marco só serve para comparar as duas reconstruções se ambas tiverem paralaxe suficiente.
    reproj = np.maximum(ea, eb)
    ang = np.minimum(aa, ab)
    passa = va & vb & (reproj <= MAX_ERROR_PX) & (ang >= 1)
    return a, b, np.linalg.norm(a - b, axis=1), reproj, ang, passa


def centros_camaras(rig, D):
    return np.stack([(D @ rig[c])[:3, 3] for c in GRUPO])


def restricoes(rig, D):
    x, y, z = centros_camaras(rig, D).T
    # Z cresce para a frente do carro: traseira < pilares < frontal < repeaters.
    # Com X para a direita e Y para baixo, estas margens devem ser positivas na montagem admissível.
    return np.r_[z[2:4], -z[:2], z[:2] - z[4], y, -x[[0, 2]], x[[1, 3]]]


def movimento_essencial(x, y, k, distancia, metodo=cv.RANSAC):
    """Pose da segunda vista no sistema da primeira. A velocidade fixa o módulo da translação."""
    E, mask = cv.findEssentialMat(x, y, k, method=metodo, prob=0.999, threshold=1.0)
    if E is None or E.shape != (3, 3):
        return None, 0
    n, R, t, _ = cv.recoverPose(E, x, y, k, mask=mask)
    # recoverPose transforma pontos da primeira vista para a segunda. A trajetória precisa da inversa.
    return transform(R.T, (-R.T @ t).ravel() * distancia), n


def movimento_frontal(fr):
    seqs, poses = fr
    pasta = BASE / "front/par_0649_0667"
    stereo = loadmat(pasta / "stereo_transform.mat")
    matches = loadmat(pasta / "fundamental.mat")
    a, b, k = matches["x1"], matches["x2"], stereo["K"]
    nova, n = movimento_essencial(a, b, k, stereo["baseline"].item())
    if n < 8 or not np.allclose(poses[1], stereo["G_frame"]):
        raise ValueError("Movimento frontal incompatível com a trajetória.")
    atualizadas = poses.copy()
    # Propagamos a correção do primeiro movimento sem alterar os movimentos relativos seguintes.
    atualizadas[1:] = nova @ np.linalg.inv(poses[1]) @ poses[1:]
    print("Correspondências automáticas na pose frontal:", n, "/", len(a))
    return seqs, atualizadas


def montagem_inicial():
    """Compõe a ligação aproximada à frontal com a calibração extrínseca stereo."""
    pose = loadmat(ROOT / "resultados_extrinseca_direita" / "pose_frente_direita_previsualizacao.mat")
    referencia = loadmat(ROOT / "extr_calib/calibracao/referencial_traseira.mat")
    # O pilar direito é a ligação comum entre a estimativa frontal e o conjunto calibrado pela traseira.
    T_frente_traseira = pose["direita_para_frente_no_mesmo_instante"] @ np.linalg.inv(referencia["T_back_right_pillar"])
    return {c: np.eye(4) if c == "front" else T_frente_traseira @ referencia[f"T_back_{c}"] for c in CAMERAS}


def estimar_montagem():
    indices = {}
    for c in ("front", "left_pillar", "right_pillar"):
        video = next((ROOT / "oeiras").glob(f"*15-14-37-{c}.mp4"))
        indices[c] = {i: (s, t) for s, (i, t) in frame_index(video).items()}

    rig = montagem_inicial()
    marcas = [r for r in rows(PASTA / "marcos_oeiras_novos.csv") if r["zona"] == "porta_esquerda"]
    cameras = [("front", (649, 667), ("1", "2")), ("left_pillar", (721, 727), ("3", "4"))]
    # Cada marco tem quatro medições. Confirmamos de onde veio cada coluna antes de cruzar as vistas.
    for r in marcas:
        for c, frames, colunas in cameras:
            for f, i in zip(frames, colunas):
                if (r["calibracao"], r[f"camera_{i}"], int(r[f"frame_{i}"]), int(r[f"seq_{i}"])) != (
                    "calib2",
                    c,
                    f,
                    indices[c][f][0],
                ):
                    raise ValueError("Câmara, calibração ou frame incompatível no CSV.")

    fr = trajetoria(BASE / "front")
    nova = movimento_frontal(fr)
    passadeira = montar_caso(
        (
            "Fachada junto à passadeira",
            ROOT / "resultados_extrinseca_direita" / "pontos_manuais.csv",
            BASE / "front",
            [("front", (702, 720), ("f1", "f2")), ("right_pillar", (811, 817), ("d1", "d2"))],
        ),
        indices,
    )
    casos = [
        ("Porta esquerda", marcas, nova, cameras, indices),
        (passadeira[0], passadeira[1], nova, passadeira[3], passadeira[4]),
    ]
    identidade = np.eye(4)
    # Fixamos a seleção de marcos e as posições medidas pela frontal durante todo o ajuste.
    amostras = [avaliar_montagem(c, rig, identidade)[-1] for c in casos]
    treino = [(c, mask, medir_camara(c, 0, rig, identidade)[0][mask]) for c, mask in zip(casos, amostras)]
    if any(len(x) < 3 for _, _, x in treino):
        raise ValueError("Marcas válidas insuficientes para o ajuste bilateral.")

    def custo(p):
        total = 0.0
        for caso, mask, x in treino:
            y = medir_camara(caso, 1, rig, ajuste(p))[0][mask]
            # A média por caso dá o mesmo peso aos dois lados, mesmo que haja mais marcas num deles.
            # A perda cresce quase linearmente para discrepâncias grandes face à escala de 30 cm.
            total += np.mean(np.hypot(1, (x - y) / ESCALA_ROBUSTA_M) - 1)
        return total

    def limites(p):
        trans = ajuste(p)
        # O SLSQP exige margens não negativas. Além da montagem física, protegemos a qualidade
        # das triangulações para que o ajuste continue a ser válido nas marcas escolhidas.
        margens = [restricoes(rig, trans) - MARGEM_ORDEM_M]
        for caso, mask, _ in treino:
            _, erro, ang, positivo = medir_camara(caso, 1, rig, trans)
            margens.extend([3.99999 - erro[mask], ang[mask] - 1.0, positivo[mask].astype(float) - 0.5])
        return np.concatenate(margens)

    opt = minimize(
        custo,
        np.zeros(6),
        method="SLSQP",
        constraints={"type": "ineq", "fun": limites},
        options={"ftol": 1e-10, "maxiter": 300},
    )
    D = ajuste(opt.x)
    if not opt.success or np.min(limites(opt.x)) < -1e-6:
        raise RuntimeError(opt.message)
    poses_rig = {c: rig[c] if c == "front" else D @ rig[c] for c in CAMERAS}
    return D, nova, poses_rig


def montagem():
    D, nova, poses_rig = estimar_montagem()
    savemat(
        PASTA / "poses_ensaio.mat",
        {
            "D_ensaio": D,
            "G_frontal_ensaio": nova[1],
            "seq": nova[0],
            **{f"T_frente_{c}": t for c, t in poses_rig.items()},
        },
    )


# 4. Estéreo temporal. Oito pontos normalizados, erro de Sampson e DLT.


MAX_ERROR_PX = 4.0
ANGULO_REFERENCIA = 1.0
LOWE_RATIO = 0.80
LOWE_RATIO_HISTORICO = 0.85


def homogeneas(x):
    return np.column_stack((x, np.ones(len(x))))


def normalizar_pontos(x):
    # Auxiliary Texts §9.9: centroide e distância média sqrt(2).
    centro = x.mean(axis=0)
    distancia = np.linalg.norm(x - centro, axis=1).mean()
    if distancia <= np.finfo(float).eps:
        raise ValueError("Amostra sem extensão espacial.")
    s = np.sqrt(2) / distancia
    N = np.array([[s, 0, -s * centro[0]], [0, s, -s * centro[1]], [0, 0, 1]])
    return (homogeneas(x) @ N.T)[:, :2], N


def fundamental(x1, x2):
    # Normalized 8-point algorithm, §9.9.
    a, N1 = normalizar_pontos(x1)
    b, N2 = normalizar_pontos(x2)
    u, v = a.T
    up, vp = b.T
    # Cada correspondência fornece uma linha da equação epipolar bᵀ F a = 0.
    A = np.column_stack((u * up, v * up, up, u * vp, v * vp, vp, u, v, np.ones(len(u))))
    # Para 8 linhas precisamos dos 9 vetores direitos, incluindo o núcleo.
    _, S, Vt = np.linalg.svd(A, full_matrices=(len(A) < 9))
    if np.sum(S > S[0] * max(A.shape) * np.finfo(float).eps) < 8:
        raise ValueError("Amostra degenerada (rank(A) < 8).")
    Fn = Vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(Fn)
    # Anular o menor valor singular reduz o posto da matriz estimada a dois.
    S[-1] = 0
    Fn = U @ np.diag(S) @ Vt
    # Voltamos às coordenadas originais antes de avaliar o erro em píxeis.
    F = N2.T @ Fn @ N1
    return F / np.linalg.norm(F)


def sampson(F, x1, x2):
    # Raiz da distância de Sampson quadrática, em pixels (§9.9).
    a, b = homogeneas(x1), homogeneas(x2)
    Fa = a @ F.T
    Ftb = b @ F
    numerador = np.abs(np.sum(b * Fa, axis=1))
    # A normalização usa as retas epipolares das duas imagens e elimina o efeito da escala de F.
    denominador = np.sqrt(Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2)
    erro = np.full(len(a), np.inf)
    np.divide(numerador, denominador, out=erro, where=denominador > 0)
    return erro


def ransac(x1, x2, limiar=3.0):
    # Estrutura do RANSAC da Parte II; agora o modelo é F, não R,t.
    if len(x1) < 8:
        raise ValueError("São necessárias pelo menos 8 correspondências.")
    rng = np.random.default_rng(0)
    best = np.zeros(len(x1), dtype=bool)
    melhor_erro = np.inf
    p = 0.99
    epsilon = 0.5
    s = 8
    # Admitindo metade das correspondências erradas, calculamos quantas tentativas dão
    # 99% de probabilidade de escolher pelo menos uma amostra de oito pontos corretos.
    N_ransac = int(np.ceil(np.log(1 - p) / np.log(1 - (1 - epsilon) ** s)))
    for _ in range(N_ransac):
        ids = rng.choice(len(x1), s, replace=False)
        try:
            F0 = fundamental(x1[ids], x2[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        err = sampson(F0, x1, x2)
        mask = err < limiar
        media = np.mean(err[mask]) if np.any(mask) else np.inf
        # Em caso de empate no número de pontos aceites, ganha o menor erro médio nesses pontos.
        novo = mask.sum() > best.sum() or (mask.sum() == best.sum() and media < melhor_erro)
        if novo:
            best, melhor_erro = mask.copy(), media
    if best.sum() < 8:
        raise RuntimeError("Não foi possível estimar F robustamente.")
    F = fundamental(x1[best], x2[best])
    # Reavaliar o consenso após o único refit (não há refinamento iterativo).
    err = sampson(F, x1, x2)
    mask = err < limiar
    if mask.sum() < 8:
        raise RuntimeError("F final tem menos de 8 inliers.")
    return F, mask


def triangular(x1, x2, P1, P2):
    # Auxiliary Texts §9.4: M Xh = 0, 4 equações, 4 incógnitas homogéneas.
    xyz = np.full((len(x1), 3), np.nan)
    if not len(x1):
        return xyz
    u, v = np.asarray(x1, dtype=float).T
    up, vp = np.asarray(x2, dtype=float).T
    M = np.stack(
        (
            u[:, None] * P1[2] - P1[0],
            v[:, None] * P1[2] - P1[1],
            up[:, None] * P2[2] - P2[0],
            vp[:, None] * P2[2] - P2[1],
        ),
        axis=1,
    )
    # Cada par de píxeis tem uma matriz 4 × 4. A SVD resolve todos os sistemas de uma vez.
    _, _, Vt = np.linalg.svd(M)
    Xh = Vt[:, -1]
    # Um peso homogéneo quase nulo indica um ponto no infinito. Mantemos NaN na respetiva linha.
    validos = np.abs(Xh[:, 3]) > np.finfo(float).eps
    xyz[validos] = Xh[validos, :3] / Xh[validos, 3:4]
    return xyz


def recuperar_pose(F, K, x1, x2, baseline):
    # §9.10. Mesma câmara, portanto K1 = K2 = K.
    E = K.T @ F @ K
    U, _, Vt = np.linalg.svd(E)
    # Corrigir sinais das bases para garantir rotações próprias (det R=+1).
    if np.linalg.det(U) < 0:
        U[:, -1] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[-1, :] *= -1
    # Uma matriz essencial tem dois valores singulares iguais e um nulo. A escala ainda é livre.
    E = U @ np.diag([1.0, 1.0, 0.0]) @ Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    P1 = K @ np.column_stack((np.eye(3), np.zeros(3)))
    candidatos = []
    # Há duas rotações e dois sentidos possíveis para a translação. A distância percorrida
    # fixa o comprimento do deslocamento e a profundidade nas duas vistas distingue as hipóteses.
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for sinal in (1, -1):
            T = sinal * baseline * U[:, 2]
            P2 = K @ np.column_stack((R, T))
            xyz = triangular(x1, x2, P1, P2)
            xyz2 = xyz @ R.T + T
            ok = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0) & (xyz2[:, 2] > 0)
            candidatos.append((ok.sum(), R, T, P2, xyz, ok))
    ordem = sorted(candidatos, key=lambda a: a[0], reverse=True)
    if ordem[0][0] == 0 or ordem[0][0] == ordem[1][0]:
        raise RuntimeError("Teste de profundidade positiva não distingue uma pose única.")
    _, R, T, P2, xyz, ok = ordem[0]
    return E, R, T, P1, P2, xyz, ok


def reprojecao(xyz, P, x):
    h = homogeneas(xyz) @ P.T
    return np.linalg.norm(h[:, :2] / h[:, 2:3] - x, axis=1)


def angulos_triangulacao(xyz, C2):
    a = xyz
    b = xyz - C2
    # Com raios quase paralelos, um pequeno erro de localização pode alterar muito a profundidade.
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))


def corrigir_distorcao(imagem, K, dist, modelo):
    # Mantemos K na imagem corrigida para usar as mesmas focais nas matrizes de projeção.
    if modelo == "opencv_fisheye":
        return cv.fisheye.undistortImage(imagem, K, dist, Knew=K)
    return cv.undistort(imagem, K, dist, None, K)


def descodificar(video, indices, seqs):
    cap = cv.VideoCapture(str(video))
    frame = -1
    try:
        # Os alvos chegam por ordem. Avançamos com grab e só extraímos a imagem nos instantes pedidos.
        for seq in seqs:
            alvo, pts = indices[seq]
            while frame < alvo:
                if not cap.grab():
                    raise ValueError(f"Vídeo terminou antes do frame {alvo}.")
                frame += 1
            ok, raw = cap.retrieve()
            if not ok or abs(cap.get(cv.CAP_PROP_POS_MSEC) - pts) > 0.5:
                raise ValueError(f"O PTS descodificado difere do esperado no frame {alvo}.")
            yield seq, raw
    finally:
        cap.release()


def iter_caracteristicas(video, indices, seqs, calib, *, guardar_cor=False, largura_max=None, max_features=0):
    K, dist, model = calib["K"], calib["dist"].ravel(), str(calib["model"].item())
    sift = cv.SIFT_create(nfeatures=max_features)
    for seq, raw in descodificar(video, indices, seqs):
        if tuple(calib["image_size"].ravel()) != raw.shape[1::-1]:
            raise ValueError(f"Resolução do vídeo diferente da calibração no SEI {seq}.")
        im = corrigir_distorcao(raw, K, dist, model)
        cinza = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        altura, largura = cinza.shape
        if largura_max is not None and largura > largura_max:
            cinza = cv.resize(cinza, (largura_max, round(altura * largura_max / largura)), interpolation=cv.INTER_AREA)
        keys, descriptors = sift.detectAndCompute(cinza, None)
        pontos = np.asarray([k.pt for k in keys]).reshape(-1, 2)
        if cinza.shape != (altura, largura):
            # A altura arredondada pode alterar a escala vertical. Corrigimos cada eixo em separado.
            pontos = (pontos + 0.5) * [largura / cinza.shape[1], altura / cinza.shape[0]] - 0.5
        features = pontos, descriptors
        if guardar_cor:
            w, h = im.shape[1::-1]
            u, v = np.rint(pontos).astype(int).T
            # O OpenCV usa BGR e indexa por linha e coluna. A nuvem guarda as cores em RGB.
            rgb = im[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1), ::-1]
            features += (rgb,)
        yield seq, features


def indices_correspondentes(desc_a, desc_b, matcher, *, ratio=LOWE_RATIO_HISTORICO):
    m = []
    # O teste de Lowe descarta descritores cujo segundo vizinho é quase tão próximo como o primeiro.
    if desc_a is not None and desc_b is not None and len(desc_b) >= 2:
        m = [
            par[0]
            for par in matcher.knnMatch(desc_a, desc_b, k=2)
            if len(par) == 2 and par[0].distance < ratio * par[1].distance
        ]
    queries = np.array([p.queryIdx for p in m], dtype=int)
    trains = np.array([p.trainIdx for p in m], dtype=int)
    return queries, trains


def correspondencias(A, B, matcher, *, ratio=LOWE_RATIO_HISTORICO):
    queries, trains = indices_correspondentes(A[1], B[1], matcher, ratio=ratio)
    return A[0][queries], B[0][trains], queries


def triangular_par(x, y, P, Q, pose_a, pose_b, *, limiar=MAX_ERROR_PX):
    xyz = triangular(x, y, P, Q)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Guardamos o pior erro das duas vistas para impedir que uma boa projeção esconda a outra.
        e = np.maximum(reprojecao(xyz, P, x), reprojecao(xyz, Q, y))
    valid = np.isfinite(e) & (e <= limiar)
    valid &= (xyz @ P[2, :3] + P[2, 3] > 0) & (xyz @ Q[2, :3] + Q[2, 3] > 0)
    a, b = pose_a[:3, 3], pose_b[:3, 3]
    ang = angulos_triangulacao(xyz - a, b - a)
    return xyz, e, ang, valid


def triplos(A, B, C, matcher, *, ratio=LOWE_RATIO_HISTORICO):
    # O mesmo descritor em C tem de ser encontrado por A→C e A→B→C.
    ab = dict(zip(*indices_correspondentes(A[1], B[1], matcher, ratio=ratio)))
    bc = dict(zip(*indices_correspondentes(B[1], C[1], matcher, ratio=ratio)))
    ac = dict(zip(*indices_correspondentes(A[1], C[1], matcher, ratio=ratio)))
    ids = np.array([(a, b, ac[a]) for a, b in ab.items() if a in ac and bc.get(b) == ac[a]], dtype=int).reshape(-1, 3)
    return A[0][ids[:, 0]], B[0][ids[:, 1]], C[0][ids[:, 2]]


def ler_tempos(video):
    """Verificar PTS de apresentação dos fotogramas contra os pacotes, sem assumir FPS constante."""

    def tempos(tipo, campo):
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            f"-show_{tipo}s",
            "-show_entries",
            f"{tipo}={campo}",
            "-of",
            "json",
            str(video),
        ]
        dados = json.loads(subprocess.check_output(cmd))
        return np.array([float(r[campo]) for r in dados[tipo + "s"]])

    decoded = tempos("frame", "best_effort_timestamp_time")
    t = tempos("packet", "pts_time")
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps do vídeo inválidos ou não crescentes.")
    # Uma diferença no meio da sequência deslocaria todas as associações seguintes com a telemetria.
    if len(decoded) < 2 or len(decoded) > len(t) or not np.allclose(decoded, t[: len(decoded)], rtol=0, atol=1e-6):
        raise ValueError("PTS dos frames e pacotes não coincidem; alinhamento CSV inseguro.")
    if len(decoded) != len(t):
        print(
            f"Aviso: {len(t)} pacotes/SEI, {len(decoded)} frames descodificados; diferença apenas no fim do vídeo.",
            flush=True,
        )
    return t - t[0], len(decoded)


def ler_telemetria(path, t):
    linhas = rows(path)
    seq = np.array([int(l["frame_seq_no"]) for l in linhas])
    v = np.array([float(l["vehicle_speed_mps"]) for l in linhas])
    heading = np.array([float(l["heading_deg"]) for l in linhas])
    if len(v) != len(t):
        raise ValueError(f"CSV: {len(v)} linhas; vídeo: {len(t)} frames. Não é seguro alinhar por índice.")
    if np.any(np.diff(seq) <= 0) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Sequência/velocidade do CSV inválida.")
    # O CSV fornecido tem uma linha SEI por frame do vídeo frontal, na mesma ordem.
    # Uma eventual falha na numeração original não é preenchida artificialmente.
    # A área sob a curva de velocidade dá a distância acumulada em metros, mesmo com intervalos irregulares.
    dist = cumulative_trapezoid(v, t, initial=0.0)
    return seq, v, heading, dist


def stereo(inicio, fim, passo):
    """Referência frontal por pares consecutivos. Valida PTS e recupera a escala pelo SEI."""
    video = next((ROOT / "oeiras").glob("*15-14-37-front.mp4"))
    cal = calibracao("front")
    K = cal["K"]
    pasta = BASE / "front"
    if pasta.exists() and any(pasta.iterdir()):
        raise FileExistsError(f"Use uma cópia com a pasta vazia: {pasta}")
    t, n = ler_tempos(video)
    if fim > t[n - 1]:
        raise ValueError(f"Fim excede o último timestamp ({t[n - 1]:.4f} s).")
    seq, _, _, dist = ler_telemetria(video.with_name(video.stem + "_sei.csv"), t)
    # O início e o fim vêm em segundos. O passo conta fotogramas a partir do mais próximo do início.
    a = int(np.argmin(abs(t - inicio)))
    frames = list(range(a, min(n, np.searchsorted(t, fim, side="right")), passo))
    if len(frames) < 2:
        raise ValueError("Selecione pelo menos dois fotogramas.")
    pasta.mkdir(parents=True, exist_ok=True)
    indices = {i: (i, t[i] * 1000) for i in frames}
    matcher = cv.BFMatcher()
    poses = [np.eye(4)]
    nuvens, cores, tabela = [], [], []
    dados = iter_caracteristicas(video, indices, frames, cal, guardar_cor=True)
    a, A = next(dados)
    for b, B in dados:
        x, y, q = correspondencias(A, B, matcher)
        F, ok = ransac(x, y)
        # Usamos o caminho percorrido entre as duas imagens como aproximação à distância entre centros óticos.
        d = dist[b] - dist[a]
        if d <= 0:
            raise ValueError("Sem movimento métrico no par.")
        E, R, T, P1, P2, xyz, validos = recuperar_pose(F, K, x[ok], y[ok], d)
        # Primeiro registar no referencial da vista A, só então avançar a pose.
        G = poses[-1]
        nuvens.append(xyz[validos] @ G[:3, :3].T + G[:3, 3])
        # Primeiro selecionamos as correspondências que respeitam F e depois os pontos à frente das duas câmaras.
        cores.append(A[2][q[ok][validos]])
        H_rel = transform(R.T, -R.T @ T)
        poses.append(G @ H_rel)
        par = pasta / f"par_{a:04d}_{b:04d}"
        par.mkdir(exist_ok=True)
        savemat(par / "fundamental.mat", dict(F=F, x1=x, x2=y, inliers=ok))
        savemat(
            par / "stereo_transform.mat",
            dict(
                K=K,
                F=F,
                R=R,
                T=T[:, None],
                E=E,
                P1=P1,
                P2=P2,
                C2=H_rel[:3, 3:4],
                baseline=d,
                H_rel=H_rel,
                G_ref=G,
                G_frame=poses[-1],
                frame_ref=a,
                frame=b,
                t_ref_s=t[a],
                t_s=t[b],
            ),
        )
        # O erro de Sampson avalia a geometria epipolar. A reprojeção mede onde caem os pontos 3D recuperados.
        e1 = reprojecao(xyz[validos], P1, x[ok][validos])
        e2 = reprojecao(xyz[validos], P2, y[ok][validos])
        tabela.append(
            [
                a,
                b,
                seq[a],
                seq[b],
                d,
                len(x),
                ok.sum(),
                validos.sum(),
                sampson(F, x, y)[ok].mean(),
                e1.mean(),
                e2.mean(),
                "ok",
            ]
        )
        a, A = b, B
    gravar(
        pasta / "comparacao.csv",
        [
            "frame_ref",
            "frame",
            "seq_ref",
            "seq",
            "baseline_m",
            "matches",
            "inliers",
            "points_3d",
            "sampson_mean_px",
            "reproj1_mean_px",
            "reproj2_mean_px",
            "estado",
        ],
        tabela,
    )
    poses = np.stack(poses)
    savemat(pasta / "trajetoria.mat", dict(G_all=poses, frame_indices=frames, centros_m=poses[:, :3, 3]))
    # Cada par contribui com um número diferente de pontos. As contagens permitem recuperar a sua origem.
    contagens = [len(x) for x in nuvens]
    savemat(
        pasta / "pointcloud_global.mat",
        dict(
            xyz=np.vstack(nuvens),
            rgb=np.vstack(cores),
            frame_ref=frames[0],
            frame_origem=np.repeat(frames[:-1], contagens),
            baseline_m=np.repeat(np.diff(dist[frames]), contagens),
        ),
    )


# 5. Movimento frontal, escala integrada e fusão de rumo e volante.


# Separações iniciais validadas no percurso de Oeiras.
PASSOS_BASE = {"front": 34, "right_pillar": 4, "left_pillar": 3, "right_repeater": 2, "left_repeater": 3, "back": 3}
ENTRE_EIXOS_M = 2.890
FIM_AJUSTE_S = 30.0
LIMIAR_REESTIMAR_GRAUS = 3.0


def movimento(A, B, k, distancia, matcher):
    x, y, _ = correspondencias(A, B, matcher)
    if len(x) < 8:
        raise ValueError("Poucas correspondências na trajetória frontal.")
    G, n = movimento_essencial(x, y, k, distancia)
    if n < 8 or distancia <= 0.0:
        raise ValueError(f"Movimento frontal indeterminado ({n} correspondências, {distancia:.3f} m).")
    return G, n


def calcular_trajetoria(video, indices, chaves, calib, ref, matcher):
    tele = {int(r["frame_seq_no"]): r for r in rows(video.with_name(video.stem + "_sei.csv"))}
    ids = list(indices)
    # Integramos a velocidade em todos os instantes disponíveis, incluindo os que ficam entre duas chaves.
    t = np.array([indices[s][1] for s in ids]) / 1000
    v = np.array([float(tele[s]["vehicle_speed_mps"]) for s in ids])
    dist = dict(zip(ids, cumulative_trapezoid(v, t, initial=0.0)))
    ref_ids = ref["seq"].ravel()
    conhecidas = dict(zip(ref_ids, ref["G_frontal_ensaio"]))
    poses, inliers = [], []
    anterior = None
    for i, (s, feats) in enumerate(iter_caracteristicas(video, indices, chaves, calib)):
        if i == 0:
            poses.append(np.eye(4))
            inliers.append("")
        else:
            a = chaves[i - 1]
            # Se o trecho já foi calibrado com os marcos, reutilizamos o movimento entre as duas poses.
            if a in conhecidas and s in conhecidas:
                delta = np.linalg.solve(conhecidas[a], conhecidas[s])
                n = ""
            else:
                delta, n = movimento(anterior, feats, calib["K"], dist[s] - dist[a], matcher)
            poses.append(poses[-1] @ delta)
            inliers.append(n)
        anterior = feats
    # A extensão começa antes do trecho original. Mudamos a origem para a primeira pose desse trecho.
    poses = np.linalg.solve(poses[chaves.index(ref_ids[0])], np.stack(poses))
    if not np.allclose(poses[[chaves.index(s) for s in ref_ids]], ref["G_frontal_ensaio"]):
        raise ValueError("A extensão perdeu a referência do trecho original.")
    return poses, inliers


def rumo(poses):
    # Projetamos o eixo ótico no plano XZ e eliminamos os saltos de uma volta na passagem por ±180°.
    return np.rad2deg(np.unwrap(np.arctan2(poses[:, 0, 2], poses[:, 2, 2])))


def ler_sensores(video, chaves, poses):
    indices = frame_index(video)
    dados = {int(r["frame_seq_no"]): r for r in rows(video.with_name(video.stem + "_sei.csv"))}
    ids = np.array([s for s in indices if chaves[0] <= s <= chaves[-1]])
    u = np.searchsorted(ids, chaves)
    if not np.array_equal(ids[u], chaves):
        raise ValueError("Faltam instantes frontais no SEI.")
    ts = np.array([indices[s][1] for s in ids]) / 1000

    def canal(c):
        v = np.array([float(dados[s][c]) for s in ids])
        if not np.isfinite(v).all():
            raise ValueError(f"Leituras inválidas em {c}.")
        return v

    vel = canal("vehicle_speed_mps")
    volante = canal("steering_wheel_angle")
    heading = np.rad2deg(np.unwrap(np.deg2rad(canal("heading_deg"))))[u]
    tempo = ts[u]
    # O rumo absoluto e o visual passam a ter o mesmo zero na pose de referência.
    ref = np.flatnonzero(np.max(np.abs(poses - np.eye(4)), axis=(1, 2)) < 1e-8).item()
    heading -= heading[ref]
    viragem_visual = np.diff(rumo(poses))
    treino = tempo[1:] <= FIM_AJUSTE_S

    def prever_volante(p):
        # Modelo de bicicleta. Ganho e zero do volante ajustados só à visão antes dos 30 s.
        roda = np.deg2rad(p[0] * (volante - p[1]))
        # A taxa de viragem está em radianos por segundo. Integramos antes de amostrar nas chaves.
        taxa = vel * np.tan(roda) / ENTRE_EIXOS_M
        integral = cumulative_trapezoid(taxa, ts, initial=0.0)
        return np.diff(np.rad2deg(integral[u]))

    fit = least_squares(
        lambda p: (prever_volante(p) - viragem_visual)[treino],
        [0.0, 0.0],
        bounds=([-0.2, -20.0], [0.2, 20.0]),
        loss="soft_l1",
        f_scale=0.3,
    )
    if not fit.success or abs(fit.x[0]) < 1e-6:
        raise RuntimeError("A relação do volante ficou indeterminada.")
    return indices, tempo, ref, heading, prever_volante(fit.x), fit.x


def recompor(poses, ref, substituicoes):
    # Substituir um movimento altera também todas as poses seguintes na cadeia.
    incrementos = np.linalg.inv(poses[:-1]) @ poses[1:]
    for i, delta in substituicoes.items():
        incrementos[i] = delta
    novas = [np.eye(4)]
    for delta in incrementos:
        novas.append(novas[-1] @ delta)
    return np.linalg.inv(novas[ref]) @ np.stack(novas)


def fundir_rumo(poses, ref, heading, curva_volante=None):
    novas = poses.copy()
    yaw = rumo(novas)
    # Pesos da otimização em graus: incrementos visuais 0,3°, rumo absoluto 1,5°,
    # incrementos do volante 0,6°. Fixa-se o zero na frontal da referência comum.
    I = np.eye(len(yaw))
    diff = np.diff(I, axis=0)
    matrizes = [diff / 0.3, I / 1.5]
    observacoes = [np.diff(yaw) / 0.3, heading / 1.5]
    if curva_volante is not None:
        matrizes.append(diff / 0.6)
        observacoes.append(curva_volante / 0.6)
    # Retirar esta coluna equivale a impor exatamente zero no instante de referência.
    A = np.delete(np.vstack(matrizes), ref, axis=1)
    obs = np.concatenate(observacoes)
    fit = least_squares(lambda v: A @ v - obs, np.delete(yaw, ref), jac=lambda _: A.copy(), loss="soft_l1")
    if not fit.success:
        raise RuntimeError(fit.message)
    cor = np.insert(fit.x, ref, 0.0) - yaw
    rot = Rotation.from_euler("y", cor, degrees=True).as_matrix()
    novas[:, :3, :3] = rot @ novas[:, :3, :3]
    # Rodamos cada deslocamento pela correção média nos seus extremos. O comprimento mantém-se.
    meio = Rotation.from_euler("y", (cor[1:] + cor[:-1]) / 2, degrees=True)
    desloc = meio.apply(np.diff(novas[:, :3, 3], axis=0))
    xyz = np.vstack((np.zeros(3), desloc.cumsum(axis=0)))
    novas[:, :3, 3] = xyz - xyz[ref]
    return novas


def reestimar_pares(video, indices, chaves, poses, heading, curva_volante, tabela):
    """Corrige movimentos visuais com uma viragem incoerente com os sensores."""
    curvas = np.diff(rumo(poses))
    curva_h = np.diff(heading)
    suspeitos = np.flatnonzero(abs(curvas - curva_h) > LIMIAR_REESTIMAR_GRAUS)
    substituicoes = {}
    if not len(suspeitos):
        return substituicoes

    k = calibracao("front")
    alvos = sorted({chaves[i + j] for i in suspeitos for j in (0, 1)})
    feats = dict(iter_caracteristicas(video, indices, alvos, k))
    matcher = cv.BFMatcher()

    for i in suspeitos:
        a, b = chaves[i : i + 2]
        x, y, _ = correspondencias(feats[a], feats[b], matcher)
        # A nova estimativa mantém a distância percorrida no par original.
        distancia = np.linalg.norm(poses[i + 1, :3, 3] - poses[i, :3, 3])
        delta, n = movimento_essencial(x, y, k["K"], distancia, cv.USAC_MAGSAC)
        if delta is None:
            continue
        ang = np.diff(rumo(np.stack([poses[i], poses[i] @ delta]))).item()
        anterior = int(tabela[i + 1] or 0)
        # Só trocamos o par se o novo movimento mantiver apoio visual e concordar com os dois sensores.
        # O volante também tem de confirmar que a estimativa antiga era suspeita.
        aceita_h = bool(n >= max(8, anterior) and abs(ang - curva_h[i]) < LIMIAR_REESTIMAR_GRAUS)
        aceita_v = bool(
            aceita_h
            and abs(curvas[i] - curva_volante[i]) > LIMIAR_REESTIMAR_GRAUS
            and abs(ang - curva_volante[i]) < LIMIAR_REESTIMAR_GRAUS
        )
        if aceita_v:
            substituicoes[i] = delta

    return substituicoes


def corrigir_trajetoria(video, chaves, P, inliers):
    ix, _, ref, heading, volante, _ = ler_sensores(video, chaves, P)
    subs = reestimar_pares(video, ix, chaves, P, heading, volante, inliers)
    G = fundir_rumo(recompor(P, ref, subs), ref, heading, volante)
    assert np.allclose(G[ref], np.eye(4)) and np.allclose(np.linalg.det(G[:, :3, :3]), 1.0)
    desloc = np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1)
    if not np.allclose(desloc, np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)):
        raise ValueError("A escala métrica da base foi alterada.")
    return G


# 6. Triangulação no referencial comum e fusão por voxels.


def voxelizar(xyz, rgb, *, voxel_size=0.01, max_voxels=5_000_000, devolver_indices=False):
    if voxel_size <= 0 or (max_voxels is not None and max_voxels < 1):
        raise ValueError("Resolução ou limite de voxels inválido.")
    while True:
        # O arredondamento para baixo mantém as células do mesmo tamanho dos dois lados da origem.
        voxels = np.floor(xyz / voxel_size).astype(np.int64)
        # A codificação conserva a ordem lexicográfica e evita ordenar três colunas
        # inteiras quando a nuvem contém milhões de observações.
        offset = 1 << 20
        if len(voxels) and voxels.min() >= -offset and voxels.max() < offset:
            chaves = ((voxels[:, 0] + offset) << 42) | ((voxels[:, 1] + offset) << 21) | (voxels[:, 2] + offset)
            del voxels
            ocupados, indices = np.unique(chaves, return_inverse=True)
            del chaves
        # Se alguma coordenada ultrapassar os 21 bits disponíveis, agrupamos diretamente pelos três índices.
        else:
            ocupados, indices = np.unique(voxels, axis=0, return_inverse=True)
        if max_voxels is None or len(ocupados) <= max_voxels:
            break
        # Ao exceder o limite, aumentamos o lado do voxel e voltamos a agrupar os pontos originais.
        voxel_size *= 1.01
    indices = indices.ravel()
    # Cada célula ocupada recebe a posição e a cor médias. O índice inverso liga cada observação à célula.
    contagens = np.bincount(indices)
    xyz = np.column_stack([np.bincount(indices, weights=xyz[:, d]) / contagens for d in range(3)])
    rgb = np.column_stack([np.bincount(indices, weights=rgb[:, d]) / contagens for d in range(3)])
    resultado = xyz, np.clip(np.rint(rgb), 0, 255).astype(np.uint8), voxel_size, contagens
    return (*resultado, indices) if devolver_indices else resultado


CAMPOS = ("xyz", "rgb", "camera_id", "seq_inicio", "seq_fim", "reprojecao_max_px", "angulo_graus")


def projecoes(base, c, seqs, K):
    # Interpolamos a frontal no instante de cada imagem e aplicamos a montagem fixa dessa câmara.
    cams = interpolate(base["seq_trajetoria"].ravel(), base["G_frontal"], seqs) @ base[f"T_frente_{c}"]
    return dict(zip(seqs, zip(cams, K @ np.linalg.inv(cams)[:, :3])))


def triangulacao(base, c, video, indices, pares, *, ratio=LOWE_RATIO_HISTORICO, inicial=False, reduzir=False):
    """Cada par tem um único início e fim. Só as vistas ainda em uso ficam em memória."""
    cal = calibracao(c)
    camera_id = CAMERAS.index(c) + 1
    # O fim do par indica qual das vistas anteriores devemos ir buscar à memória.
    finais = {b: a for a, b in pares}
    inicios = set(finais.values())
    seqs = sorted(inicios.union(finais))
    cams = projecoes(base, c, seqs, cal["K"])
    matcher = cv.BFMatcher()
    cache, registos = {}, []
    dados = {k: [] for k in CAMPOS}
    for b, B in iter_caracteristicas(
        video,
        indices,
        seqs,
        cal,
        guardar_cor=True,
        largura_max=1280 if reduzir else None,
        max_features=2000 if reduzir else 0,
    ):
        if b in finais:
            a = finais[b]
            A = cache.pop(a)
            x, y, q = correspondencias(A, B, matcher, ratio=ratio)
            if inicial:
                # A primeira triangulação lia uma cache de coordenadas em precisão simples.
                x, y = x.astype(np.float32).astype(float), y.astype(np.float32).astype(float)
            U, P = cams[a]
            V, Q = cams[b]
            xyz, e, ang, ok = triangular_par(x, y, P, Q, U, V)
            # A reprojeção pode ser boa mesmo com pouca paralaxe. Exigimos também um ângulo mínimo entre raios.
            ok &= ang >= ANGULO_REFERENCIA
            n = int(ok.sum())
            valores = (
                xyz[ok],
                A[2][q[ok]],
                np.full(n, camera_id, np.uint8),
                np.full(n, a, np.int32),
                np.full(n, b, np.int32),
                e[ok],
                ang[ok],
            )
            for k, v in zip(CAMPOS, valores):
                dados[k].append(v)
            registos.append([c, a, b, len(q), n])
        # A imagem que fecha um par pode abrir o seguinte.
        if b in inicios:
            cache[b] = B
    return {k: np.concatenate(v) for k, v in dados.items()}, registos


def combinar(nuvens):
    return {k: np.concatenate([n[k] for n in nuvens]) for k in CAMPOS}


def sequencias():
    videos = videos_oeiras()
    indices = {c: indice_descodificavel(p) for c, p in videos.items()}
    # Só estes instantes têm imagens descodificáveis nas seis câmaras.
    comuns = sorted(set.intersection(*(set(d) for d in indices.values())))
    return videos, indices, comuns


def percurso():
    videos, indices, comuns = sequencias()
    ref = loadmat(PASTA / "poses_ensaio.mat")
    inicio_ref = int(ref["seq"].ravel()[0])
    # Mesma grelha temporal de 18 frames do trecho original, incluindo as extremidades.
    alvos = range(comuns[0] + (inicio_ref - comuns[0]) % 18, comuns[-1] + 1, 18)
    # Para cada alvo, escolhemos o SEI comum mais próximo. O conjunto evita repetir uma chave.
    chaves = sorted({comuns[0], comuns[-1], *(min(comuns, key=lambda s: abs(s - a)) for a in alvos)})
    poses, inliers = calcular_trajetoria(
        videos["front"], indices["front"], chaves, calibracao("front"), ref, cv.BFMatcher()
    )
    G = corrigir_trajetoria(videos["front"], np.asarray(chaves), poses, inliers)
    base = {f"T_frente_{c}": ref[f"T_frente_{c}"] for c in CAMERAS}
    base.update(G_frontal=G, seq_trajetoria=np.array(chaves), cameras=list(CAMERAS))
    nuvens, tabela = [], []
    for c, passo in PASSOS_BASE.items():
        # O início extra permite fechar um par no último instante comum.
        starts = sorted(a for a in {*chaves, comuns[-1] - passo} if a in comuns and a + passo in comuns)
        pares = [(a, a + passo) for a in starts]
        dados, registos = triangulacao(base, c, videos[c], indices[c], pares, inicial=True)
        nuvens.append(dados)
        tabela.extend(registos)
    TELEMETRIA.mkdir(parents=True, exist_ok=True)
    gravar(PERCURSO / "pares.csv", ["camara", "seq_inicio", "seq_fim", "matches", "pontos"], tabela)
    savemat(TELEMETRIA / "oeiras_heading_volante.mat", {**base, **combinar(nuvens)})


def voxelizar_componentes(destino, componentes, base=None):
    """Guarda uma única nuvem por etapa e transporta as poses sem alterar o referencial."""
    xyz, rgb, voxel, suporte = voxelizar(
        np.vstack([d["xyz"] for d in componentes]), np.vstack([d["rgb"] for d in componentes])
    )
    dados = dict(xyz=xyz, rgb=rgb, voxel_size_m=voxel, suporte_voxel=suporte)
    if base is not None:
        dados.update(
            {
                k: v
                for k, v in base.items()
                if k.startswith("T_frente_") or k in ("G_frontal", "seq_trajetoria", "lowe_ratio")
            }
        )
    guardar_observacoes(destino, dados)


# 7. Seleção de baseline por ocupação e erro em terceira vista.
PASSOS = range(1, 37)
INSTANTES = 18
VOXEL_M = 0.01


def classificar_passos(base, c, video, ix, starts, passos, reduzida):
    """Ordenar pelo número de voxels por par, desempatar pela cobertura e menor passo."""
    cal = calibracao(c)
    matcher = cv.BFMatcher()
    alvos = sorted({s + d for s in starts for d in (0, *passos)})
    mats = projecoes(base, c, alvos, cal["K"])
    feats = dict(
        iter_caracteristicas(
            video, ix, alvos, cal, largura_max=800 if reduzida else None, max_features=1300 if reduzida else 0
        )
    )
    pontuacao = {}
    for d in passos:
        ocupacao, todos = [], []
        for a in starts:
            b = a + d
            A, P = mats[a]
            B, Q = mats[b]
            x, y, _ = correspondencias(feats[a], feats[b], matcher)
            xyz, _, ang, ok = triangular_par(x, y, P, Q, A, B)
            # Várias correspondências na mesma célula de 1 cm contam uma só vez para medir a cobertura.
            coords = np.floor(xyz[ok & (ang >= ANGULO_REFERENCIA)] / VOXEL_M).astype(np.int64)
            ocupacao.append(len(np.unique(coords, axis=0)))
            todos.append(coords)
        unicos = len(np.unique(np.vstack(todos), axis=0))
        # Em caso de empate na mediana comparamos o mínimo por par, a cobertura total e, por fim, o passo.
        pontuacao[d] = (np.median(ocupacao), min(ocupacao), unicos, -d)
    return sorted(passos, key=pontuacao.get, reverse=True)


def validar_passo(base, c, video, ix, antigo, novo):
    """Comparação emparelhada por correspondências com uma terceira imagem comum."""
    matcher = cv.BFMatcher()
    chaves = base["seq_trajetoria"].ravel()
    # A imagem de teste fica depois dos dois pares e não entra na triangulação de nenhum deles.
    dist = max(antigo, novo) + 2
    candidatos = [s for s in chaves if s + dist <= chaves[-1] and all(s + d in ix for d in (0, antigo, novo, dist))]
    amostra = np.array(candidatos)[np.linspace(0, len(candidatos) - 1, 12).round().astype(int)]
    alvos = sorted({s + d for s in amostra for d in (0, antigo, novo, dist)})
    cal = calibracao(c)
    feats = dict(iter_caracteristicas(video, ix, alvos, cal))
    mats = projecoes(base, c, alvos, cal["K"])
    antes, depois = [], []
    for s in amostra:
        teste = s + dist
        erros = []
        _, U = mats[teste]
        for passo in (antigo, novo):
            b = s + passo
            x, y, z = triplos(feats[s], feats[b], feats[teste], matcher)
            A, P = mats[s]
            B, Q = mats[b]
            xyz, _, ang, ok = triangular_par(x, y, P, Q, A, B)
            with np.errstate(divide="ignore", invalid="ignore"):
                e = reprojecao(xyz, U, z)
            ok &= (ang >= ANGULO_REFERENCIA) & np.isfinite(e) & (xyz @ U[2, :3] + U[2, 3] > 0)
            erros.append({tuple(np.r_[a, b]): v for a, b, v in zip(x[ok], z[ok], e[ok])})
        # Cruzamos os píxeis de início e de teste para comparar exatamente os mesmos marcos.
        ambos = sorted(erros[0].keys() & erros[1].keys())
        antes.extend(erros[0][q] for q in ambos)
        depois.extend(erros[1][q] for q in ambos)
    # A mediana tem de melhorar sem agravar o percentil 90 do erro.
    return bool(
        antes and np.median(depois) < np.median(antes) and np.percentile(depois, 90) <= np.percentile(antes, 90)
    )


def nuvem_camara(base, c):
    sel = base["camera_id"].ravel() == CAMERAS.index(c) + 1
    return {k: (base[k] if k in ("xyz", "rgb") else base[k].ravel())[sel] for k in CAMPOS}


def baselines():
    BASELINES.mkdir(exist_ok=True)
    videos, indices, comuns = sequencias()
    base = loadmat(TELEMETRIA / "oeiras_heading_volante.mat")
    seqs = base["seq_trajetoria"].ravel()
    # Os instantes de partida precisam de admitir todos os passos para a comparação ser justa.
    candidatos = np.array(
        [s for s in seqs if s + max(PASSOS) <= seqs[-1] and all(s + d in comuns for d in range(max(PASSOS) + 1))]
    )
    if len(candidatos) < INSTANTES:
        raise ValueError(f"Só há {len(candidatos)} instantes utilizáveis em todas as câmaras.")
    starts = candidatos[np.rint(np.linspace(0, len(candidatos) - 1, INSTANTES)).astype(int)]
    originais = rows(PERCURSO / "pares.csv")
    nuvens, selecionadas, decisoes, tabela = [], [], [], []
    for c, antigo in PASSOS_BASE.items():
        video, ix = videos[c], indices[c]
        # Só os três melhores passos da seleção rápida e o passo original passam à resolução nativa.
        ranking = classificar_passos(base, c, video, ix, starts, PASSOS, True)
        melhores = sorted({antigo, *ranking[:3]})
        passo = classificar_passos(base, c, video, ix, starts, melhores, False)[0]
        # A lateral esquerda manteve o passo anterior no estudo de Oeiras.
        if c == "left_repeater":
            passo = antigo
        anterior = nuvem_camara(base, c)
        atual = anterior
        aceitar = False
        iniciais = [int(r["seq_inicio"]) for r in originais if r["camara"] == c]
        if passo != antigo:
            pares = [(s, s + passo) for s in iniciais if s + passo in ix and s + passo <= seqs[-1]]
            atual, registos = triangulacao(base, c, video, ix, pares)
            tabela.extend(registos)
            comum = np.isin(anterior["seq_inicio"], [a for a, _ in pares])

            def ocupacao(xyz):
                return len(np.unique(np.floor(xyz / VOXEL_M).astype(np.int64), axis=0))

            # Além do erro na terceira vista, verificamos a cobertura para os mesmos instantes de partida.
            aceitar = validar_passo(base, c, video, ix, antigo, passo) and ocupacao(atual["xyz"]) >= ocupacao(
                anterior["xyz"][comum]
            )
        else:
            for r in originais:
                if r["camara"] == c:
                    tabela.append([c, r["seq_inicio"], r["seq_fim"], r["matches"], r["pontos"]])
        decisoes.append([c, passo if aceitar else antigo, aceitar])
        # Guardamos a experiência completa à parte. Só as escolhas validadas entram na nuvem conjunta.
        nuvens.append(atual)
        selecionadas.append(atual if aceitar else anterior)
    savemat(BASELINES / "triangulacao.mat", combinar(nuvens))
    gravar(BASELINES / "passos_validados.csv", ["camara", "passo_final", "mudou"], decisoes)
    gravar(BASELINES / "pares.csv", ["camara", "seq_a", "seq_b", "matches", "pontos"], tabela)
    voxelizar_componentes(BASELINES / "oeiras_baselines_validadas.mat", selecionadas, base)


def densificar_pares(ratio=LOWE_RATIO_HISTORICO):
    """Duas passagens com pares idênticos. Só a segunda volta a extrair os pares originais."""
    historico = ratio == LOWE_RATIO_HISTORICO
    pasta = SIFT if historico else SAIDA_LOWE
    pasta.mkdir(exist_ok=True)
    base = loadmat(TELEMETRIA / "oeiras_heading_volante.mat")
    s = base["seq_trajetoria"].ravel()
    # A grelha mais densa passa pelo SEI de referência e acrescenta inícios a cada seis sequências.
    origem = s[0] + (80533 - s[0]) % 6
    videos, indices, comuns = sequencias()
    if historico:
        traseira = loadmat(BASELINES / "triangulacao.mat")
    else:
        originais = rows(PERCURSO / "pares.csv")
        revistos = rows(BASELINES / "pares.csv")
        adicionais = rows(SIFT / "pares_adicionais.csv")
        base["lowe_ratio"] = ratio
    nuvens, tabela = [], []
    for r in rows(BASELINES / "passos_validados.csv"):
        c, d = r["camara"], int(r["passo_final"])
        # Na entrega original apenas a traseira usava os pares recalculados.
        if historico:
            ant = nuvem_camara(traseira if c == "back" else base, c)
            usados = set(ant["seq_inicio"]) | set(s)
            pares = [
                (a, a + d)
                for a in range(origem, s[-1] - d + 1, 6)
                if a not in usados and a in comuns and a + d in comuns
            ]
        else:
            if c == "back":
                iniciais = [(int(p["seq_a"]), int(p["seq_b"])) for p in revistos if p["camara"] == c]
            else:
                iniciais = [(int(p["seq_inicio"]), int(p["seq_fim"])) for p in originais if p["camara"] == c]
            # Repetimos os mesmos pares com o novo limiar de Lowe para manter a amostragem temporal.
            pares = [(int(p["seq_a"]), int(p["seq_b"])) for p in adicionais if p["camara"] == c]
            if any(b - a != d for a, b in iniciais + pares):
                raise ValueError(f"Passo da câmara {c} difere da referência validada.")
            ant, _ = triangulacao(base, c, videos[c], indices[c], iniciais, ratio=ratio)
        novos, registos = triangulacao(base, c, videos[c], indices[c], pares, ratio=ratio, reduzir=True)
        nuvens.extend([ant, novos])
        tabela.extend(registos)
    gravar(pasta / "pares_adicionais.csv", ["camara", "seq_a", "seq_b", "matches", "pontos"], tabela)
    voxelizar_componentes(pasta / "oeiras_densificada.mat", nuvens, base)


# 8. Interface dos dois ficheiros MAT de âncoras. Não usar as poses refinadas posteriores.


def camera_table(geometry, name, calibration, video, indices, pairs, extra):
    """Emit 0-based picture indices and undistorted native-pixel projections."""
    ordered = np.asarray(sorted(pairs + extra), dtype=int)
    counts = ordered[:, 2]
    ordered = ordered[:, :2]
    # Uma imagem pode participar em vários pares. Cada SEI só precisa de uma entrada na tabela de poses.
    seq = np.unique(ordered)
    K = calibration["K"]
    T = geometry["T_frente_" + name]
    anchors = geometry["seq_trajetoria"]
    poses = interpolate(anchors, geometry["G_frontal"], seq) @ T
    inverse = np.linalg.inv(poses)
    # O índice e o tempo são locais ao vídeo. Os pares continuam identificados pelo SEI.
    frame, pts_ms = np.asarray([indices[s] for s in seq]).T
    return {
        "video": video.name,
        "K": K,
        "distorcao_original": calibration["dist"],
        "modelo_original": calibration["model"],
        "resolucao_largura_altura": calibration["image_size"],
        "T_frente_camera": T,
        "seq_sei": seq,
        "frame_index_0": frame.astype(int),
        "tempo_video_s": pts_ms / 1000,
        "T_mundo_camera": poses,
        "T_camera_mundo": inverse,
        "P_pixel_corrigido": K @ inverse[:, :3],
        "pose_frontal_em_chave": np.isin(seq, anchors),
        "pares_seq_sei": ordered,
        "par_adicional": np.isin(ordered[:, 0], [a for a, _, _ in extra]),
        "pontos_validos_por_par": counts,
    }


def exportar_camaras():
    dst = ROOT / "handoff"
    dst.mkdir(exist_ok=True)
    changed = {r["camara"] for r in rows(BASELINES / "passos_validados.csv") if r["mudou"] == "True"}
    first, revised, added = (
        rows(PERCURSO / "pares.csv"),
        rows(BASELINES / "pares.csv"),
        rows(SIFT / "pares_adicionais.csv"),
    )
    inputs = [BASELINES / "oeiras_baselines_validadas.mat", SIFT / "oeiras_densificada.mat"]
    names = ["oeiras_gaussian_splatting.mat", "oeiras_densificada_calibracao_poses.mat"]
    data = [loadmat(path, simplify_cells=True) for path in inputs]
    # As duas nuvens partilham as poses e a origem. Podem ser sobrepostas sem novo alinhamento.
    for key in ["G_frontal", "seq_trajetoria"] + ["T_frente_" + cam for cam in CAMERAS]:
        np.testing.assert_array_equal(data[0][key], data[1][key])
    seq = data[0]["seq_trajetoria"]
    np.testing.assert_allclose(data[0]["G_frontal"][list(seq).index(80533)], np.eye(4), atol=1e-8)
    cameras = [{}, {}]
    observations = []
    for path in (BASELINES.parent / "oeiras_heading_volante.mat", BASELINES / "triangulacao.mat"):
        observations.append(loadmat(path, variable_names=["camera_id", "seq_inicio", "seq_fim"], simplify_cells=True))
    for camera_id, cam in enumerate(CAMERAS, 1):
        video = ROOT / "oeiras" / f"2026-12-04_15-14-37-{cam}.mp4"
        indices = indice_descodificavel(video)
        cal = calibracao(cam, simplify_cells=True)
        if cam in changed:
            pairs = [(int(r["seq_a"]), int(r["seq_b"])) for r in revised if r["camara"] == cam]
        else:
            pairs = [(int(r["seq_inicio"]), int(r["seq_fim"])) for r in first if r["camara"] == cam]
        obs = observations[int(cam in changed)]
        sel = obs["camera_id"] == camera_id
        series = np.column_stack([obs[k][sel] for k in ("seq_inicio", "seq_fim")])
        # Contamos as observações antes da fusão. Um par sem pontos aceites mantém uma entrada com zero.
        unique, totals = np.unique(series, axis=0, return_counts=True)
        counts = dict(zip(map(tuple, unique), totals))
        pairs = [(a, b, counts.get((a, b), 0)) for a, b in pairs]
        extra = [(int(r["seq_a"]), int(r["seq_b"]), int(r["pontos"])) for r in added if r["camara"] == cam]
        # A segunda tabela inclui também os instantes usados na densificação.
        for j in range(2):
            cameras[j][cam] = camera_table(data[j], cam, cal, video, indices, pairs, extra if j else [])
    for name, geometry, table in zip(names, data, cameras):
        fields = {k: geometry[k] for k in ("xyz", "rgb", "voxel_size_m", "G_frontal", "seq_trajetoria")}
        fields.update(
            camaras=table,
            referencia_seq_sei=80533,
            unidade="metros",
            eixos="X direita, Y baixo, Z frente na frontal de referencia",
            T_referencial_anterior_para_denso=np.eye(4),
        )
        with (dst / name).open("xb") as f:
            savemat(f, fields, long_field_names=True, do_compression=True)
        print(dst / name)


# 9. Densificação inicial por fluxo ótico com confirmação numa terceira vista.


MEIA_LARGURA_M = 1.65
LATERAIS = ("right_pillar", "left_pillar", "right_repeater", "left_repeater")
LARGURA = 1152
PASSO = 12
BASELINE_M = 0.18


def coordenadas_percurso(xyz, centros, arco):
    """Projeção no segmento horizontal mais próximo da trajetória."""
    percurso = centros[:, [0, 2]]
    # A árvore encontra o centro mais próximo em planta. Testamos também os segmentos vizinhos
    # porque a projeção mais próxima pode cair entre dois centros.
    _, vizinhos = cKDTree(percurso).query(xyz[:, [0, 2]], workers=4)
    candidatos = np.clip(vizinhos[:, None] + np.arange(-2, 2), 0, len(centros) - 2)
    vetores = percurso[candidatos + 1] - percurso[candidatos]
    deslocamento = xyz[:, None, [0, 2]] - percurso[candidatos]
    comprimento = np.linalg.norm(vetores, axis=2)
    # Limitamos a projeção ao segmento para não prolongar artificialmente a trajetória nas curvas.
    u = np.clip(np.sum(deslocamento * vetores, axis=2) / np.maximum(comprimento**2, 1e-12), 0, 1)
    delta = deslocamento - u[:, :, None] * vetores
    j = np.argmin(np.sum(delta**2, axis=2), axis=1)
    i = np.arange(len(xyz))
    segmento = candidatos[i, j]
    u = u[i, j]
    v = vetores[i, j]
    delta = delta[i, j]
    # O sinal distingue os lados da via. Ao avançar segundo Z, a distância é positiva à direita.
    lateral = (v[:, 1] * delta[:, 0] - v[:, 0] * delta[:, 1]) / np.maximum(comprimento[i, j], 1e-12)
    lateral = np.copysign(np.linalg.norm(delta, axis=1), lateral)
    s = arco[segmento] * (1 - u) + arco[segmento + 1] * u
    # Como Y cresce para baixo, o chão fica a uma altura relativa positiva em relação à câmara.
    altura = xyz[:, 1] - (centros[segmento, 1] * (1 - u) + centros[segmento + 1, 1] * u)
    return s, lateral, altura


def ajustar_estrada(xyz, centros, arco):
    """Ajusta alturas locais do chão em células, reservando 20% das células."""
    s, l, h = coordenadas_percurso(xyz, centros, arco)
    ok = (abs(l) <= 2.2) & (h >= 1.05) & (h <= 2.05)
    s, l, h = s[ok], l[ok], h[ok]
    # Usamos uma altura representativa por célula de 25 cm para as zonas densas não dominarem o ajuste.
    celulas, inv = np.unique(np.floor(np.c_[s, l] / 0.25).astype(np.int32), axis=0, return_inverse=True)
    inv = inv.ravel()
    ordem = np.lexsort((h, inv))
    n = np.bincount(inv)
    inicio = np.r_[0, np.cumsum(n[:-1])]
    altura = h[ordem[inicio + (n - 1) // 2]]
    xy = (celulas + 0.5) * 0.25
    rng = np.random.default_rng(42)
    # Sorteamos células inteiras para evitar que pontos da mesma célula entrem no treino e no teste.
    treino = rng.random(len(xy)) >= 0.2
    ancoras = np.linspace(0, arco[-1], int(np.ceil(arco[-1] / 2)) + 1)
    modelos = np.full((len(ancoras), 3), np.nan)
    suporte = np.zeros(len(ancoras), int)
    for j, a in enumerate(ancoras):
        perto = treino & (abs(xy[:, 0] - a) <= 3.5)
        p = xy[perto] - [a, 0]
        z = altura[perto]
        if len(p) < 12:
            continue
        # O plano combina a altura no eixo da via com o declive longitudinal e o transversal.
        M = np.column_stack((np.ones(len(p)), p))
        peso = np.exp(-0.5 * (p[:, 0] / 2.3) ** 2) * (1 + 1.5 * (abs(p[:, 1]) < 1.35))
        # Três células definem um plano desde que não estejam alinhadas.
        ids = np.array([rng.choice(len(p), 3, replace=False) for _ in range(160)])
        det = abs(np.linalg.det(M[ids])) > 1e-5
        coefs = np.linalg.solve(M[ids][det], z[ids][det, :, None])[:, :, 0]
        coefs = np.vstack((coefs, [1.55, 0, 0], [np.median(z), 0, 0]))
        coefs = coefs[
            (coefs[:, 0] >= 1.15) & (coefs[:, 0] <= 1.95) & (abs(coefs[:, 1]) <= 0.16) & (abs(coefs[:, 2]) <= 0.20)
        ]
        if not len(coefs):
            continue
        resid = abs(M @ coefs.T - z[:, None])
        # O voto de cada célula diminui com o erro e desaparece a partir dos 18 cm.
        melhor = coefs[np.argmax(peso @ np.maximum(0, 1 - resid / 0.18))]
        aceites = abs(M @ melhor - z) < 0.15
        if aceites.sum() < 8 or np.ptp(p[aceites, 0]) < 1.0:
            continue
        # A regularização do declive transversal evita extrapolar um plano mal condicionado.
        pp = np.sqrt(peso[aceites])
        A = np.vstack((M[aceites] * pp[:, None], [0, 2.0, 0], [0, 0, 2.0]))
        b = np.r_[z[aceites] * pp, 0.0, 0.0]
        pars = np.linalg.lstsq(A, b, rcond=None)[0]
        if not (1.1 <= pars[0] <= 2.0 and abs(pars[1]) <= 0.2 and abs(pars[2]) <= 0.2):
            continue
        modelos[j] = pars
        suporte[j] = aceites.sum()
    validos = np.isfinite(modelos[:, 0])
    if validos.sum() < 4:
        raise ValueError("Poucas secções de chão na nuvem.")
    # A variação longitudinal fica descrita pelas alturas sucessivas no centro da via.
    # Interpolamos também o declive transversal para estimar a altura fora do eixo.
    centro = np.interp(ancoras, ancoras[validos], modelos[validos, 0])
    declive = np.interp(ancoras, ancoras[validos], modelos[validos, 2])
    centro = gaussian_filter1d(centro, 0.8, mode="nearest")
    declive = gaussian_filter1d(declive, 0.8, mode="nearest")
    teste = (~treino) & (abs(xy[:, 1]) <= MEIA_LARGURA_M)
    h_previsto = np.interp(xy[:, 0], ancoras, centro) + xy[:, 1] * np.interp(xy[:, 0], ancoras, declive)
    residuo = abs(h_previsto[teste] - altura[teste])
    print(
        f"Chão em {validos.sum()}/{len(ancoras)} secções. Erro reservado mediano {np.median(residuo)} m, "
        f"P90 {np.percentile(residuo, 90)} m."
    )
    return ancoras, centro, declive, suporte, xy[teste], altura[teste]


def fotogramas(video, ix, alvos, calib, largura):
    w, h = map(int, calib["image_size"].ravel())
    # Os mapas corrigem a distorção e mudam a resolução numa só amostragem.
    mx, my, escala = mapas_distorcao(calib, largura)
    for s, raw in descodificar(video, ix, alvos):
        if raw.shape[:2] != (h, w):
            raise ValueError(f"Fotograma incompatível: {s}.")
        im = cv.remap(raw, mx, my, cv.INTER_LINEAR)
        yield s, cv.cvtColor(im, cv.COLOR_BGR2GRAY), im, escala


PARAMETROS_LK = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01),
    minEigThreshold=0.00007,
)


def seguir(a, b, p, previsao=None):
    # Quando há uma previsão geométrica, Lucas–Kanade começa a procura nessa posição.
    flags = 0 if previsao is None else cv.OPTFLOW_USE_INITIAL_FLOW
    inicial = None if previsao is None else previsao.astype(np.float32)
    q, st, _ = cv.calcOpticalFlowPyrLK(a, b, p.astype(np.float32), inicial, flags=flags, **PARAMETROS_LK)
    if q is None:
        return p.copy(), np.zeros(len(p), bool)
    ok = st.ravel().astype(bool) & np.isfinite(q).all(axis=1)
    return q, ok


def seguir_par(ia, ib, a, guess, mascara):
    """Lucas–Kanade com verificação de ida e volta e máscara na vista de destino."""
    b, ok = seguir(ia, ib, a, guess)
    if mascara is not None:
        ok &= permitidos(mascara, b)
    ids = np.flatnonzero(ok)
    if not len(ids):
        return ids, b[ids]
    # Fazemos o percurso inverso só para os pontos que chegaram a B. O erro de retorno
    # é medido na resolução de trabalho, antes da conversão para píxeis nativos.
    aa, ok = seguir(ib, ia, b[ids], a[ids] if guess is not None else None)
    ok &= np.linalg.norm(aa - a[ids], axis=1) <= 0.70
    return ids[ok], b[ids][ok]


def seguir_triplo(ia, ib, ic, a, pb=None, pc=None, mb=None, mc=None):
    """Comparar A→B→C com A→C. A estrada parte de uma grelha sem previsão."""
    if not len(a):
        return a, a, a
    ids, b = seguir_par(ia, ib, a, pb, mb)
    a = a[ids]
    if not len(a):
        return a, b, b
    previsao = None
    if pc is not None:
        pc = pc[ids]
        # O desvio observado em B corrige a previsão para C antes do segundo seguimento.
        previsao = pc + (b - pb[ids])
    ids, c = seguir_par(ib, ic, b, previsao, mc)
    a, b = a[ids], b[ids]
    if not len(a):
        return a, b, c
    # Na densificação mascarada refinar a posição seguida. Na referência
    # inicial usar a previsão da fachada e excluir uma margem de oito píxeis.
    if mc is not None:
        direto = c
    else:
        direto = pc[ids] if pc is not None else None
    cc, ok = seguir(ia, ic, a, direto)
    ok &= np.linalg.norm(cc - c, axis=1) <= 1.0
    if mc is None:
        h, w = ia.shape
        for xy in (a, b, c):
            ok &= (xy[:, 0] >= 8) & (xy[:, 0] < w - 8) & (xy[:, 1] >= 8) & (xy[:, 1] < h - 8)
    return a[ok], b[ok], c[ok]


def correspondencias_densas(ia, ib, ic, camera, grelha):
    h, w = ia.shape
    # Concentramos a grelha na zona onde esperamos ver pavimento em cada câmara.
    y, x = np.mgrid[
        int(h * (0.48 if camera == "front" else 0.32)) : int(h * 0.94) : grelha, int(w * 0.05) : int(w * 0.95) : grelha
    ]
    a = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    return seguir_triplo(ia, ib, ic, a)


def pontos_previsao(p, A, K, escala, pontos, arvore, profundidade, raio=14.0):
    """Profundidade aproximada para inicializar o fluxo, a partir da nuvem de referência."""
    # A primeira procura é em metros, à volta da câmara. A segunda compara píxeis na imagem.
    ids = arvore.query_ball_point(A[:3, 3], raio)
    local = (pontos[ids] - A[:3, 3]) @ A[:3, :3]
    local = local[local[:, 2] > 0.4]
    # Cada raio tem Z igual a um. Multiplicá-lo por z coloca o ponto à profundidade desejada.
    direcoes = np.c_[(p + 0.5) / escala - 0.5, np.ones(len(p))] @ np.linalg.inv(K).T
    z = np.full(len(p), profundidade)
    if len(local):
        uv = local @ K.T
        uv = (uv[:, :2] / uv[:, 2:3] + 0.5) * escala - 0.5
        dist, viz = cKDTree(uv).query(p, k=min(3, len(uv)))
        dist, viz = dist.reshape(len(p), -1), viz.reshape(len(p), -1)
        # Se a projeção mais próxima estiver longe, mantemos a profundidade de referência da câmara.
        perto = dist[:, 0] < 55.0
        z[perto] = np.median(local[viz[perto], 2], axis=1)
    return (direcoes * z[:, None]) @ A[:3, :3].T + A[:3, 3]


def projetar_previsao(xyz, G, K, escala, p):
    q = (xyz - G[:3, 3]) @ G[:3, :3] @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (q[:, :2] / q[:, 2:3] + 0.5) * escala - 0.5
    ok = np.isfinite(uv).all(axis=1) & (q[:, 2] > 0)
    # Uma projeção inválida deixa a procura começar na posição de origem, com deslocamento inicial nulo.
    uv[~ok] = p[~ok]
    return uv.astype("float32")


def previsao_fluxo(p, A, B, C, K, escala, pontos, arvore, profundidade):
    """Inicialização da procura por projeção da geometria já conhecida."""
    xyz = pontos_previsao(p, A, K, escala, pontos, arvore, profundidade)
    return [projetar_previsao(xyz, G, K, escala, p) for G in (B, C)]


def seguir_fachada(ia, ib, ic, A, B, C, K, escala, pontos, arvore, camera):
    h, w = ia.shape
    mask = np.zeros((h, w), np.uint8)
    mask[int(0.03 * h) : int(0.93 * h), int(0.035 * w) : int(0.965 * w)] = 255
    # Nas fachadas procuramos cantos com contraste em duas direções para seguir o movimento local.
    features = cv.goodFeaturesToTrack(ia, maxCorners=9000, qualityLevel=0.00035, minDistance=4, mask=mask, blockSize=5)
    if features is None:
        empty = np.empty((0, 2), np.float32)
        return empty, empty, empty
    a = features.reshape(-1, 2)
    pb, pc = previsao_fluxo(a, A, B, C, K, escala, pontos, arvore, 2.6 if "pillar" in camera else 4.0)
    return seguir_triplo(ia, ib, ic, a, pb, pc)


def suporte_inicial(d, c, modelo, prior=None):
    """Conservar o pavimento e as fachadas em bandas distintas do mesmo perfil de altura."""
    video = next((ROOT / "oeiras").glob(f"*15-14-37-{c}.mp4"))
    ix = indice_descodificavel(video)
    cal = calibracao(c)
    seqs = d["seq_trajetoria"].ravel()
    limites = 0, 60
    fachada = prior is not None
    if fachada:
        largura, passo = LARGURA, PASSO
        arvore = cKDTree(prior)
        alvos = np.arange(seqs[0], seqs[-1] + 1)
        poses = interpolate(seqs, d["G_frontal"], alvos) @ d[f"T_frente_{c}"]
        pos = poses[:, :3, 3]
        triplos = []
        for a in range(seqs[0], seqs[-1] - 8, passo):
            if a not in ix or not limites[0] <= ix[a][1] / 1000 <= limites[1]:
                continue
            j = a - seqs[0]
            # A velocidade varia. Escolhemos o salto que dá uma distância entre A e B mais próxima de 18 cm.
            gaps = np.arange(1, 5)
            dist = np.linalg.norm(pos[j + gaps] - pos[j], axis=1)
            g = int(gaps[np.argmin(abs(dist - BASELINE_M))])
            b, f = a + g, a + 2 * g
            if all(s in ix for s in (b, f)):
                triplos.append((a, b, f))
        chaves = sorted({s for t in triplos for s in t})
        pr = cal["K"] @ np.linalg.inv(poses)[:, :3]
        cams = {s: (poses[s - seqs[0]], pr[s - seqs[0]]) for s in chaves}
    else:
        # Para o pavimento, a separação em fotogramas e a densidade da grelha são fixas por câmara.
        gap = 4 if c == "back" else 8
        largura, grelha, passo = (1280, 4, 6) if c == "back" else (960, 6, 12)
        inicio = seqs[0]
        triplos = [
            (a, a + gap, a + 2 * gap)
            for a in range(inicio, seqs[-1] - 2 * gap + 1, passo)
            if all(s in ix for s in (a, a + gap, a + 2 * gap)) and limites[0] <= ix[a][1] / 1000 <= limites[1]
        ]
        chaves = sorted({s for triple in triplos for s in triple})
        cams = projecoes(d, c, chaves, cal["K"])
    finais = {f: (a, b) for a, b, f in triplos}
    # Anotamos a última utilização de cada imagem para a libertar assim que se fechar o respetivo triplo.
    ultimo = {s: f for a, b, f in triplos for s in (a, b)}
    pontos, cores, cache = [], [], {}
    centros, arco, ancoras, altura, declive = modelo
    for f, cinza, rgb, escala in fotogramas(video, ix, chaves, cal, largura):
        if f in finais:
            a, b = finais[f]
            A, P = cams[a]
            B, Q = cams[b]
            C, S = cams[f]
            ia, ib = cache[a][0], cache[b][0]
            if fachada:
                x, y, z = seguir_fachada(ia, ib, cinza, A, B, C, cal["K"], escala, prior, arvore, c)
            else:
                x, y, z = correspondencias_densas(ia, ib, cinza, c, grelha)
            if len(x):
                # As matrizes de projeção usam a resolução nativa. Desfazemos a redução nas três vistas.
                x1, y1, z1 = [(u + 0.5) / escala - 0.5 for u in (x, y, z)]
                xyz, _, ang, ok = triangular_par(x1, y1, P, Q, A, B)
                ok &= ang >= 1.0
                # Nesta primeira densificação, A e B dão a posição 3D e C confirma a reconstrução.
                with np.errstate(divide="ignore", invalid="ignore"):
                    erro3 = reprojecao(xyz, S, z1)
                ok &= np.isfinite(erro3) & (erro3 <= 4) & ((xyz @ S[2, :3] + S[2, 3]) > 0)
                if fachada:
                    ok &= np.linalg.norm(xyz - A[:3, 3], axis=1) < 18.0
                ii = np.flatnonzero(ok)
                if len(ii):
                    s, l, h = coordenadas_percurso(xyz[ii], centros, arco)
                    chao = np.interp(s, ancoras, altura) + l * np.interp(s, ancoras, declive)
                    # A diferença chão menos altura é positiva para os pontos acima do pavimento.
                    if fachada:
                        manter = (abs(l) >= 1.60) & (abs(l) <= 14.0) & (chao - h >= 0.10) & (chao - h <= 10.0)
                    else:
                        manter = (abs(l) <= MEIA_LARGURA_M) & (abs(h - chao) <= 0.30)
                    ii = ii[manter]
                # A cor vem da imagem A reduzida, pelo que usamos as coordenadas do seguimento.
                ij = np.rint(x[ii]).astype(int)
                pontos.append(xyz[ii])
                cores.append(cache[a][1][ij[:, 1], ij[:, 0], ::-1])
        if f in ultimo:
            cache[f] = (cinza, rgb)
        for s in list(cache):
            if ultimo[s] <= f:
                del cache[s]
    return dict(xyz=np.vstack(pontos), rgb=np.vstack(cores))


def referencia():
    base = loadmat(SAIDA_LOWE / "oeiras_densificada.mat")
    estrada = loadmat(ESTRADA / "pontos_estrada_novos.mat")
    fachadas = loadmat(FACHADAS / "pontos_fachadas.mat")
    voxelizar_componentes(ORIGEM, [base, estrada, fachadas], base)


def densificacao_inicial():
    densificar_pares(LOWE_RATIO)
    ESTRADA.mkdir(exist_ok=True)
    FACHADAS.mkdir(exist_ok=True)
    # O perfil métrico usa a entrega com razão 0,85, a fusão final a de 0,80.
    d = loadmat(SIFT / "oeiras_densificada.mat")
    centros = d["G_frontal"][:, :3, 3]
    arco = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centros[:, [0, 2]], axis=0), axis=1))]
    modelo = (centros, arco, *ajustar_estrada(d["xyz"], centros, arco)[:3])
    estrada = [suporte_inicial(d, c, modelo) for c in ("back", "front")]
    voxelizar_componentes(ESTRADA / "pontos_estrada_novos.mat", estrada)
    cv.setNumThreads(2)
    # Para prever o fluxo basta um ponto por célula de 10 cm. A nuvem original continua disponível para a fusão.
    _, ids = np.unique(np.floor(d["xyz"] / 0.10).astype(np.int32), axis=0, return_index=True)
    prior = d["xyz"][ids]
    fachadas = [suporte_inicial(d, c, modelo, prior) for c in LATERAIS]
    voxelizar_componentes(FACHADAS / "pontos_fachadas.mat", fachadas)
    referencia()


# 10. Máscaras nativas. O manifesto liga vídeo, SEI, índice e PTS por câmara.


def ler_manifesto(ficheiro):
    """Máscaras binárias da Pessoa 3 na imagem original distorcida. Branco mantém."""
    indice = {}
    with zipfile.ZipFile(ficheiro) as z:
        m = json.loads(z.read("manifest.json"))
        if (
            m["recording"] != "2026-12-04_15-14-37"
            or m["pixel_domain"] != "raw_distorted"
            or (m["keep"], m["exclude"]) != (255, 0)
        ):
            raise ValueError("Domínio, polaridade ou gravação incompatível das máscaras.")
        entradas = set(z.namelist())
        # O mesmo SEI ocorre em várias câmaras. É o par câmara e SEI que identifica cada máscara.
        for r in m["frames"]:
            chave = r["camera"], int(r["frame_seq_no"])
            if chave in indice or r["mask"] not in entradas:
                raise ValueError(f"Associação de máscara ambígua: {chave}.")
            indice[chave] = dict(
                caminho=ficheiro,
                entrada=r["mask"],
                indice=r["frame_index_0"],
                # Os PTS do manifesto estão em décimos de milissegundo.
                pts_ms=r["pts"] * 0.1,
                sha=r["mask_sha256"],
                tamanho=r["image_size"],
                video_sha=m["cameras"][r["camera"]]["video_sha256"],
            )
    return indice


class MascarasCamera:
    def __init__(self, indice, camara, calib, largura, indices, video):
        self.indice, self.camara, self.indices = indice, camara, indices
        self.mx, self.my, _ = mapas_distorcao(calib, largura)
        self.w, self.h = map(int, calib["image_size"].ravel())
        # A retificação pode pedir amostras fora da imagem. Retiramos também uma margem junto a esse contorno.
        base = (self.mx >= 1) & (self.mx < self.w - 2) & (self.my >= 1) & (self.my < self.h - 2)
        self.base = cv.erode(base.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        self.frames = self.aplicadas = self.excluidos_pixels = 0
        self.arquivo = None
        reg = next((v for (c, _), v in indice.items() if c == camara), None)
        if reg:
            if digest(Path(video)) != reg["video_sha"] or [self.w, self.h] != reg["tamanho"]:
                raise ValueError(f"Vídeo/calibração diferente da entrega de máscaras de {camara}.")
            self.arquivo = zipfile.ZipFile(reg["caminho"])

    def obter(self, seq):
        self.frames += 1
        item = self.indice.get((self.camara, int(seq)))
        if item is None:
            # Sem máscara de segmentação para este instante, continuam a aplicar-se os limites da retificação.
            return self.base
        i, pts = self.indices[int(seq)]
        if i != item["indice"] or abs(pts - item["pts_ms"]) > 0.5:
            raise ValueError(f"Índice ou PTS incorreto da máscara {self.camara} {seq}.")
        raw = self.arquivo.read(item["entrada"])
        if hashlib.sha256(raw).hexdigest() != item["sha"]:
            raise ValueError(f"Máscara alterada: {item['entrada']}.")
        im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
        if im is None or im.shape != (self.h, self.w):
            raise ValueError(f"Máscara nativa inválida {self.camara} {seq}.")
        valido = im > 0 if im.max() <= 1 else im >= 128
        self.excluidos_pixels += int(np.count_nonzero(~valido))
        # O vizinho mais próximo conserva os valores binários. A erosão alarga a zona excluída
        # para evitar seguir pontos mesmo na fronteira da máscara.
        valido = cv.remap(valido.astype(np.uint8) * 255, self.mx, self.my, cv.INTER_NEAREST, borderValue=0)
        self.aplicadas += 1
        return self.base & cv.erode(valido, np.ones((3, 3), np.uint8))

    def fechar(self):
        if self.arquivo is not None:
            self.arquivo.close()


def permitidos(mask, xy):
    h, w = mask.shape
    ok = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 1) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 1) & (xy[:, 1] < h - 2)
    # Só arredondamos e indexamos depois de filtrar coordenadas inválidas ou fora da imagem.
    i = np.flatnonzero(ok)
    uv = np.rint(xy[i]).astype(int)
    ok[i] = mask[uv[:, 1], uv[:, 0]] != 0
    return ok


# 11. Trajetória intermédia por correspondências 2D–3D, mantendo as âncoras fixas.


LARGURAS = {c: 1280 if c == "front" else 960 for c in CAMERAS}
ORIGENS = ("ancora", "geometrica", "interpolada_refinada", "interpolada")


def pontos_ancoras(frames, poses, K, prior, arvore, c, maxlen):
    """Triangulação só nas duas poses de referência; observações intermédias independentes."""
    seqs = np.array([f[0] for f in frames])
    escala = frames[0][3]
    ia = frames[0][1]
    h, w = ia.shape
    mask = frames[0][4].copy()
    mask[: int(0.025 * h)] = 0
    mask[int(0.95 * h) :] = 0
    mask[:, : int(0.03 * w)] = 0
    mask[:, int(0.97 * w) :] = 0
    features = cv.goodFeaturesToTrack(ia, maxCorners=4500, qualityLevel=0.0007, minDistance=5, mask=mask, blockSize=5)
    if features is None:
        return None
    a = features.reshape(-1, 2)
    # A profundidade típica de cada câmara serve apenas de ponto de partida para seguir os cantos.
    profundidade = 10.0 if c == "front" else (5.0 if c == "back" or "repeater" in c else 3.0)
    xyz0 = pontos_previsao(a, poses[0], K, escala, prior, arvore, profundidade, raio=25.0)
    obs = [a]
    pred_anterior = a
    for k in range(1, len(frames)):
        p = obs[-1]
        pred = projetar_previsao(xyz0, poses[k], K, escala, p)
        # Transportamos o desvio da previsão anterior para a imagem seguinte.
        q, ok = seguir(frames[k - 1][1], frames[k][1], p, pred + (p - pred_anterior))
        ok &= permitidos(frames[k][4], q)
        # Aplicamos a mesma seleção a todo o histórico para que cada linha continue a representar o mesmo marco.
        obs = [o[ok] for o in obs]
        q = q[ok]
        xyz0 = xyz0[ok]
        pred = pred[ok]
        if not len(q):
            return None
        back, ok = seguir(frames[k][1], frames[k - 1][1], q, obs[-1])
        ok &= np.linalg.norm(back - obs[-1], axis=1) <= 0.8
        obs = [o[ok] for o in obs]
        q = q[ok]
        xyz0 = xyz0[ok]
        pred_anterior = pred[ok]
        obs.append(q)
        if not len(q):
            return None
    # Confirmação adicional entre as duas imagens de referência, com a posição seguida como inicialização.
    b, ok = seguir(ia, frames[-1][1], obs[0], obs[-1])
    ok &= np.linalg.norm(b - obs[-1], axis=1) <= 1.25
    obs = [o[ok] for o in obs]
    if not len(obs[0]):
        return None
    # O primeiro eixo identifica o marco e o segundo percorre os instantes em que foi seguido.
    uv_esc = np.stack(obs, axis=1)
    uv = (uv_esc + 0.5) / escala - 0.5
    P = K @ np.linalg.inv(poses[0])[:3]
    Q = K @ np.linalg.inv(poses[-1])[:3]
    xyz, e, ang, ok = triangular_par(uv[:, 0], uv[:, -1], P, Q, poses[0], poses[-1])
    ok &= (ang >= 1.0) & np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz - poses[0, :3, 3], axis=1) < 50.0)
    if not ok.any():
        return None
    xyz = xyz[ok]
    uv = uv[ok]
    e = e[ok]
    ang = ang[ok]
    ij = np.rint(uv_esc[ok, 0]).astype(int)
    rgb = frames[0][2][ij[:, 1], ij[:, 0], ::-1]
    # A coluna é a diferença de SEI para o início do intervalo. Os instantes em falta ficam a NaN.
    uvs = np.full((len(xyz), maxlen, 2), np.nan, np.float32)
    uvs[:, seqs - seqs[0]] = uv
    # A distância à nuvem anterior permite excluir mais tarde marcos isolados do resto da rua.
    dist = arvore.query(xyz, workers=2)[0]
    return dict(
        xyz=xyz.astype(np.float32),
        rgb=rgb,
        uv=uvs,
        reprojecao_ancoras=e.astype(np.float32),
        angulo=ang.astype(np.float32),
        distancia_referencia=dist.astype(np.float32),
    )


def trilhas_camera(d, c, pasta, intervalos, indice_mascaras):
    videos = videos_oeiras()
    video = videos[c]
    ix = indice_descodificavel(video)
    ancoras = d["seq_trajetoria"].ravel().astype(int)
    G = d["G_frontal"]
    cal = calibracao(c)
    largura = LARGURAS[c]
    masc = MascarasCamera(indice_mascaras, c, cal, largura, ix, video)
    maxlen = int(np.max(np.diff(ancoras))) + 1
    pares = {int(ancoras[i + 1]): int(i) for i in intervalos}
    alvos = sorted({s for i in intervalos for s in range(ancoras[i], ancoras[i + 1] + 1) if s in ix})
    # As poses interpoladas orientam o seguimento até termos observações para as corrigir.
    poses = interpolate(ancoras, G, alvos) @ d[f"T_frente_{c}"]
    poses = dict(zip(alvos, poses))
    _, ids = np.unique(np.floor(d["xyz"] / 0.12).astype(np.int32), axis=0, return_index=True)
    prior = d["xyz"][ids]
    arvore = cKDTree(prior)
    frames = {}
    partes = []
    for s, cinza, rgb, escala in fotogramas(video, ix, alvos, cal, largura):
        frames[s] = (s, cinza, rgb, escala, masc.obter(s))
        if s not in pares:
            continue
        i = pares[s]
        a = int(ancoras[i])
        b = int(s)
        lista = [frames[f] for f in sorted(frames) if a <= f <= b]
        if lista[0][0] != a or lista[-1][0] != b:
            raise ValueError(f"Falta pose de referência {c} {a}-{b}.")
        cams = np.array([poses[f[0]] for f in lista])
        pontos = pontos_ancoras(lista, cams, cal["K"], prior, arvore, c, maxlen)
        if pontos is not None:
            pontos["intervalo"] = np.full(len(pontos["xyz"]), i, np.int16)
            partes.append(pontos)
        # A última âncora deste intervalo pode ser a primeira do próximo.
        frames = {b: frames[b]}
    if not partes:
        raise ValueError(f"Não foi possível triangular marcos de poses de {c}.")
    dados = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    dados.update(
        ancoras=ancoras,
        frames=np.array(masc.frames),
        mascaras=np.array(masc.aplicadas),
        camera=np.array(c),
        largura=np.array(largura),
        pixels_excluidos=np.array(masc.excluidos_pixels),
    )
    masc.fechar()
    path = pasta / f"trilhas_{c}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **dados)
    tmp.replace(path)


def rig_dados(d):
    # A posição em cada tabela coincide com o índice da câmara usado nas observações de treino.
    T = np.array([d[f"T_frente_{c}"] for c in CAMERAS])
    calib = [calibracao(c) for c in CAMERAS]
    K = np.array([a["K"] for a in calib])
    escala = np.array([LARGURAS[c] / a["image_size"].ravel()[0] for c, a in zip(CAMERAS, calib)])
    return T, K, escala, calib


def projecao(G, dados, rig):
    xyz, uv, ids = dados
    T, K, _, _ = rig
    # Passamos do mundo para a frontal e depois para a câmara que observou cada ponto.
    frontal = (xyz - G[:3, 3]) @ G[:3, :3]
    cam = np.einsum("ni,nij->nj", frontal - T[ids, :3, 3], T[ids, :3, :3])
    q = np.einsum("ni,nji->nj", cam, K[ids])
    with np.errstate(divide="ignore", invalid="ignore"):
        erro = np.linalg.norm(q[:, :2] / q[:, 2:3] - uv, axis=1)
    # Uma projeção atrás da câmara recebe uma penalização elevada mesmo que o píxel pareça plausível.
    erro[(q[:, 2] <= 0) | ~np.isfinite(erro)] = 1e4
    return erro


def aplicar_delta(G, delta):
    # A multiplicação à direita exprime a correção no referencial local da frontal.
    return G @ transform(Rotation.from_rotvec(delta[:3]).as_matrix(), delta[3:])


def custo(e):
    # Limitamos a contribuição de cada erro a 8 px antes de elevar ao quadrado.
    return np.mean(np.minimum(e, 8.0) ** 2) if len(e) else np.inf


def estimar_pose(G, treino, rig, comprimento):
    xyz, uv, ids = treino
    T, K, escala, _ = rig
    if len(xyz) < 30:
        return None, 0
    # A margem de translação por eixo cresce com a distância entre as duas âncoras do intervalo.
    limite_t = max(0.25, 0.42 * comprimento)
    limites = np.r_[np.full(3, np.deg2rad(7)), np.full(3, limite_t)]
    inicial = np.zeros(6)
    melhor = custo(projecao(G, treino, rig))
    cont = np.bincount(ids, minlength=len(CAMERAS))
    # As duas câmaras com mais observações propõem poses iniciais. Todas participam na avaliação.
    for c in np.argsort(cont)[-2:]:
        sel = ids == c
        if sel.sum() < 20:
            continue
        ok, rvec, tvec, inliers = cv.solvePnPRansac(
            xyz[sel].astype(np.float64),
            uv[sel].astype(np.float64),
            K[c],
            None,
            iterationsCount=80,
            reprojectionError=4.0,
            confidence=0.99,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 15:
            continue
        gc = np.eye(4)
        gc[:3, :3] = cv.Rodrigues(rvec)[0].T
        gc[:3, 3] = -gc[:3, :3] @ tvec.ravel()
        # A pose estimada é a da câmara c. Desfazemos a montagem para comparar duas poses da frontal.
        D = np.linalg.inv(G) @ gc @ np.linalg.inv(T[c])
        delta = np.r_[Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]]
        if (abs(delta) >= limites).any():
            continue
        score = custo(projecao(aplicar_delta(G, delta), treino, rig))
        if score < melhor:
            inicial = delta
            melhor = score
    # Os pontos são fixos durante o ajuste. Podemos passá-los uma única vez para a frontal inicial.
    xyz0 = (xyz - G[:3, 3]) @ G[:3, :3]
    tr, te, ki, es = T[ids, :3, :3], T[ids, :3, 3], K[ids], escala[ids, None]

    def residuos(delta):
        R = cv.Rodrigues(delta[:3])[0]
        frontal = (xyz0 - delta[3:]) @ R
        cam = np.einsum("ni,nij->nj", frontal - te, tr)
        q = np.einsum("ni,nji->nj", cam, ki)
        z = np.maximum(q[:, 2:3], 0.1)
        # Usamos a escala de trabalho de cada câmara para ponderar o erro no ajuste conjunto.
        return ((q[:, :2] / z - uv) * es).ravel()

    sol = least_squares(
        residuos, inicial, bounds=(-limites, limites), loss="soft_l1", f_scale=1.5, max_nfev=18, ftol=1e-4, xtol=1e-5
    )
    # Voltamos a píxeis nativos para contar quantas observações apoiam a pose ajustada.
    e = projecao(aplicar_delta(G, sol.x), treino, rig)
    apoio = int((e <= 4.0).sum())
    if apoio < max(20, len(xyz) * 0.12) or not np.isfinite(sol.x).all():
        return None, apoio
    return sol.x, apoio


def subconjuntos(trilhas, intervalo, rng):
    resultado = []
    for d in trilhas:
        # Os marcos da pose devem pertencer à geometria já observada da rua.
        ids = np.flatnonzero((d["intervalo"] == intervalo) & (d["distancia_referencia"] <= 1.2))
        ids = rng.permutation(ids)
        n = len(ids)
        # Separamos marcos inteiros por câmara em treino, validação e teste. Um marco
        # mantém o mesmo grupo em todos os instantes do intervalo.
        a = int(0.70 * n)
        b = int(0.85 * n)
        grupos = (ids[:a][:550], ids[a:b][:350], ids[b:][:350])
        resultado.append(grupos)
    return resultado


def observacoes(trilhas, grupos, col, tipo):
    X = []
    U = []
    C = []
    for c, (d, g) in enumerate(zip(trilhas, grupos)):
        ids = g[tipo]
        uv = d["uv"][ids, col]
        # Uma lacuna no vídeo elimina apenas a medição desse instante.
        ok = np.isfinite(uv).all(axis=1)
        ids = ids[ok]
        X.append(d["xyz"][ids])
        U.append(uv[ok])
        C.append(np.full(len(ids), c, dtype=np.int32))
    return np.vstack(X).astype(float), np.vstack(U).astype(float), np.concatenate(C)


def suavizar(deltas, apoio, lambda_):
    n = len(deltas)
    if n <= 2:
        return deltas
    pesos = apoio[1:-1].astype(float)
    positivos = pesos > 0
    if not positivos.any():
        return np.zeros_like(deltas)
    # Damos mais peso às estimativas com maior apoio e limitamos os valores extremos.
    pesos[positivos] = np.clip(pesos[positivos] / np.median(pesos[positivos]), 0.15, 3.0)
    # As segundas diferenças penalizam mudanças bruscas na correção. Retirar as colunas
    # dos extremos fixa em zero a correção das duas âncoras.
    D = np.diff(np.eye(n), n=2, axis=0)[:, 1:-1]
    A = np.diag(pesos) + lambda_ * (D.T @ D) + 1e-8 * np.eye(n - 2)
    x = np.linalg.solve(A, pesos[:, None] * deltas[1:-1])
    return np.vstack((np.zeros((1, 6)), x, np.zeros((1, 6))))


def resumo_erro(e):
    return [len(e), *erros_px(e), 100 * np.mean(e <= 4.0)] if len(e) else [0, "", "", "", ""]


def estimar_trajetoria(d, pasta, intervalos):
    trilhas = []
    for c in CAMERAS:
        with np.load(pasta / f"trilhas_{c}.npz") as fp:
            trilhas.append(dict(fp))
    rig = rig_dados(d)
    ancoras = d["seq_trajetoria"].ravel().astype(int)
    Ganc = d["G_frontal"]
    seqs = np.arange(ancoras[0], ancoras[-1] + 1)
    # G0 é também a solução de recurso para os intervalos sem apoio geométrico suficiente.
    G0 = interpolate(ancoras, Ganc, seqs)
    G0[ancoras - seqs[0]] = Ganc
    G = G0.copy()
    estado = np.full(len(seqs), 3, np.uint8)
    estado[ancoras - seqs[0]] = 0
    valores = {c: [[], []] for c in (*CAMERAS, "total")}
    reg_intervalo = []
    rng = np.random.default_rng(42)
    for j in intervalos:
        a, b = ancoras[j : j + 2]
        n = b - a + 1
        ini = a - seqs[0]
        grupos = subconjuntos(trilhas, j, rng)
        deltas = np.zeros((n, 6))
        apoio = np.zeros(n, int)
        dados_validacao = []
        dados_teste = []
        antes = []
        # Os extremos já têm pose conhecida. Estimamos só os seis parâmetros de cada instante interior.
        for col in range(1, n - 1):
            treino = observacoes(trilhas, grupos, col, 0)
            val = observacoes(trilhas, grupos, col, 1)
            teste = observacoes(trilhas, grupos, col, 2)
            dados_validacao.append(val)
            dados_teste.append(teste)
            antes.append(projecao(G0[ini + col], val, rig))
            delta, sup = estimar_pose(G0[ini + col], treino, rig, np.linalg.norm(Ganc[j + 1, :3, 3] - Ganc[j, :3, 3]))
            if delta is not None:
                deltas[col] = delta
                apoio[col] = sup
        e0 = np.concatenate(antes)
        base = custo(e0)
        best = base
        corr = np.zeros_like(deltas)
        regularizacao = 0.0
        # A validação escolhe uma intensidade de suavização para o intervalo inteiro.
        if len(e0) >= 20 and np.any(apoio):
            for lam in (2.0, 8.0, 32.0, 128.0):
                ds = suavizar(deltas, apoio, lam)
                err = np.concatenate(
                    [
                        projecao(aplicar_delta(G0[ini + col], ds[col]), val, rig)
                        for col, val in enumerate(dados_validacao, 1)
                    ]
                )
                score = custo(err)
                if score < best:
                    best = score
                    corr = ds
                    regularizacao = lam
        # Exigimos uma melhoria mínima sobre a interpolação antes de aplicar qualquer correção.
        aceite = regularizacao > 0 and best < base - 0.005
        for col, teste in enumerate(dados_teste, 1):
            idx = ini + col
            if aceite:
                G[idx] = aplicar_delta(G0[idx], corr[col])
                # O estado indica se há apoio direto ou se a correção vem apenas da suavização.
                estado[idx] = 1 if apoio[col] > 0 else 2
            # As observações de teste servem só para comparar as duas trajetórias.
            e1 = projecao(G0[idx], teste, rig)
            e2 = projecao(G[idx], teste, rig)
            for c, nome in enumerate(CAMERAS):
                sel = teste[2] == c
                valores[nome][0].append(e1[sel])
                valores[nome][1].append(e2[sel])
            valores["total"][0].append(e1)
            valores["total"][1].append(e2)
        reg_intervalo.append([j, a, b, int(aceite), int((apoio > 0).sum()), regularizacao, base, best])
    # A trajetória antiga serve de âncora fixa e todas as transformações permanecem no mesmo referencial métrico.
    assert np.array_equal(G[ancoras - seqs[0]], G0[ancoras - seqs[0]])
    extras = {k: v for k, v in d.items() if k.startswith("T_frente_")}
    for c, k in zip(CAMERAS, rig[3]):
        extras[f"K_{c}"] = k["K"]
        extras[f"dist_{c}"] = k["dist"]
        extras[f"image_size_{c}"] = k["image_size"]
        extras[f"model_{c}"] = k["model"]
        extras[f"G_{c}"] = G @ d[f"T_frente_{c}"]
        ix_c = indice_descodificavel(videos_oeiras()[c])
        # Pode existir uma pose sem imagem nessa câmara. Assinalamos a ausência com índice −1 e PTS indefinido.
        extras[f"frame_index_0_{c}"] = np.array([ix_c[s][0] if s in ix_c else -1 for s in seqs], np.int32)
        extras[f"pts_ms_{c}"] = np.array([ix_c[s][1] if s in ix_c else np.nan for s in seqs])
    ix = indice_descodificavel(videos_oeiras()["front"])
    conhecidos = np.array(sorted(ix))
    pts = np.array([ix[s][1] / 1000 for s in conhecidos])
    tempo = np.interp(seqs, conhecidos, pts)
    savemat(
        pasta / "poses_geometricas.mat",
        dict(
            seq_trajetoria=seqs,
            G_frontal=G,
            G_interpolada=G0,
            seq_ancoras=ancoras,
            G_ancoras=Ganc,
            origem_pose=estado,
            legenda_origem=list(ORIGENS),
            tempo_s=tempo,
            **extras,
        ),
    )
    nomes_erro = ("n", "mediana_px", "rms_px", "p90_px", "ate_4px_pct")
    gravar(
        pasta / "intervalos.csv",
        [
            "intervalo",
            "seq_a",
            "seq_b",
            "aceite",
            "poses_com_estimativa",
            "regularizacao",
            "custo_validacao_antes",
            "custo_validacao_depois",
        ],
        reg_intervalo,
    )
    resultado = []
    for c, (e, f) in valores.items():
        resultado.append([c, *resumo_erro(np.concatenate(e)), *resumo_erro(np.concatenate(f))])
    gravar(
        pasta / "metricas_teste.csv",
        ["camara", *[f"{x}_{y}" for x in ("antes", "depois") for y in nomes_erro]],
        resultado,
    )
    gravar(
        pasta / "mascaras.csv",
        ["camara", "fotogramas", "mascaras_aplicadas", "pixels_excluidos"],
        [
            [c, int(tr["frames"]), int(tr["mascaras"]), int(tr.get("pixels_excluidos", 0))]
            for c, tr in zip(CAMERAS, trilhas)
        ],
    )


def poses_geometricas():
    cv.setRNGSeed(42)
    pasta = SAIDA / "poses"
    pasta.mkdir(exist_ok=True, parents=True)
    d = loadmat(ORIGEM)
    ix = indice_descodificavel(videos_oeiras()["front"])
    tempos = np.array([ix[s][1] / 1000 for s in d["seq_trajetoria"].ravel()])
    # Selecionamos pelo instante médio para manter inteiros os intervalos que atravessam o limite temporal.
    centros = (tempos[:-1] + tempos[1:]) / 2
    intervalos = np.flatnonzero((centros >= 0) & (centros <= 60))
    if not len(intervalos):
        raise ValueError("Intervalo sem pares de poses de referência.")
    indice = ler_manifesto(MASCARAS)
    for c in CAMERAS:
        trilhas_camera(d, c, pasta, intervalos, indice)
    estimar_trajetoria(d, pasta, intervalos)


# 12. Densificação geométrica, exportação das observações e nuvem final.


PASSO_LATERAL = 4
PASSO_OUTRAS = 6
# Baseline até à imagem intermédia, para superfícies próximas e distantes.
# Seguem-se o limiar de profundidade em metros, o salto máximo em SEI,
# a largura de trabalho em píxeis e o alcance máximo em metros.
PARAMETROS = {
    "right_pillar": (0.17, 0.36, 4.8, 12, 1448, 40.0),
    "left_pillar": (0.17, 0.36, 4.8, 12, 1448, 40.0),
    "right_repeater": (0.18, 0.45, 6.0, 14, 1448, 40.0),
    "left_repeater": (0.18, 0.45, 6.0, 14, 1448, 40.0),
    "front": (0.48, 1.15, 12.0, 22, 1600, 65.0),
    "back": (0.25, 0.65, 6.0, 16, 1448, 50.0),
}


def detectar_pontos(cinza, mask):
    """Distribuição espacial dos pontos, incluindo regiões com menos textura."""
    h, w = cinza.shape
    pontos = []
    # Dividimos a imagem em 8 × 6 regiões. Cada uma tem a sua quota de cantos e o seu limiar local de contraste.
    ys = np.linspace(0, h, 7).astype(int)
    xs = np.linspace(0, w, 9).astype(int)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            a = cv.goodFeaturesToTrack(
                cinza[y0:y1, x0:x1],
                maxCorners=285,
                qualityLevel=0.00035,
                minDistance=3,
                mask=mask[y0:y1, x0:x1],
                blockSize=5,
            )
            if a is not None:
                pontos.append(a.reshape(-1, 2) + [x0, y0])
    if not pontos:
        return np.empty((0, 2), np.float32)
    return np.vstack(pontos).astype(np.float32)


def escolher_triplos(seqs, poses, indices, passo, limites, proximo, distante, maxgap):
    pos = poses[:, :3, 3]
    inicio = int(seqs[0])
    fim = int(seqs[-1])
    triplos = []
    for a in range(inicio, fim - 2, passo):
        if a not in indices or not limites[0] <= indices[a][1] / 1000 <= limites[1]:
            continue
        # Só consideramos saltos que tenham imagem disponível tanto no meio como no fim do triplo.
        gaps = np.array(
            [g for g in range(1, maxgap + 1) if a + 2 * g <= fim and a + g in indices and a + 2 * g in indices]
        )
        if not len(gaps):
            continue
        # Para pontos distantes interessa uma separação maior entre câmaras. Nos próximos,
        # um salto curto ajuda a manter o ponto visível nas três imagens.
        dist = np.linalg.norm(pos[a - inicio + gaps] - pos[a - inicio], axis=1)
        g1, g2 = [int(gaps[np.argmin(abs(dist - d))]) for d in (proximo, distante)]
        # Quando os dois alvos dão o mesmo salto, a banda 2 reúne todas as profundidades numa só passagem.
        if g1 == g2:
            triplos.append((a, a + g1, a + 2 * g1, 2))
        else:
            triplos.extend([(a, a + g1, a + 2 * g1, 0), (a, a + g2, a + 2 * g2, 1)])
    return triplos


def triangular_triplo(x, y, z, A, B, C, K, escala, maxrange):
    uv = np.stack([(a + 0.5) / escala - 0.5 for a in (x, y, z)], axis=1)
    P, Q, R = [K @ np.linalg.inv(G)[:3] for G in (A, B, C)]
    # As duas vistas extremas fornecem mais paralaxe; a do meio reserva-se para a validação.
    xyz, _, angulo, ok = triangular_par(uv[:, 0], uv[:, 2], P, R, A, C)
    with np.errstate(divide="ignore", invalid="ignore"):
        erros = np.stack([reprojecao(xyz, T, uv[:, i]) for i, T in enumerate((P, Q, R))], axis=1)
    # O par de extremos já passou pelos testes de reprojeção e profundidade. Falta validar a imagem central.
    ok &= (angulo >= 1.0) & np.isfinite(erros).all(axis=1) & (erros[:, 1] <= 4.0)
    ok &= ((xyz @ Q[2, :3] + Q[2, 3]) > 0) & (np.linalg.norm(xyz - A[:3, 3], axis=1) < maxrange)
    return xyz, uv, erros, angulo, ok


def reconstruir_camera(d, c, limites, passo, indice_mascaras):
    video = videos_oeiras()[c]
    ix = indice_descodificavel(video)
    seqs = d["seq_trajetoria"].ravel().astype(int)
    inicio = seqs[0]
    cal = calibracao(c)
    near, far, limiar, maxgap, largura, maxrange = PARAMETROS[c]
    T = d["G_frontal"] @ d[f"T_frente_{c}"]
    triplos = escolher_triplos(seqs, T, ix, passo, limites, near, far, maxgap)
    alvos = sorted({s for a, b, f, _ in triplos for s in (a, b, f)})
    cams = {s: T[s - inicio] for s in alvos}
    finais = {}
    starts = {}
    ultimo = {}
    # Vários triplos podem começar ou terminar na mesma imagem. Guardamos a última utilização de cada uma.
    for a, b, f, band in triplos:
        finais.setdefault(f, []).append((a, b, band))
        starts.setdefault(a, []).append((b, f, band))
        for s in (a, b):
            ultimo[s] = max(ultimo.get(s, -1), f)
    base = loadmat(ORIGEM)
    _, ids = np.unique(np.floor(base["xyz"] / 0.10).astype(np.int32), axis=0, return_index=True)
    prior = base["xyz"][ids]
    arvore = cKDTree(prior)
    masc = MascarasCamera(indice_mascaras, c, cal, largura, ix, video)
    cache = {}
    sementes = {}
    partes = []
    for f, cinza, rgb, escala in fotogramas(video, ix, alvos, cal, largura):
        mask = masc.obter(f)
        if f in ultimo:
            cache[f] = (cinza, rgb, mask)
        if f in starts:
            p = detectar_pontos(cinza, mask)
            if len(p):
                estimativa = pontos_previsao(p, cams[f], cal["K"], escala, prior, arvore, limiar, raio=30.0)
                # A projeção no eixo ótico dá a profundidade usada para escolher a separação entre vistas.
                prof = (estimativa - cams[f][:3, 3]) @ cams[f][:3, 2]
            else:
                estimativa = np.empty((0, 3))
                prof = np.empty(0)
            sementes[f] = (p, estimativa, prof)
        for a, b, band in finais.get(f, []):
            A, B, C = cams[a], cams[b], cams[f]
            p, estimativa, prof = sementes[a]
            # As bandas dividem os pontos da primeira imagem sem os contar duas vezes.
            usar = np.ones(len(p), bool) if band == 2 else (prof < limiar if band == 0 else prof >= limiar)
            p, estimativa = p[usar], estimativa[usar]
            pb = projetar_previsao(estimativa, B, cal["K"], escala, p)
            pc = projetar_previsao(estimativa, C, cal["K"], escala, p)
            x, y, z = seguir_triplo(cache[a][0], cache[b][0], cinza, p, pb, pc, cache[b][2], mask)
            if len(x):
                xyz, uv, erros, ang, ok = triangular_triplo(x, y, z, A, B, C, cal["K"], escala, maxrange)
                n = int(ok.sum())
                ij = np.rint(x[ok]).astype(int)
                # Cada ponto guarda a cor e, por vista, a posição medida, o SEI e o erro de reprojeção.
                partes.append(
                    dict(
                        xyz=xyz[ok].astype(np.float32),
                        rgb=cache[a][1][ij[:, 1], ij[:, 0], ::-1],
                        uv=uv[ok].astype(np.float32),
                        seq=np.tile([a, b, f], (n, 1)).astype(np.int32),
                        erros=erros[ok].astype(np.float32),
                        angulo=ang[ok].astype(np.float32),
                        fonte=np.zeros(n, np.uint8),
                    )
                )
        for s in list(cache):
            if ultimo[s] <= f:
                del cache[s]
                sementes.pop(s, None)
    masc.fechar()
    if not partes:
        raise ValueError(f"Nenhum ponto válido em {c}.")
    dados = {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
    return dados, masc.frames, masc.aplicadas, masc.excluidos_pixels


def observacoes_ancoras(d, c, pasta, limites):
    """Recupera os marcos triangulados nas âncoras com uma terceira vista válida."""
    nome = pasta / f"trilhas_{c}.npz"
    if not nome.exists():
        return None
    with np.load(nome) as fp:
        tr = dict(fp)
    seqs = d["seq_trajetoria"].ravel().astype(int)
    inicio = seqs[0]
    ancoras = d["seq_ancoras"].ravel().astype(int)
    tempo = d["tempo_s"].ravel()
    cal = calibracao(c)
    T = d["G_frontal"] @ d[f"T_frente_{c}"]
    P = cal["K"] @ np.linalg.inv(T)[:, :3]
    partes = []
    for j in np.unique(tr["intervalo"]):
        a, b = ancoras[j : j + 2]
        if not limites[0] <= tempo[(a + b) // 2 - inicio] <= limites[1]:
            continue
        ids = np.flatnonzero(tr["intervalo"] == j)
        xyz = tr["xyz"][ids]
        uv = tr["uv"][ids]
        meio = np.full(len(ids), -1, int)
        validacao = np.full(len(ids), np.inf)
        # Procuramos a partir do centro do intervalo. Cada marco fica com a primeira vista intermédia
        # que o confirma, mesmo que o fotograma central esteja em falta.
        for col in sorted(range(1, b - a), key=lambda col: abs(col - (b - a) / 2)):
            i = np.flatnonzero((meio < 0) & np.isfinite(uv[:, col]).all(axis=1))
            if not len(i):
                continue
            Q = P[a + col - inicio]
            with np.errstate(divide="ignore", invalid="ignore"):
                erro = reprojecao(xyz[i], Q, uv[i, col])
            ok = np.isfinite(erro) & (erro <= 4) & ((xyz[i] @ Q[2, :3] + Q[2, 3]) > 0)
            meio[i[ok]] = col
            validacao[i[ok]] = erro[ok]
        sel = np.flatnonzero(meio >= 0)
        if not len(sel):
            continue
        # Ordenamos as medições como nos triplos de fluxo para as poder fundir coluna a coluna.
        xy = np.stack((uv[sel, 0], uv[sel, meio[sel]], uv[sel, b - a]), axis=1)
        e0 = reprojecao(xyz[sel], P[a - inicio], xy[:, 0])
        e2 = reprojecao(xyz[sel], P[b - inicio], xy[:, 2])
        erro = np.c_[e0, validacao[sel], e2]
        partes.append(
            dict(
                xyz=xyz[sel],
                rgb=tr["rgb"][ids[sel]],
                uv=xy,
                seq=np.c_[np.full(len(sel), a), a + meio[sel], np.full(len(sel), b)].astype(np.int32),
                erros=erro.astype(np.float32),
                angulo=tr["angulo"][ids[sel]],
                fonte=np.ones(len(sel), np.uint8),
            )
        )
    return {k: np.concatenate([x[k] for x in partes]) for k in partes[0]} if partes else None


def para_pixeis_originais(uv, cal):
    K = cal["K"]
    dist = cal["dist"].ravel()
    p = uv.reshape(-1, 2)
    out = np.empty_like(p, np.float32)
    inv = np.linalg.inv(K)
    # Processamos as três vistas em blocos para limitar a memória temporária.
    for a in range(0, len(p), 100000):
        xy = p[a : a + 100000]
        # Recuperamos o raio de cada píxel corrigido e voltamos a aplicar a distorção da lente original.
        norm = np.c_[xy, np.ones(len(xy))] @ inv.T
        if str(cal["model"].item()) == "opencv_fisheye":
            q = cv.fisheye.distortPoints(np.ascontiguousarray(norm[:, None, :2]), K, dist)[:, 0]
        else:
            q, _ = cv.projectPoints(norm, np.zeros(3), np.zeros(3), K, dist)
            q = q[:, 0]
        out[a : a + len(xy)] = q
    return out.reshape(uv.shape)


def guardar_observacoes(path, dados):
    # Só substituímos o ficheiro de destino depois de terminar a escrita do MAT.
    tmp = path.with_suffix(".tmp.mat")
    savemat(tmp, {k: v for k, v in dados.items() if not k.startswith("__")})
    tmp.replace(path)


def escrever_ply_binario(path, xyz, rgb):
    """PLY compacto, com a mesma geometria e cores da nuvem métrica."""
    tmp = path.with_suffix(".tmp.ply")
    # A ordem e os tipos têm de coincidir com o cabeçalho. Cada vértice ocupa 12 bytes de posição e 3 de cor.
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    with tmp.open("wb") as fp:
        fp.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                + f"element vertex {len(xyz)}\n"
                + "property float x\nproperty float y\nproperty float z\n"
                + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
        )
        for i in range(0, len(xyz), 500000):
            x = xyz[i : i + 500000]
            r = rgb[i : i + 500000]
            dados = np.empty(len(x), dtype=dtype)
            for j, k in enumerate(("x", "y", "z")):
                dados[k] = x[:, j]
            for j, k in enumerate(("red", "green", "blue")):
                dados[k] = r[:, j]
            dados.tofile(fp)
    tmp.replace(path)


def erros_px(valores):
    return np.median(valores), np.sqrt(np.mean(valores**2)), np.percentile(valores, 90)


def fundir(pasta, pose_path):
    d = loadmat(pose_path)
    seqs = d["seq_trajetoria"].ravel().astype(int)
    origem = d["origem_pose"].ravel()
    listas = []
    cores = []
    contagens = []
    for c in CAMERAS:
        m = loadmat(pasta / f"observacoes_{c}.mat", variable_names=["xyz", "rgb"])
        listas.append(m["xyz"])
        cores.append(m["rgb"])
        contagens.append(len(m["xyz"]))
    xyz = np.vstack(listas)
    rgb = np.vstack(cores)
    del listas, cores
    # Na fusão final mantemos a resolução de 1 cm, independentemente do número de células ocupadas.
    x, r, voxel, suporte, indices = voxelizar(xyz, rgb, max_voxels=None, devolver_indices=True)
    del xyz, rgb
    camara_mask = np.zeros(len(x), np.uint8)
    cursor = 0
    metricas = []
    todas_e = []
    todas_f = []
    todos_ang = []
    todas_baselines = []
    for i, (c, n) in enumerate(zip(CAMERAS, contagens)):
        path = pasta / f"observacoes_{c}.mat"
        m = loadmat(path)
        # A ordem da concatenação permite recuperar o voxel de cada observação sem procurar vizinhos.
        ids = indices[cursor : cursor + n]
        # Cada câmara ocupa um bit. Observações repetidas da mesma câmara deixam esse bit inalterado.
        np.bitwise_or.at(camara_mask, ids, np.uint8(1 << i))
        cursor += n
        cal = calibracao(c)
        id_pose = np.searchsorted(seqs, m["seq"])
        status = origem[id_pose]
        if not np.array_equal(seqs[id_pose], m["seq"]):
            raise ValueError(f"Pose ausente nas observações de {c}.")
        # Para o MATLAB, os índices de voxel e de pose começam em 1. Os píxeis mantêm a origem em 0.
        m.update(
            id_voxel=(ids + 1).astype(np.int32)[:, None],
            id_pose=(id_pose + 1).astype(np.int32),
            origem_pose=status,
            uv_raw=para_pixeis_originais(m["uv"], cal),
            camera=c,
            K=cal["K"],
            dist=cal["dist"],
            image_size=cal["image_size"],
            model=cal["model"],
            T_frente=d[f"T_frente_{c}"],
            pixel_domain="undistorted_native_0based",
            pixel_domain_raw="raw_distorted_0based",
            vistas_triangulacao=[1, 3],
            vista_validacao=2,
            legenda_fonte=["fluxo_optico", "ancoras"],
            legenda_origem_pose=d["legenda_origem"],
            unidades_xyz="m",
        )
        guardar_observacoes(path, m)
        # Reportamos separadamente o pior erro nas vistas de triangulação e o erro na vista de validação.
        e = m["erros"][:, [0, 2]].max(axis=1)
        f = m["erros"][:, 1]
        fontes = m["fonte"].ravel()
        ang = m["angulo"].ravel()
        centros = d[f"G_{c}"][:, :3, 3]
        # A distância aqui é entre os extremos. Na seleção medimos de A à vista intermédia.
        base = np.linalg.norm(centros[id_pose[:, 0]] - centros[id_pose[:, 2]], axis=1).astype(np.float32)
        todas_e.append(e)
        todas_f.append(f)
        todos_ang.append(ang)
        todas_baselines.append(base)
        metricas.append(
            [
                c,
                n,
                int((fontes == 0).sum()),
                int((fontes == 1).sum()),
                len(np.unique(ids)),
                *erros_px(e),
                *erros_px(f),
                np.median(ang),
                np.median(base),
                int(np.all(status[:, [0, 2]] <= 1, axis=1).sum()),
                int(np.all(status <= 1, axis=1).sum()),
            ]
        )
        print(c, n, "observações associadas aos voxels e poses", flush=True)
    extr = {k: v for k, v in d.items() if not k.startswith("__")}
    dados = dict(xyz=x, rgb=r, voxel_size_m=voxel, suporte_voxel=suporte, camara_mask=camara_mask, **extr)
    # A âncora mais próxima da identidade identifica a origem do referencial, que pode ficar a meio do vídeo.
    referencia = int(np.argmin(np.max(abs(d["G_ancoras"] - np.eye(4)), axis=(1, 2))))
    dados.update(
        seq_origem=int(d["seq_ancoras"].ravel()[referencia]),
        unidades_xyz="m",
        eixos="X direita, Y baixo, Z frente na pose frontal de referencia",
    )
    escrever_ply_binario(SAIDA / "oeiras_densa_geometrica.ply", x, r)
    savemat(SAIDA / "oeiras_densa_geometrica.mat", dados)
    # Reunimos os erros individuais para que as estatísticas globais tenham em conta todas as observações.
    e, f = np.concatenate(todas_e), np.concatenate(todas_f)
    metricas.append(
        [
            "total",
            len(indices),
            sum(r[2] for r in metricas),
            sum(r[3] for r in metricas),
            len(x),
            *erros_px(e),
            *erros_px(f),
            np.median(np.concatenate(todos_ang)),
            np.median(np.concatenate(todas_baselines)),
            sum(r[-2] for r in metricas),
            sum(r[-1] for r in metricas),
        ]
    )
    gravar(
        SAIDA / "metricas_densificacao.csv",
        [
            "camara",
            "observacoes",
            "novas_fluxo",
            "marcos_ancoras",
            "voxels_1cm",
            "mediana_reproj_px",
            "rms_reproj_px",
            "p90_reproj_px",
            "mediana_validacao_px",
            "rms_validacao_px",
            "p90_validacao_px",
            "angulo_mediano_graus",
            "baseline_mediana_m",
            "triangulacoes_poses_geometricas",
            "tres_poses_geometricas",
        ],
        metricas,
    )
    print("Nuvem final", len(x), "pontos em voxels de", voxel, "m; observações", len(indices), flush=True)


def nuvem():
    pasta = SAIDA / "observacoes"
    pasta.mkdir(exist_ok=True, parents=True)
    pose_path = SAIDA / "poses/poses_geometricas.mat"
    d = loadmat(pose_path)
    indice = ler_manifesto(MASCARAS)
    estatisticas = []
    for c in CAMERAS:
        passo = PASSO_OUTRAS if c in ("front", "back") else PASSO_LATERAL
        dados, frames, mascaras, pixels = reconstruir_camera(d, c, (0, 60), passo, indice)
        # Os marcos das âncoras entram na mesma nuvem e conservam a indicação da sua origem.
        ancoras = observacoes_ancoras(d, c, pose_path.parent, (0, 60))
        if ancoras is not None:
            dados = {k: np.concatenate([dados[k], ancoras[k]]) for k in dados}
        guardar_observacoes(pasta / f"observacoes_{c}.mat", dados)
        estatisticas.append([c, frames, mascaras, pixels])
    gravar(pasta / "mascaras.csv", ["camara", "fotogramas", "mascaras_aplicadas", "pixels_excluidos"], estatisticas)
    fundir(pasta, pose_path)


# 13. Execução por etapas no diretório privado indicado em --projeto.


def verificar(fase):
    ficheiros = [ORIGEM, MASCARAS]
    for c in CAMERAS:
        ficheiros.append(ROOT / "calib2/calibracao" / f"K_{c}.mat")
        ficheiros.append(ROOT / "oeiras" / f"2026-12-04_15-14-37-{c}.mp4")
        # Ao executar apenas a nuvem precisamos dos marcos e das poses guardados pela fase anterior.
        if fase == "nuvem":
            ficheiros.append(SAIDA / "poses" / f"trilhas_{c}.npz")
    if fase == "nuvem":
        ficheiros.append(SAIDA / "poses/poses_geometricas.mat")
    faltam = [str(f) for f in ficheiros if not f.is_file()]
    if faltam:
        raise FileNotFoundError("Faltam ficheiros no projeto:\n" + "\n".join(faltam))
    print("Ficheiros de entrada verificados em", ROOT)


def main(argv=None):
    fases = {
        "intrinsecos": intrinsecos,
        "extrinsecos": extrinsecos,
        "montagem": montagem,
        "trajetoria": percurso,
        "baselines": baselines,
        "pares_intermedios": densificar_pares,
        "camaras": exportar_camaras,
        "densificacao_inicial": densificacao_inicial,
        "referencia": referencia,
        "poses": poses_geometricas,
        "nuvem": nuvem,
    }
    parser = argparse.ArgumentParser(prog="python main.py geometry", description=__doc__)
    parser.add_argument("--projeto", type=Path, required=True, help="Cópia de trabalho privada com dados da Pessoa 1.")
    parser.add_argument(
        "--fase",
        default="todas",
        choices=(*fases, "verificar", "stereo", "todas"),
        help="Todas executa poses e nuvem a partir da referência densa.",
    )
    parser.add_argument("--inicio", type=float, default=18.027, help="Início em segundos, apenas para stereo.")
    parser.add_argument("--fim", type=float, default=18.53, help="Fim em segundos, apenas para stereo.")
    parser.add_argument("--passo-frames", type=int, default=18, help="Separação em fotogramas, apenas para stereo.")
    args = parser.parse_args(argv)
    if not args.projeto.is_dir():
        parser.error(f"Pasta do projeto inexistente: {args.projeto}")
    projeto(args.projeto)
    fase = args.fase
    if fase in ("verificar", "poses", "nuvem", "todas"):
        verificar(fase)
    if fase == "verificar":
        return
    if fase == "stereo":
        if not np.isfinite([args.inicio, args.fim]).all() or not 0 <= args.inicio < args.fim or args.passo_frames < 1:
            parser.error("Intervalo ou passo inválido.")
        return stereo(args.inicio, args.fim, args.passo_frames)
    cv.setNumThreads(1 if fase in ("intrinsecos", "extrinsecos") else 2 if fase in ("poses", "nuvem", "todas") else 3)
    # A opção «todas» retoma a referência densa já existente e executa as duas etapas finais.
    for etapa in ("poses", "nuvem") if fase == "todas" else (fase,):
        fases[etapa]()
