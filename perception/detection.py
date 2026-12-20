"""Full-rate instance segmentation and image tracking for the six Oeiras cameras.

YOLO estimates a bounding box and a mask for each detected instance. BoT-SORT
assigns identities within each camera stream. The module can run inference or
restore archived detections after checking frame indices, presentation timestamps,
image dimensions and luminance against the original video.

Each frame has separate instance masks and a binary mask for static
reconstruction. A value of 0 excludes people and vehicles, including parked
vehicles, while 255 retains eligible pixels. Traffic lights and stop signs remain
eligible. The lower part of each suitable mask supplies a candidate ground-contact
pixel. The motion module uses these observations to estimate vehicle positions and
classify motion in world coordinates.
"""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from shared.utils import CAMERAS, CLIP, MASKS, MOTION, ROOT, SOURCE, digest, exposures, read, save_json

WEIGHTS = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"
OPTIONS = {
    "imgsz": 960,
    # Além de pessoas e veículos, detetamos semáforos (9) e sinais de STOP (11).
    "classes": [0, 1, 2, 3, 5, 7, 9, 11],
    "confidence": 0.22,
    "margin_px": 8,
    "tracker": "botsort.yaml",
}
# Pessoas e veículos ficam de fora da reconstrução estática. Os sinais servem de referência.
MOVABLE = {0, 1, 2, 3, 5, 7}
CARS = {"car", "bus", "truck"}
VEHICLES = CARS | {"motorcycle", "bicycle"}


# O contacto fica em píxeis da imagem original. A correção da distorção é feita ao calcular o raio.
def contact(mask: np.ndarray) -> list[int] | None:
    """Bottom support candidate, using a low row with multiple foreground pixels."""
    # Exigimos três píxeis na mesma linha para ignorar pontos isolados abaixo da silhueta.
    y = np.flatnonzero(np.count_nonzero(mask, axis=1) >= 3)
    # Se a máscara chega ao limite inferior, a imagem pode cortar a zona de contacto com o chão.
    if not len(y) or y[-1] >= len(mask) - 2:
        return None
    row = int(y[-1])
    # Uma roda pode aparecer mais abaixo do que a outra. Usamos a largura da faixa inferior
    # para que o ponto de contacto estimado não salte de um pneu para o outro.
    band = max(2, round((row - y[0]) * 0.10))
    xs = np.flatnonzero(mask[max(0, row - band) : row + 1].any(axis=0))
    return [int((xs[0] + xs[-1]) // 2), row]


def valid_mask(shape: tuple[int, int], detections: list[tuple[int, np.ndarray]], margin: int) -> np.ndarray:
    """Return raw static validity. Landmark classes remain valid."""
    # O branco marca o fundo utilizável. Mesmo sem identidade atribuída, um veículo oculta a estrada.
    valid = np.full(shape, 255, np.uint8)
    for category, mask in detections:
        if mask.shape != shape:
            raise ValueError("Mask resolution mismatch")
        if category in MOVABLE:
            valid[mask != 0] = 0
    if margin:
        # Erodir a região branca alarga a zona excluída e cobre pequenos erros no contorno.
        valid = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1,) * 2))
    return valid


def _masks(result) -> np.ndarray:
    if result.masks is None:
        # Uma imagem sem deteções é válida. Se houver caixas sem máscaras, falta a segmentação.
        if len(result.boxes):
            raise ValueError("Use segmentation weights")
        return np.empty((0, *result.orig_shape), dtype=np.uint8)
    masks = result.masks.data.detach().cpu().numpy().astype(np.uint8)
    # Cada caixa tem de corresponder a uma máscara à resolução do vídeo original.
    if masks.shape != (len(result.boxes), *result.orig_shape):
        raise ValueError("Expected retina masks")
    return masks


def appearance(image, mask, xyxy):
    """Colour quantiles in Lab for continuation and cross-camera tests."""
    x, y, u, v = np.asarray(xyxy).round().astype(int)
    # A caixa pode incluir muita estrada. Para caracterizar a cor usamos só os píxeis da instância.
    pixels = image[y:v, x:u][mask[y:v, x:u] > 0]
    if not len(pixels):
        return None
    # Nas máscaras grandes, amostramos a intervalos regulares para reduzir o custo da conversão.
    bgr = np.ascontiguousarray(pixels[:: max(1, len(pixels) // 2000)].reshape(-1, 1, 3))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, 0]
    # Os três quartis de cada canal são pouco sensíveis a reflexos que ocupem poucos píxeis.
    return np.percentile(lab, [25, 50, 75], axis=0).round(1).ravel().tolist()


def fingerprint(frame):
    # O FFmpeg pode acrescentar bytes no fim de cada linha. Só a luminância da área visível
    # deve entrar na assinatura que identifica a imagem.
    data = frame.planes[0]
    pixels = np.frombuffer(data, dtype=np.uint8, count=data.line_size * frame.height)
    return hashlib.sha256(np.ascontiguousarray(pixels.reshape(frame.height, -1)[:, : frame.width])).hexdigest()


def track_ids(tracked, name):
    """Match native masks before and after the tracker. Leave collisions unassigned."""
    ids = {}
    if tracked.boxes.id is not None:
        # O BoT-SORT pode alterar a ordem das deteções. A assinatura da máscara permite
        # recuperar a correspondência mesmo depois dessa reordenação.
        masks = np.packbits(_masks(tracked), axis=2)
        for bits, number in zip(masks, tracked.boxes.id.tolist(), strict=True):
            signature = hashlib.blake2b(bits, digest_size=16).digest()
            # O mesmo número pode ser atribuído por câmaras diferentes. O prefixo identifica a origem.
            ids[signature] = None if signature in ids else f"{CLIP}/{name}/{int(number)}"
    return ids


def infer(name, out):
    """Run one persistent tracker per camera using the original frames in decode order."""
    os.environ.update(YOLO_CONFIG_DIR=str((MOTION / "yolo").resolve()), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    import ultralytics
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    weights = SOURCE / "weights/yolo26n-seg.pt"
    # Fixamos os pesos e a versão usados na execução de referência para poder comparar resultados.
    if digest(weights) != WEIGHTS or ultralytics.__version__ != "8.4.234":
        raise ValueError("Detector weights or package version differ from accepted run")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    model.add_callback("on_predict_start", lambda predictor: torch.set_num_threads(2))
    # Guardamos as deteções antes da associação para recuperar também as que ficam sem ID.
    original = []
    model.add_callback("on_predict_postprocess_end", lambda p: original.append(p.results[0]))
    frames = []
    tracker = None
    with ZipFile(out.with_suffix(".partial"), "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for i, (_, frame) in enumerate(exposures(name)):
            image = frame.to_ndarray(format="bgr24")
            original.clear()
            tracked = model.track(
                image,
                # O seguimento depende do histórico das imagens anteriores desta câmara.
                persist=True,
                tracker=OPTIONS["tracker"],
                device="0",
                imgsz=OPTIONS["imgsz"],
                conf=OPTIONS["confidence"],
                classes=OPTIONS["classes"],
                retina_masks=True,
                verbose=False,
                save=False,
            )[0]
            raw = original[0]
            live = model.predictor.trackers[0]
            if tracker is None:
                tracker = live
            # A primeira imagem tem índice 0 no vídeo e número 1 no BoT-SORT.
            if live is not tracker or live.frame_id != i + 1 or not raw.boxes.data.is_cuda:
                raise ValueError("Lost CUDA or tracker continuity")
            ids = track_ids(tracked, name)
            detections = []
            rows = zip(
                _masks(raw), raw.boxes.cls.tolist(), raw.boxes.conf.tolist(), raw.boxes.xyxy.tolist(), strict=True
            )
            for k, (mask, cls, score, box) in enumerate(rows):
                # A máscara ocupa um bit por píxel. O par (i, k) identifica a imagem e a deteção no ZIP.
                bits = np.packbits(mask, axis=1)
                archive.writestr(f"{i}/{k}", bits.tobytes())
                key = hashlib.blake2b(bits, digest_size=16).digest()
                detections.append(
                    {
                        "label": raw.names[int(cls)],
                        "class_id": int(cls),
                        "confidence": score,
                        "xyxy": box,
                        "track": ids.get(key),
                        "lab": appearance(image, mask, box),
                    }
                )
            frames.append(
                {
                    "index": i,
                    "tracker_frame": live.frame_id,
                    "luma": fingerprint(frame),
                    "detections": detections,
                    "size": list(image.shape[1::-1]),
                }
            )
        # Estes parâmetros permitem confirmar, ao ler o ZIP, como foi feito o seguimento.
        run = {
            "camera": name,
            "tracker": type(tracker).__name__,
            "gmc": tracker.args.gmc_method,
            "reid": tracker.args.with_reid,
            "buffer": tracker.args.track_buffer,
            "frame_stride": 1,
            "ultralytics": ultralytics.__version__,
            "torch": str(torch.__version__),
        }
        archive.writestr("run.json", json.dumps({"frames": frames, "run": run, "parameters": OPTIONS}))
    out.with_suffix(".partial").rename(out)


def save_binary(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), mask, [cv2.IMWRITE_PNG_BILEVEL, 1]):
        raise OSError(path)


def restore_masks(archive, dest, f, margin):
    """Decode and write just one exposure. No tracker state or ordering here."""
    # O índice local i identifica a entrada no ZIP. O número de sequência seq identifica o PNG.
    seq, i = f["frame_seq_no"], f["index"]
    width, height = f["size"]
    instances = []
    for k, d in enumerate(f["detections"]):
        bits = np.frombuffer(archive.read(f"{i}/{k}"), np.uint8).reshape(height, -1)
        # Se a largura não for múltipla de oito, o último byte de cada linha tem bits a mais.
        mask = np.unpackbits(bits, axis=1, count=width)
        d["mask"] = f"instances/{seq}_{k}.png"
        d["contact_px"] = contact(mask) if d["class_id"] in MOVABLE else None
        instances.append((d["class_id"], mask))
        save_binary(dest / d["mask"], mask)
    save_binary(dest / f["valid"], valid_mask((height, width), instances, margin))


def timing(name):
    """Use the exact SEI intersection for front times and keep unmatched local exposures."""
    rows = read(ROOT / "input" / f"{name}-decode.json")["rows"]
    front = read(ROOT / "input/front-decode.json")["rows"]
    # Os vídeos podem ter números de imagens diferentes. O número de sequência no SEI liga
    # cada imagem ao relógio da frontal. Sem correspondência, conservamos só o tempo local.
    clock = {r["seq"]: r["local_t"] for r in front}
    if len(clock) != len(front) or any(b["pts"] <= a["pts"] for a, b in pairwise(rows)):
        raise ValueError("Ambiguous exposure clock")
    for i, r in enumerate(rows):
        if i != r["index"]:
            raise ValueError("Nonconsecutive exposures")
        seq = r["seq"]
        yield {
            "camera": name,
            "clip": CLIP,
            "local_t": r["local_t"],
            "t": clock.get(seq),
            "space": "raw",
            "frame_seq_no": seq,
            "pts": r["pts"],
            "valid": f"valid/{seq}.png",
        }


def check_detector(doc, name):
    run = doc["run"]
    if (
        doc["parameters"] != OPTIONS
        or run["camera"] != name
        or run["tracker"] != "BOTSORT"
        or run["gmc"] != "sparseOptFlow"
        or run["reid"]
        or run["frame_stride"] != 1
        or run["buffer"] != 30
    ):
        raise ValueError("Unexpected detector, tracker or camera")


def restore(name, source):
    dest = MASKS / name
    if (dest / "frames.json").exists():
        raise FileExistsError(dest)
    with ZipFile(source) as archive:
        doc = json.loads(archive.read("run.json"))
        check_detector(doc, name)
        frames = doc["frames"]
        # O ZIP não contém o vídeo. Conferimos a luminância de cada imagem, além do instante
        # e da resolução, para detetar uma eventual troca de ficheiros.
        for i, (f, identity, (_, frame)) in enumerate(zip(frames, timing(name), exposures(name), strict=True)):
            if (
                f["index"] != i
                or f["tracker_frame"] != i + 1
                or frame.pts != identity["pts"]
                or f["size"] != [frame.width, frame.height]
                or f["luma"] != fingerprint(frame)
            ):
                raise ValueError(f"Unmatched frame {name} {i}")
            f.update(identity)
        # Com todas as imagens validadas, podemos reconstruir as máscaras em paralelo.
        with ThreadPoolExecutor(max_workers=4 if name == "front" else 2) as pool:
            jobs = [pool.submit(restore_masks, archive, dest, f, OPTIONS["margin_px"]) for f in frames]
            for job in jobs:
                job.result()
    duration = frames[-1]["local_t"] - frames[0]["local_t"]
    doc["run"].update(fps=(len(frames) - 1) / duration, luma_verified=len(frames))
    save_json(dest / "frames.json", doc)


# O detetor pode alternar entre carro, autocarro e camião ao mudar o ângulo de observação.
def compatible(a, b):
    return a == b or {a, b} <= CARS


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    # A IoU é a área de interseção dividida pela área da união. Se as caixas estiverem
    # separadas num dos eixos, a dimensão da interseção nesse eixo é zero.
    area = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)
    return area / np.maximum((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - area, 1e-8)


def duplicate(a, b, mask):
    """Only mutually redundant instances of the same or confusable COCO class."""
    if a["label"] not in VEHICLES or not compatible(a["label"], b["label"]):
        return False
    # A comparação das caixas evita ler os PNG em casos óbvios. Duas caixas quase iguais
    # ainda podem conter silhuetas distintas, pelo que a decisão final usa as máscaras.
    if overlap(a["xyxy"], b["xyxy"]) < 0.8:
        return False
    first, second = mask(a), mask(b)
    return np.count_nonzero(first & second) >= 0.85 * max(1, np.count_nonzero(first | second))


def colour_delta(a, b):
    if a is None or b is None:
        return np.inf
    # Cada linha representa um quartil. Calculamos a distância em Lab antes de tirar a média.
    return float(np.linalg.norm((np.asarray(a) - b).reshape(3, 3), axis=1).mean())


def split_identity(a, b):
    """Break an ID after a loss or incompatible observations. Do not repair by proximity."""
    if not compatible(a["label"], b["label"]) or b["t"] - a["t"] > 0.4:
        return True
    iou = overlap(a["xyxy"], b["xyxy"])
    # Uma mudança de cor só quebra a identidade se a sobreposição também for fraca.
    # Com menos de 8 % de sobreposição, a geometria por si só basta para a quebrar.
    return iou < 0.08 or (iou < 0.65 and colour_delta(a["lab"], b["lab"]) > 38)


def clean(detections, folder, last, index):
    def mask(d):
        return cv2.imread(str(folder / d["mask"]), cv2.IMREAD_GRAYSCALE)

    def priority(d):
        # Entre duplicados, damos prioridade à continuidade, depois à presença de ID e por fim à confiança.
        old = last.get(d["track"])
        continuing = bool(
            old
            and old["index"] == index - 1
            and overlap(old["xyxy"], d["xyxy"]) > 0.7
            and colour_delta(old["lab"], d["lab"]) < 18
        )
        return continuing, bool(d["track"]), d["confidence"]

    kept = []
    for d in sorted(detections, key=priority, reverse=True):
        if not any(duplicate(d, k, mask) for k in kept):
            kept.append(d)
    return kept


def reconnect(current, last, mask):
    """Repair only a unique adjacent-frame continuation of a lost mask.

    last maps native IDs to their most recent observation. A continuing native
    ID always has priority unless its instance is visibly incompatible.
    """
    # native_id guarda a atribuição do BoT-SORT. Em id guardamos a identidade corrigida.
    used = set()
    broken = []
    for row in current:
        key = row["native_id"]
        if not key:
            continue
        old = last.get(key)
        if old is not None and not split_identity(old, row):
            row["id"] = old["id"]
            used.add(old["id"])
        else:
            if key in last:
                # O sufixo assinala a primeira imagem do novo segmento se o número já foi usado.
                row["id"] = key + "@" + str(row["seq"])
            broken.append(row)
    # Procuramos uma continuação apenas na imagem seguinte e com um intervalo máximo de 75 ms.
    for row in broken:
        if row["label"] not in VEHICLES:
            continue
        candidates = []
        for old in last.values():
            if (
                not old
                or old["id"] in used
                or row["index"] != old["index"] + 1
                or row["t"] - old["t"] > 0.075
                or not compatible(row["label"], old["label"])
                or colour_delta(row["lab"], old["lab"]) > 14
                or overlap(row["xyxy"], old["xyxy"]) < 0.7
            ):
                continue
            # Só comparamos as silhuetas depois de verificar a classe, a cor e a posição das caixas.
            a, b = mask(row), mask(old)
            if np.count_nonzero(a & b) > 0.7 * max(1, np.count_nonzero(a | b)):
                candidates.append(old["id"])
        if len(candidates) == 1:
            row["id"] = candidates[0]
            row["reconnected"] = True
            used.add(row["id"])
    # Quando uma máscara se divide em duas, o BoT-SORT pode manter o ID no fragmento menor.
    # Se o outro fragmento explicar a maior parte da máscara anterior, podemos passar-lhe
    # esse ID e iniciar um novo percurso para o fragmento menor.
    for new in broken:
        if new.get("reconnected") or new["label"] not in VEHICLES:
            continue
        candidates = []
        for peer in current:
            old = last.get(peer["native_id"])
            if (
                not old
                or old["id"] != peer["id"]
                or new["index"] != old["index"] + 1
                or new["t"] - old["t"] > 0.075
                or not compatible(old["label"], new["label"])
                or overlap(old["xyxy"], new["xyxy"]) < 0.7
                or overlap(old["xyxy"], peer["xyxy"]) > 0.65
                or colour_delta(old["lab"], new["lab"]) > 12
            ):
                continue
            parent, a, b = mask(old), mask(new), mask(peer)
            area = max(1, np.count_nonzero(parent))
            same = np.count_nonzero(parent & a)
            # A nova silhueta tem de cobrir mais de 60 % da anterior e caber quase toda dentro dela.
            # Os dois fragmentos atuais também têm de ocupar zonas distintas.
            if (
                same > 0.60 * area
                and same > 0.90 * np.count_nonzero(a)
                and np.count_nonzero(parent & b) < 0.40 * area
                and np.count_nonzero(a & b) < 0.10 * area
            ):
                candidates.append(peer)
        if len(candidates) == 1:
            peer = candidates[0]
            new["id"] = peer["id"]
            new["reconnected"] = True
            peer["id"] = peer["native_id"] + "@" + str(peer["seq"])
    if len({r["id"] for r in current if r["id"]}) != sum(bool(r["id"]) for r in current):
        raise ValueError("An identity cannot occupy two masks at the same instant")
    # Se o ID mudou de dono, anulamos a ligação antiga para evitar que reapareça mais tarde.
    current_ids = {r["id"]: r["native_id"] for r in current if r["id"]}
    for key, old in list(last.items()):
        if old and current_ids.get(old["id"], key) != key:
            last[key] = None
    last.update({r["native_id"]: r for r in current if r["native_id"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("infer", "restore"))
    parser.add_argument("--cameras", nargs="+", choices=CAMERAS, default=CAMERAS)
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    for name in args.cameras:
        filename = f"full-{name}.zip"
        # Os dois modos usam a mesma validação e escrita dos PNG. Só muda a origem do ZIP.
        if args.mode == "infer":
            archive = MOTION / "transfer" / filename
            infer(name, archive)
        else:
            archive = Path("inputs/tracking") / filename
        restore(name, archive)
        print(name, MASKS / name, flush=True)
