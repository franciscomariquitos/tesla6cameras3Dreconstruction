"""Shared file handling and frame association for the Oeiras recordings.

The module defines the six camera names and the locations of private inputs and
generated results. It reads the Tesla sequence number from H.264 supplementary
enhancement information (SEI). This identifier links corresponding exposures
across cameras even when their local frame indices differ.

The decoding routines use presentation timestamps to retrieve the requested
images. Before a reconstruction stage uses a mask, the association checks compare
the recording, camera, frame index, timestamp and sequence number with the stored
detection and survey records. Additional checks enforce binary mask values, image
dimensions and the convention that excluded pixels in prepared photographs are
black.
"""

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

# PIV_INPUT aponta para as gravações e a calibração privadas. Os caminhos dos resultados
# são relativos à pasta de execução, para se poder trabalhar sem escrever nas gravações.
CLIP = "2026-12-04_15-14-37"
SOURCE = Path(os.environ.get("PIV_INPUT", "."))
ROOT = Path("inputs/phase6")
MOTION = Path("results/motion")
MASKS = MOTION / "gpu/full"
SCENE = MOTION / "web/scene"
BASE = Path("results/presentation")
STUDY = Path("results/road-study/full")
MAP = Path("results/gaussian-map/full")
STREET = Path("results/gaussian-street")
FINISH = Path("results/finish")
CAMERAS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")


def save_json(path: Path, value: object, *, compact=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publicamos o ficheiro só no fim da escrita. Se a serialização falhar, a versão
    # anterior continua legível e nenhum consumidor recebe um JSON a meio.
    tmp = path.with_suffix(".tmp")
    if compact:
        text = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    else:
        text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_image(path: Path, image, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(path)


def binary(path: Path, size: tuple[int, int]) -> np.ndarray:
    # A calibração guarda (largura, altura). O NumPy indexa a imagem por (linha, coluna).
    # Ler sem conversão também permite detetar máscaras RGB ou com valores intermédios.
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint8 or im.shape != size[::-1] or np.any((im != 0) & (im != 255)):
        raise ValueError(f"Expected a native binary mask at {path}")
    return im


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def videos(source):
    return {c: source / "videos" / CLIP / f"{CLIP}-{c}.mp4" for c in CAMERAS}


def check_identity(f, raw, row):
    """Cross-check geometry, actual video decode and GPU output before reading a mask."""
    # O índice conta fotogramas dentro de um vídeo e o PTS indica quando cada um é apresentado.
    # O SEI permite cruzar câmaras mesmo quando uma delas perdeu um fotograma.
    if not (
        f["index"] == raw["index"] == row["index"]
        and f["pts"] == raw["pts"] == row["pts"]
        and f["seq"] == raw["seq"] == row["frame_seq_no"]
        and f["camera"] == row["camera"]
        and row["clip"] == CLIP
        and row["space"] == "raw"
        and f["size"] == row["size"]
        and row["valid"] == f"valid/{f['seq']}.png"
    ):
        raise ValueError(f"Unmatched mask for {f['camera']} {f['seq']}")


# As unidades NAL do H.264 têm um prefixo de três ou quatro bytes. Só nos interessa
# a mensagem SEI que contém o contador gravado pelo Tesla.
START_CODE = re.compile(rb"\x00\x00(?:\x00)?\x01")
TESLA_SEI = re.compile(rb"^\x06\x05.\x42+\x69\x08.\x10.\x18", re.DOTALL)


def frame_index(path):
    """Lê o frame_seq_no do pacote SEI e conserva o índice e PTS de vídeo."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    index = {}
    try:
        if not cap.set(cv2.CAP_PROP_FORMAT, -1):
            raise RuntimeError(f"Sem acesso aos pacotes H264 de {path.name}.")
        for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            ok, packet = cap.read()
            if not ok:
                break
            matches = [(nal, TESLA_SEI.match(nal)) for nal in START_CODE.split(packet.tobytes())]
            # O codificador intercala 03 em certas sequências de zeros para evitar um falso início
            # de pacote. Retiramo-lo antes de interpretar o contador.
            fields = [nal[match.end() :].replace(b"\x00\x00\x03", b"\x00\x00") for nal, match in matches if match]
            if len(fields) != 1:
                continue
            seq = 0
            # O contador ocupa um número variável de bytes. Cada um acrescenta sete bits,
            # a começar pelos menos significativos. O bit de cima indica se há outro byte.
            for shift, byte in enumerate(fields[0][:10]):
                seq |= (byte & 127) << (7 * shift)
                if byte < 128:
                    if seq <= next(reversed(index), -1):
                        raise RuntimeError(f"IDs SEI fora de ordem em {path.name}.")
                    index[seq] = (i, cap.get(cv2.CAP_PROP_POS_MSEC))
                    break
    finally:
        cap.release()
    if not index:
        raise RuntimeError(f"Sem IDs SEI em {path.name}.")
    return index


def indice_descodificavel(video):
    indices = frame_index(video)
    cap = cv2.VideoCapture(str(video))
    try:
        # O último pacote pode conter SEI mesmo sem um fotograma descodificável.
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, next(reversed(indices.values()))[0] - 50))
        pts = -1.0
        while cap.grab():
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)
    finally:
        cap.release()
    return {s: item for s, item in indices.items() if item[1] <= pts + 0.5}


def decode(path, rows, *, seek=False, time_base=None):
    """Match decoded PTS. A seek loses absolute indices, so reserve it for known reappearances."""
    import av

    wanted = {r["pts"]: r for r in rows}
    if not wanted:
        return
    if len(wanted) != len(rows):
        raise ValueError("Repeated PTS")
    # A leitura integral inclui os fotogramas que a lista de edição do MP4 poderia
    # ocultar. Assim o índice continua a coincidir com o usado na inferência.
    options = {} if seek else {"ignore_editlist": "1"}
    with av.open(str(path), options=options) as stream:
        video = stream.streams.video[0]
        video.thread_count = 4 if seek else 2
        # O salto pode aterrar num fotograma-chave anterior. Descodificamos a partir
        # daí e só entregamos as imagens cujo PTS foi pedido.
        if seek:
            stream.seek(min(wanted), stream=video, backward=True)
        for i, frame in enumerate(stream.decode(video=0)):
            row = wanted.pop(frame.pts, None)
            if row is None:
                continue
            # O PTS é um número de unidades do relógio do vídeo. Sem a mesma base de tempo,
            # dois valores iguais podem corresponder a instantes diferentes.
            if not seek and (
                i != row["index"] or tuple(time_base or row["time_base"]) != frame.time_base.as_integer_ratio()
            ):
                raise ValueError(f"{path.name} index or time base mismatch at {i}")
            yield row, frame
            if not wanted:
                return
    raise ValueError(f"Unmatched PTS {list(wanted)[:5]}")


def exposures(name):
    doc = read(ROOT / "input" / f"{name}-decode.json")
    path = videos(SOURCE)[name]
    if digest(path) != doc["sha256"]:
        raise ValueError(f"Unexpected recording {name}")
    yield from decode(path, doc["rows"], time_base=doc["time_base"])


def frames_at(video, rows, *, seek=False):
    for row, frame in decode(video, rows, seek=seek):
        yield row, frame.to_ndarray(format="bgr24")


def survey_frames(meta, name, decoded=None):
    """Bind the SEI, decoded frame and native mask before any surface projection."""
    decoded = decoded or read(ROOT / "input" / f"{name}-decode.json")
    doc = read(MASKS / name / "frames.json")
    # A deteção cobre a gravação completa. A reconstrução seleciona um subconjunto,
    # mas cada índice desse subconjunto tem de apontar para a imagem original verificada.
    rows = doc["frames"]
    if (
        len(rows) != len(decoded["rows"])
        or doc["run"]["luma_verified"] != len(rows)
        or len({r["frame_seq_no"] for r in rows}) != len(rows)
    ):
        raise ValueError(f"Ambiguous or incomplete detector records for {name}")
    for f in meta["frames"]:
        if f["camera"] == name:
            i = f["index"]
            check_identity(f, decoded["rows"][i], rows[i])
            yield f, rows[i]


def masked_image(folder, row):
    """Read rectified observations only when every excluded RGB pixel is black."""
    # Na imagem retificada, o valor zero da máscara exclui o píxel. O teste usa a
    # máscara como referência, porque um píxel preto também pode ser uma sombra válida.
    name = row["key"] + ".png"
    image = cv2.imread(str(folder / "photos" / name))
    mask = binary(folder / "validity" / name, (row["width"], row["height"]))
    if image is None or image.shape[:2] != mask.shape or image[mask == 0].any():
        raise ValueError(f"Bad masked image {name}")
    return image, mask
