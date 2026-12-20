"""Command-line entry point for the Oeiras reconstruction and interactive replay.

The demo command starts a local HTTP server on the loopback interface. It serves
the viewer code and the prepared scene in demo/, while keeping the source
recordings and fitting inputs outside the web directory. The server uses the
Python standard library, so playback can run on a machine without the training
environment.

The run command rebuilds the four scene exports on the CPU from saved geometry and
appearance coefficients. The remaining commands select individual stages of the
offline pipeline, from camera calibration and vehicle tracking to Gaussian fitting
and packaging. Each stage loads its own dependencies when selected.
"""

import argparse
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
VIEWER_FILES = {"/index.html", "/style.css", "/app.js", "/scene.js", "/overlays.js"}
VIEWER_FILES.update({"/FaceNinja-LICENSE", "/FaceNinja-NOTICE", "/CREDITS.md"})


class Viewer(SimpleHTTPRequestHandler):
    """Serve the viewer and its local assets. Keep recordings, inputs and results private."""

    def translate_path(self, path):
        name = urlsplit(path).path
        if name == "/":
            name = "/index.html"
        # A página e os módulos JavaScript estão em viewer/. Os dados da cena vêm de demo/,
        # para que o navegador nunca precise de aceder às gravações nem aos ficheiros de treino.
        if name in VIEWER_FILES:
            return str(ROOT / "viewer" / name[1:])
        # Resolve também ligações simbólicas antes de verificar se o destino pertence à pasta da demonstração.
        asset = Path(super().translate_path(path)).resolve()
        return str(asset if asset.is_relative_to((ROOT / "demo").resolve()) else ROOT / "demo")

    def list_directory(self, path):
        self.send_error(404)


def demo(port):
    if not (ROOT / "demo/scene/full/timeline.json").is_file():
        raise SystemExit("Extract the demo package alongside the code to supply CODE/demo.")
    # O servidor só aceita ligações desta máquina. O navegador pode pedir várias imagens
    # em paralelo enquanto carrega a geometria.
    with ThreadingHTTPServer(("127.0.0.1", port), partial(Viewer, directory=str(ROOT / "demo"))) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    # Estes três módulos têm argumentos próprios. Passamos-lhes só o que vem depois do comando.
    # Os restantes módulos também são importados apenas quando fazem falta. Assim é possível
    # abrir a demonstração com o Python de base, mesmo numa máquina sem CUDA ou OpenCV.
    stages = {
        "geometry": "geometry.part2",
        "perception": "perception.detection",
        "motion": "perception.motion",
    }
    if len(sys.argv) > 1 and sys.argv[1] in stages:
        return import_module(stages[sys.argv[1]]).main(sys.argv[2:])

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("run", help="Rebuild and verify the four frozen exports on CPU")
    web = commands.add_parser("demo", help="Serve the prepared Reality View locally")
    web.add_argument("--port", type=int, default=8938)
    commands.add_parser("geometry", help="Metric reconstruction (see geometry --help)")
    commands.add_parser("perception", help="Restore detections or run camera tracking")
    commands.add_parser("motion", help="Fit trajectories or verify the frozen traffic")
    commands.add_parser("surfaces", help="Photographic facade panels")
    commands.add_parser("road", help="Initial surface, road grade and photographic atlas")
    commands.add_parser("cameras", help="Rectify and mask the calibrated training and evaluation images")
    seeds = commands.add_parser("gaussians", help="Construct the supported map and wall extensions")
    seeds.add_argument("step", choices=("seeds", "propose", "select", "assemble"))
    seeds.add_argument("--cloud", type=Path, help="Registered geometric PLY for propose")
    train = commands.add_parser("train", help="Offline CUDA optimisation and evaluation")
    train.add_argument("--resume", action="store_true", help="Resume interrupted base training only")
    train.add_argument("step", choices=("base", "project", "extensions", "appearance", "mix", "score"))
    commands.add_parser("resolution", help="Prepare selected high-resolution observations on CPU")
    commands.add_parser("prepare", help="Collect derived inputs after private fitting")
    package = commands.add_parser("package-demo", help="Select assets from an accepted web export")
    package.add_argument("web", type=Path)
    package.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.action == "demo":
        return demo(args.port)
    if args.action in ("run", "prepare", "package-demo"):
        from reconstruction import export

        if args.action == "run":
            # A geometria e os coeficientes já estão ajustados. Aqui reconstruímos os quatro
            # ficheiros finais e comparamos o conteúdo com a versão usada na apresentação.
            return export.run(ROOT)
        if args.action == "prepare":
            return export.prepare()
        return export.pack_demo(args.web, args.target)
    if args.action == "gaussians":
        from reconstruction import gaussians

        return gaussians.main(args.step, args.cloud)
    if args.action in ("train", "resolution"):
        from reconstruction import training

        if args.action == "resolution":
            return training.resolution()
        # Só a etapa de base guarda o estado necessário para retomar o otimizador.
        if args.resume and args.step != "base":
            parser.error("--resume is only for the base fit")
        return training.train(args.step, args.resume)
    if args.action == "cameras":
        from shared import cameras

        return cameras.prepare()
    import_module(f"reconstruction.{args.action}").main()


if __name__ == "__main__":
    main()
