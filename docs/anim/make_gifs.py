"""Make the animations of docs/PHYSICS.md (GIFs in this folder).

    python3 docs/anim/make_gifs.py --all
    python3 docs/anim/make_gifs.py pn_bias reverse_recovery      # computed by the simulator
    python3 docs/anim/make_gifs.py box_method sg_flux stabilized_cycles
    python3 docs/anim/make_gifs.py --gif video.mp4 out.gif        # one rendered video to a GIF

pn_bias and reverse_recovery run SemiSim 3D's core and need only the
program (NumPy, Matplotlib, Pillow).  The three schematics are Manim scenes
(scenes.py): they need Manim Community (pip install manim, which needs
LaTeX for the formulas; --manim PATH if it is not on the PATH) and ffmpeg.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = {"box_method": "BoxMethod", "sg_flux": "ScharfetterGummel", "stabilized_cycles": "StabilizedCycles"}
DATA = {"pn_bias": "pn_bias.py", "reverse_recovery": "reverse_recovery.py"}


def run(cmd):
    print("  $ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def to_gif(video, gif, width=800, fps=12, colors=96):
    """A video to a looping GIF with one palette made from all its frames."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg is needed to turn the Manim videos into GIFs")
    pal = os.path.join(tempfile.mkdtemp(), "palette.png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    run([ff, "-y", "-loglevel", "error", "-i", video, "-vf", f"{vf},palettegen=max_colors={colors}:stats_mode=full",
         pal])
    run([ff, "-y", "-loglevel", "error", "-i", video, "-i", pal, "-lavfi",
         f"{vf}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", gif])
    shutil.rmtree(os.path.dirname(pal), ignore_errors=True)
    print(f"  {gif}: {os.path.getsize(gif) / 1e6:.2f} MB", flush=True)


def scene(name, manim):
    media = tempfile.mkdtemp(prefix="semisim_manim_")
    run(manim + ["-r", "960,540", "--fps", "15", "--media_dir", media, os.path.join(HERE, "scenes.py"), SCENES[name]])
    vids = glob.glob(os.path.join(media, "videos", "**", SCENES[name] + ".mp4"), recursive=True)
    if not vids:
        raise SystemExit(f"Manim made no video for {SCENES[name]}")
    to_gif(vids[0], os.path.join(HERE, name + ".gif"))
    shutil.rmtree(media, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help=", ".join(list(SCENES) + list(DATA)))
    ap.add_argument("--all", action="store_true", help="every animation")
    ap.add_argument("--manim", default=None, help="the manim command (default: manim on the PATH)")
    ap.add_argument("--gif", nargs=2, metavar=("VIDEO", "GIF"), help="convert one video and stop")
    a = ap.parse_args(argv)
    if a.gif:
        to_gif(*a.gif)
        return 0
    names = list(SCENES) + list(DATA) if a.all else a.names
    bad = [n for n in names if n not in SCENES and n not in DATA]
    if bad or not names:
        ap.error("name one or more of: " + ", ".join(list(SCENES) + list(DATA)) + " (or --all)")
    manim = [a.manim] if a.manim else ([shutil.which("manim")] if shutil.which("manim") else
                                       [sys.executable, "-m", "manim"])
    for n in names:
        print(n, flush=True)
        if n in DATA:
            run([sys.executable, os.path.join(HERE, DATA[n]), os.path.join(HERE, n + ".gif")])
        else:
            scene(n, manim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
