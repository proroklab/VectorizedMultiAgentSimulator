#!/usr/bin/env python3
"""Generate the scenario gallery assets with real VMAS renders.

For each scenario: make_env(num_envs=1, cpu, seed=0, defaults), reset,
80 small random-action steps, capturing env.render(mode="rgb_array")
every other step. Writes <scenario>.png (frame at step 20, 560x560) and
<scenario>.gif (40 frames, 360x360, 8 fps) into
docs/source/_static/scenarios/.

Requires a working OpenGL stack (pyglet): on a headless Linux box run
under a virtual frame buffer, e.g.

    xvfb-run -a -s "-screen 0 1400x900x24" python docs/generate_scenario_gallery.py

If pyglet cannot find libGLU, install it (apt-get install libglu1-mesa)
or point LD_LIBRARY_PATH at a directory containing libGLU.so.1.
GIF optimisation uses ffmpeg if available.
"""
import os
import shutil
import subprocess
import traceback

import torch
import vmas
from PIL import Image

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "source",
    "_static",
    "scenarios",
)


def render(name):
    env = vmas.make_env(name, num_envs=1, device="cpu", seed=0, clamp_actions=True)
    env.reset()
    generator = torch.Generator().manual_seed(0)
    env.render(mode="rgb_array")  # first frame is blank (buffer swap)
    frames = []
    for step in range(80):
        actions = [
            (
                torch.rand((1, env.get_agent_action_size(agent)), generator=generator)
                * 2
                - 1
            )
            * 0.7
            for agent in env.agents
        ]
        env.step(actions)
        if step % 2 == 0:
            frame = env.render(mode="rgb_array")
            frames.append(Image.fromarray(frame).resize((360, 360)))
        if step == 20:
            frame = env.render(mode="rgb_array")
            Image.fromarray(frame).resize((560, 560)).save(
                os.path.join(OUT, f"{name}.png"), optimize=True
            )
    gif_path = os.path.join(OUT, f"{name}.gif")
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    if shutil.which("ffmpeg"):
        tmp_path = gif_path + ".tmp.gif"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                gif_path,
                "-vf",
                "fps=8,scale=360:360:flags=lanczos,split[a][b];"
                "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                tmp_path,
            ],
            check=True,
        )
        os.replace(tmp_path, gif_path)
    return os.path.getsize(os.path.join(OUT, f"{name}.png")), os.path.getsize(gif_path)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in vmas.scenarios + vmas.mpe_scenarios:
        try:
            png_size, gif_size = render(name)
            print(f"OK {name}: png {png_size} bytes, gif {gif_size} bytes")
        except Exception:
            traceback.print_exc()
            print(f"FAIL {name}")


if __name__ == "__main__":
    main()
