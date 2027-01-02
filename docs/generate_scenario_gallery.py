#!/usr/bin/env python3
"""VMAS scenario gallery: matplotlib schematics (NOT pyglet renders).

For each scenario in vmas.scenarios: make_env(num_envs=1, cpu, seed=0, defaults),
reset, 20 small random-action steps, then draw world entities (Sphere/Box/Line
shapes at true position/rotation/size, entity colours) with matplotlib.
Agents: solid fill + black edge. Scripted/non-policy agents: hatched.
Landmarks: translucent; non-colliding landmarks (goals) dashed edge.
Writes <scenario>.png (600x600) + scenarios.json next to this script.
Repo is only read (imported); nothing in the repo is modified.
"""
import json
import math
import os
import sys
import traceback

sys.path.insert(0, os.path.expanduser("~/workspace/vmas-pr-review/repo"))
OUT = os.path.dirname(os.path.abspath(__file__))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.lines import Line2D
import torch
import vmas
from vmas import make_env

DESCRIPTIONS = {
    "balance": "Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.",
    "ball_passage": "Two unconnected agents push a ball through a gap in a wall towards the goal.",
    "ball_trajectory": "Two agents (joint-linked to the ball by default) drive a ball around a circular trajectory at a desired radius/speed.",
    "buzz_wire": "Two agents linked to a ball move it along a narrow straight corridor to the goal without touching the walls.",
    "discovery": "A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.",
    "dispersion": "Agents starting together disperse to reach food/goals spread across the workspace.",
    "dropout": "Only the closest agent should go to the shared goal: team reward for reaching it minus an energy penalty on every agent's movement.",
    "flocking": "Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.",
    "football": "Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.",
    "give_way": "Two agents swap places in a narrow corridor with an asymmetric passage, each reaching its own coloured goal.",
    "joint_passage": "Two identical agents linked by an asymmetric-mass linkage cross a single wall gap and match the goal linkage pose.",
    "joint_passage_size": "Two different-sized agents linked by a linkage cross passages keeping it parallel, then match the goal pose.",
    "multi_give_way": "Four agents in crossing corridors give way to each other to reach their opposite goals.",
    "navigation": "Randomly spawned agents navigate to their individual goals, avoiding collisions (lidar observations by default).",
    "passage": "Five agents spawned in formation cross a wall passage to reach the matching formation of goals on the other side.",
    "reverse_transport": "Transport variant where agents spawn inside a single large package and push it from inside to the goal.",
    "road_traffic": "Connected/automated vehicles drive on an HD-map road network (CPM Lab testbed), following lanes/routes and avoiding collisions.",
    "sampling": "Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.",
    "transport": "Agents cooperatively push a heavy package (box) across the workspace to the goal.",
    "wheel": "Agents push a centrally constrained line to maximise its absolute angular velocity, like spinning a wheel.",
    "wind_flocking": "Two physically heterogeneous agents flock northwards at a set distance against a north-to-south wind.",
}

# Framing overrides where semidim/entity extents would make an unreadable image.
BOUNDS_OVERRIDE = {
    "balance": (-1.15, 1.15, -1.18, 1.12),   # floor box is 10 wide; frame the workspace
    "road_traffic": (-0.25, 4.75, -0.25, 4.25),  # HD map sits in +x/+y quadrant of semidims
    "ball_trajectory": (-0.9, 0.9, -0.9, 0.9),
    "buzz_wire": (-0.55, 0.55, -1.18, 1.18),
}
DEFAULT_WORKSPACE = (-1.15, 1.15, -1.15, 1.15)  # no semidim, entities within ~[-1,1]


def clamp_color(c):
    # entity.color is a tuple at reset but some scenarios rewrite it as a
    # (1,3) tensor during step(); handle both.
    try:
        if hasattr(c, "detach"):
            vals = c.detach().cpu().numpy().ravel().tolist()
        else:
            vals = list(c)
        return tuple(min(1.0, max(0.0, float(x))) for x in vals[:3])
    except Exception:
        return (0.5, 0.5, 0.5)


def entity_corners(e):
    x, y = [float(v) for v in e.state.pos[0].tolist()]
    rot = float(e.state.rot[0])
    s = e.shape
    if hasattr(s, "radius"):
        r = float(s.radius)
        return [(x - r, y - r), (x + r, y + r)]
    length, width = float(s.length), float(getattr(s, "width", 0.0))
    if type(s).__name__ == "Line":
        dx, dy = length / 2 * math.cos(rot), length / 2 * math.sin(rot)
        return [(x - dx, y - dy), (x + dx, y + dy)]
    pts = []
    for lx, ly in [(-length / 2, -width / 2), (length / 2, -width / 2),
                   (length / 2, width / 2), (-length / 2, width / 2)]:
        pts.append((x + lx * math.cos(rot) - ly * math.sin(rot),
                    y + lx * math.sin(rot) + ly * math.cos(rot)))
    return pts


def choose_bounds(name, env):
    if name in BOUNDS_OVERRIDE:
        return BOUNDS_OVERRIDE[name], "framing override (see note)"
    xs, ys = [], []
    for e in env.world.entities:
        length = getattr(e.shape, "length", 0) or 0
        if length > 3.5:  # e.g. balance floor
            continue
        for px, py in entity_corners(e):
            xs.append(px); ys.append(py)
    ex = (min(xs), max(xs), min(ys), max(ys))
    sx, sy = env.world.x_semidim, env.world.y_semidim
    if sx is not None and sy is not None:
        return (-sx * 1.07, sx * 1.07, -sy * 1.07, sy * 1.07), "world x/y semidims (+7% pad)"
    if ex[0] >= -1.3 and ex[1] <= 1.3 and ex[2] >= -1.3 and ex[3] <= 1.3:
        return DEFAULT_WORKSPACE, "no semidim; default [-1.15,1.15]^2 workspace framing"
    padx = max(0.12, 0.1 * (ex[1] - ex[0])); pady = max(0.12, 0.1 * (ex[3] - ex[2]))
    return (ex[0] - padx, ex[1] + padx, ex[2] - pady, ex[3] + pady), "entity extents (+pad); no semidim"


def draw_extras(name, env, ax):
    """Scenario-specific context drawn from scenario attributes. Returns note or ''."""
    sc = env.scenario
    if name == "sampling" and hasattr(sc, "locs"):
        import numpy as np
        xs = np.linspace(-0.975, 0.975, 160); ys = np.linspace(-0.975, 0.975, 160)
        X, Y = np.meshgrid(xs, ys); Z = np.zeros_like(X)
        for loc, cov in zip(sc.locs, sc.cov_matrices):
            mu = loc[0].detach().cpu().numpy().astype(float)
            C = cov[0].detach().cpu().numpy().astype(float)
            inv = np.linalg.inv(C); det = np.linalg.det(C)
            d = np.stack([X - mu[0], Y - mu[1]], axis=-1)
            Z += np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, inv, d)) / (2 * np.pi * math.sqrt(det))
        ax.imshow(Z, extent=[-0.975, 0.975, -0.975, 0.975], origin="lower",
                  cmap="viridis", alpha=0.55, zorder=0, aspect="auto")
        for loc in sc.locs:
            mu = loc[0].tolist()
            ax.plot(mu[0], mu[1], marker="x", color="white", ms=7, mew=1.6, zorder=6)
        return "Gaussian-mixture density heatmap + mode markers (x) from scenario locs/covariances."
    if name == "road_traffic" and hasattr(sc, "map_data"):
        for lane in sc.map_data.get("lanelets", []):
            left = lane["left_boundary"].detach().cpu().numpy()
            right = lane["right_boundary"].detach().cpu().numpy()[::-1]
            poly = Polygon(list(map(tuple, left)) + list(map(tuple, right)),
                           closed=True, facecolor=(0.82, 0.82, 0.82), edgecolor=(0.6, 0.6, 0.6),
                           lw=0.4, zorder=0)
            ax.add_patch(poly)
            c = lane["center_line"].detach().cpu().numpy()
            ax.plot(c[:, 0], c[:, 1], color=(0.55, 0.55, 0.55), lw=0.5, ls=(0, (3, 3)), zorder=1)
        return "Lanelet polygons + dashed centre lines from scenario HD map_data; framed to map quadrant, semidim bounds dashed."
    if name == "football" and hasattr(sc, "pitch_length"):
        L, W = float(sc.pitch_length), float(sc.pitch_width)
        ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, fill=False,
                               edgecolor=(0.35, 0.6, 0.35), lw=1.4, zorder=1))
        ax.plot([0, 0], [-W / 2, W / 2], color=(0.35, 0.6, 0.35), lw=1.0, zorder=1)
        ax.add_patch(Circle((0, 0), 0.18, fill=False, edgecolor=(0.35, 0.6, 0.35), lw=1.0, zorder=1))
        return "Pitch outline/halfway line/centre circle from scenario pitch_length/pitch_width."
    if name == "ball_trajectory" and hasattr(sc, "desired_radius"):
        ax.add_patch(Circle((0, 0), float(sc.desired_radius), fill=False,
                            edgecolor=(0.45, 0.45, 0.45), lw=1.2, ls="--", zorder=1))
        return "Dashed circle = desired trajectory radius."
    if name == "wind_flocking":
        for x in (-0.75, 0.0, 0.75):
            ax.annotate("", xy=(x, 0.72), xytext=(x, 1.02),
                        arrowprops=dict(arrowstyle="->", color=(0.3, 0.5, 0.8), lw=1.6), zorder=2)
        ax.text(0.0, 1.06, "wind (N→S)", ha="center", va="bottom", fontsize=8, color=(0.3, 0.5, 0.8))
        return "Arrows annotate the north-to-south wind (not an entity)."
    if name == "balance":
        ax.annotate("", xy=(1.02, -0.55), xytext=(1.02, -0.15),
                    arrowprops=dict(arrowstyle="->", color=(0.4, 0.4, 0.4), lw=1.6), zorder=2)
        ax.text(1.02, -0.08, "g", ha="center", va="bottom", fontsize=9, color=(0.4, 0.4, 0.4))
        return "Arrow annotates gravity (not an entity); floor box clipped by framing."
    return ""


def render(name):
    env = make_env(name, num_envs=1, device="cpu", seed=0, clamp_actions=True)
    obs = env.reset()
    obs_shapes = [list(o.shape) for o in obs]
    g = torch.Generator().manual_seed(0)
    done_any, steps = False, 0
    for _ in range(20):
        acts = [(torch.rand((1, a.action_size), generator=g) * 2 - 1) * 0.5
                for a in env.agents]
        out = env.step(acts)
        steps += 1
        # step returns (obs, rewards, dones, infos) in default mode
        try:
            dones = out[2]
            if any(bool(d.any()) if hasattr(d, "any") else bool(d) for d in
                   (dones if isinstance(dones, (list, tuple)) else [dones])):
                done_any = True
        except Exception:
            pass

    policy_names = [a.name for a in env.agents]
    bounds, bounds_src = choose_bounds(name, env)
    xmin, xmax, ymin, ymax = bounds
    view_w = xmax - xmin

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_facecolor((0.985, 0.985, 0.98))
    extra_note = draw_extras(name, env, ax)

    sx, sy = env.world.x_semidim, env.world.y_semidim
    if sx is not None and sy is not None:
        ax.add_patch(Rectangle((-sx, -sy), 2 * sx, 2 * sy, fill=False,
                               edgecolor=(0.45, 0.45, 0.45), lw=1.1, ls="--", zorder=2))

    # landmarks first, then scripted agents, then policy agents on top
    def sort_key(e):
        if e.name in policy_names:
            return 3
        return 2 if type(e).__name__ == "Agent" else 1

    for e in sorted(env.world.entities, key=sort_key):
        x, y = [float(v) for v in e.state.pos[0].tolist()]
        rot = float(e.state.rot[0])
        color = clamp_color(e.color)
        is_agent = type(e).__name__ == "Agent"
        is_policy = e.name in policy_names
        s = e.shape
        if is_policy:
            ec = "white" if name == "sampling" else "black"  # visible on heatmap
            fc, alpha, lw, ls, hatch, z = color, 1.0, 1.5, "-", None, 5
        elif is_agent:
            fc, alpha, ec, lw, ls, hatch, z = color, 0.95, (0.35, 0.1, 0.1), 1.2, "-", "///", 4
        elif getattr(e, "collide", True):
            fc, alpha, ec, lw, ls, hatch, z = color, 0.88, (0.25, 0.25, 0.25), 0.9, "-", None, 3
        else:
            fc, alpha, ec, lw, ls, hatch, z = color, 0.45, color, 1.3, "--", None, 3
        if hasattr(s, "radius"):
            ax.add_patch(Circle((x, y), float(s.radius), facecolor=fc, alpha=alpha,
                                edgecolor=ec, lw=lw, linestyle=ls, hatch=hatch, zorder=z))
            if name == "road_traffic":
                pass
        elif type(s).__name__ == "Line":
            pts = entity_corners(e)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color,
                    lw=3.0 if not is_agent else 2.0, alpha=max(alpha, 0.75),
                    solid_capstyle="round", zorder=z)
        else:  # Box
            ax.add_patch(Polygon(entity_corners(e), closed=True, facecolor=fc, alpha=alpha,
                                 edgecolor=ec, lw=lw, linestyle=ls, hatch=hatch, zorder=z))
            if name == "road_traffic" and is_policy:  # heading tick (bicycle model)
                ax.plot([x, x + 0.09 * math.cos(rot)], [y, y + 0.09 * math.sin(rot)],
                        color="white", lw=1.4, zorder=6)
        # labels for distinctive entities only
        lname = e.name.lower()
        if any(k in lname for k in ("goal", "ball", "package", "target", "food", "mass")) \
                and "joint" not in lname and "wall" not in lname \
                and not any(k in lname for k in ("goal top", "goal bottom", "goal back")):
            _right = x > xmin + 0.78 * view_w
            ax.annotate(e.name, (x, y), textcoords="offset points",
                        xytext=(-5, 5) if _right else (5, 5),
                        ha="right" if _right else "left",
                        fontsize=7, zorder=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.65, ec="none"))
        elif is_policy and hasattr(s, "radius") and float(s.radius) / view_w > 0.016:
            idx = policy_names.index(e.name)
            ax.text(x, y, str(idx), ha="center", va="center", fontsize=8,
                    color="white", weight="bold", zorder=7)

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=(0.88, 0.88, 0.88), lw=0.6, zorder=0)
    ax.tick_params(labelsize=8)
    ax.set_title(name, fontsize=16, weight="bold", pad=10)
    handles = [
        Line2D([], [], marker="o", ls="", mfc=(0.25, 0.25, 0.75), mec="black", ms=9,
               label=f"policy agent (n={len(policy_names)})"),
        Line2D([], [], marker="o", ls="", mfc=(0.75, 0.25, 0.25), mec=(0.25, 0.25, 0.25),
               ms=9, alpha=0.6, label="landmark"),
    ]
    n_scripted = len([a for a in env.world.agents if a.name not in policy_names])
    if n_scripted:
        handles.insert(1, Line2D([], [], marker="o", ls="", mfc=(0.6, 0.6, 0.6),
                                 mec=(0.35, 0.1, 0.1), ms=9,
                                 label=f"scripted agent (n={n_scripted})"))
    if sx is not None and sy is not None:
        handles.append(Line2D([], [], color=(0.45, 0.45, 0.45), ls="--", lw=1.1,
                              label="world bounds"))
    legend_loc = {"buzz_wire": "lower right", "discovery": "lower right",
                  "give_way": "upper center", "football": "lower right"}.get(name, "upper right")
    ax.legend(handles=handles, loc=legend_loc, fontsize=7.5, framealpha=0.92)
    fig.text(0.01, 0.005,
             "matplotlib schematic (not VMAS pyglet render) · seed 0, reset + 20 random steps",
             fontsize=7, color=(0.4, 0.4, 0.4))
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    path = os.path.join(OUT, f"{name}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)

    def ser_range(a):
        r = a.u_range
        if isinstance(r, (list, tuple)):
            return [float(x) if not hasattr(x, "item") else float(x) for x in r]
        return float(r)

    act_dims = [int(a.action_size) for a in env.agents]
    entry = {
        "name": name,
        "n_agents": len(policy_names),
        "agent_names": policy_names,
        "n_scripted_agents": n_scripted,
        "obs": {
            "type": "continuous (float32 tensor per agent)",
            "shape_per_agent": obs_shapes[0][1:] if obs_shapes else None,
            "example_shape_with_batch": obs_shapes[0] if obs_shapes else None,
            "shapes_all_agents_with_batch": obs_shapes,
        },
        "action": {
            "type": "continuous",
            "dim_per_agent": act_dims[0] if act_dims else None,
            "dims_all_agents": act_dims,
            "u_range_per_agent": [ser_range(a) for a in env.agents],
            "note": "continuous_actions=True (default); discrete available via continuous_actions=False",
            "discrete_action_nvec_per_agent": [list(a.discrete_action_nvec) for a in env.agents],
        },
        "description": DESCRIPTIONS[name],
        "image": f"{name}.png",
        "note": (f"ok — matplotlib schematic fallback (pyglet/libGLU unavailable headless), "
                 f"not the VMAS pyglet render; defaults, seed 0, reset + {steps} random steps"
                 f"{' (done flag raised during steps)' if done_any else ''}; "
                 f"bounds: {bounds_src}."
                 + (f" {extra_note}" if extra_note else "")),
        "_bounds": [round(v, 3) for v in bounds],
        "_size_bytes": os.path.getsize(path),
    }
    return entry


def main():
    entries = []
    for name in vmas.scenarios:
        try:
            e = render(name)
            print(f"OK {name}: {e['_size_bytes']} bytes, n_agents={e['n_agents']}, "
                  f"obs={e['obs']['example_shape_with_batch']}, act_dim={e['action']['dim_per_agent']}")
            entries.append(e)
        except Exception as ex:
            traceback.print_exc()
            print(f"FAIL {name}: {type(ex).__name__}: {ex}")
            entries.append({
                "name": name, "n_agents": None, "obs": None, "action": None,
                "description": DESCRIPTIONS.get(name, ""), "image": None,
                "note": f"FAILED: {type(ex).__name__}: {ex}",
            })
    with open(os.path.join(OUT, "scenarios.json"), "w") as f:
        json.dump(entries, f, indent=2)
    print(f"wrote {len(entries)} entries")


if __name__ == "__main__":
    main()
