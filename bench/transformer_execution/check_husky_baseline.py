"""Check the eight-decision 86 Field baseline and summarize sampled footprint clearance."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from husky_transformer_bridge.grass_mask import pavement_shapes


def measure_trajectory(poses, sdf):
    x, y, yaw = np.asarray(poses).T
    c, s = np.cos(yaw), np.sin(yaw)
    overhang = np.zeros(len(x))
    shapes = pavement_shapes(sdf)
    # Same 0.99 x 0.698 m rectangle as nav2_field86.yaml. Sample including the edges.
    for u in np.linspace(-.495, .495, 21):
        for v in np.linspace(-.349, .349, 15):
            px, py = x + c*u - s*v, y + s*u + c*v
            distance = np.full(len(x), np.inf)
            for kind, cx, cy, angle, a, b in shapes:
                dx, dy = px-cx, py-cy
                if kind == 'disc':
                    gap = np.maximum(0, np.hypot(dx, dy)-a)
                else:
                    ca, sa = np.cos(angle), np.sin(angle)
                    gap = np.hypot(np.maximum(0, abs(ca*dx+sa*dy)-a),
                                   np.maximum(0, abs(-sa*dx+ca*dy)-b))
                distance = np.minimum(distance, gap)
            overhang = np.maximum(overhang, distance)

    world = ET.fromstring(sdf)
    clearances = {}
    for name in ('pot_point_2', 'pot_point_3'):
        model = world.find(f"./world/model[@name='{name}']")
        cx, cy = map(float, model.findtext('pose').split()[:2])
        radius = float(model.findtext('./link/collision/geometry/cylinder/radius'))
        dx, dy = cx-x, cy-y
        distance = np.hypot(np.maximum(0, abs(c*dx+s*dy)-.495),
                            np.maximum(0, abs(-s*dx+c*dy)-.349))
        clearances[name] = round(float(distance.min()-radius), 4)
    return float(overhang.max()), clearances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    samples = [row for row in rows if row['kind'] == 'trajectory']
    poses = [row['truth'] for row in samples]
    if not poses:
        parser.exit(1, 'No sampled trajectory found.\n')
    world = Path(__file__).resolve().parents[2] / 'src/husky_bringup/worlds/rpi_86_field.sdf'
    if not np.isfinite(poses).all():
        parser.exit(1, 'Nonfinite Gazebo pose in trace.\n')
    gaps = np.diff([r['sim_s'] for r in samples])
    overhang, clearances = measure_trajectory(poses, world.read_text())
    macros = [r for r in rows if r.get('status') == 'completed']
    steps = [r for r in rows if r.get('status') == 'primitive_completed']
    # The driver sends an explicit stop in finally after logging run_complete.
    end = next((i for i, row in enumerate(rows) if row['kind'] == 'run_complete'), len(rows))
    route_ok = (end < len(rows)
                and [m['action'] for m in macros] == [0]*4 + [1]*4
                and all(m['primitive_steps'] == 5 for m in macros)
                and [p['primitive']['episode_step'] for p in steps] == list(range(1, 41))
                and macros[3]['end_cell'] == [1, 1] and macros[-1]['end_cell'] == [15, 1]
                and not any(r.get('status') == 'failed' for r in rows[:end]))
    print(json.dumps(dict(route_complete=route_ok, macros=len(macros), primitives=len(steps),
                          trajectory_samples=len(poses),
                          max_sample_interval_s=round(float(max(gaps)), 3) if len(gaps) else None,
                          max_pavement_overhang_m=round(overhang, 4),
                          min_planter_clearance_m=clearances), indent=2))
    if (not route_ok or len(gaps) == 0 or np.any(gaps <= 0)
            or min(clearances.values()) <= 0 or overhang > 0):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
