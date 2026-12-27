"""Replay proxy plans with the original Menagerie collision geoms and exclusions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .robots17 import ROBOTS, SOURCES, vector
from .sets17 import DATA

STEP = .009


def native_model(name, layout, *, controller=False):
    path = SOURCES/ROBOTS[name][0]
    root = ET.parse(path).getroot()
    world = root.find("worldbody")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class", "").endswith("visual"):
                body.remove(geom)
    used = {node.get("mesh") for node in world.iter("geom") if node.get("mesh")}
    assets = root.find("asset")
    for mesh in assets.findall("mesh"):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    root.find("compiler").set("meshdir", (path.parent/"assets").resolve().as_posix())
    ET.SubElement(world, "geom", type="plane", size="0 0 .05", name="floor")
    for i, obj in enumerate(layout["obstacles"]):
        body = ET.SubElement(world, "body", name=f"obstacle{i}", mocap="true", pos=vector(obj["center"]))
        ET.SubElement(body, "geom", type=obj["kind"], size=vector(obj["size"]))
    if controller:
        # Supply the Arm interface without changing collision pairs. The
        # existing obstacles are independent of the legacy parked-ball body.
        ET.SubElement(world, "body", name="goal", mocap="true", pos=vector(layout["goal"]))
        ET.SubElement(world, "body", name="obstacle", mocap="true", pos="0 0 -3")
        world.find(".//site[@name='attachment_site']").set("name", "tcp")
        for joint in world.iter("joint"):
            if name == "ur5e" and joint.get("class") != "size3_limited":
                joint.set("range", vector([-math.pi, math.pi]))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if controller:
        model.opt.timestep = .01  # Arm checks at <= 0.9 degrees per sample.
    return model


def replay(model, layout, result):
    d = mj.MjData(model)

    def contact(stage, command=None):
        pair = d.contact[0].geom
        return dict(status=stage, command=command, angles=np.rad2deg(d.qpos).tolist(),
                    bodies=[model.body(model.geom_bodyid[g]).name for g in pair])

    def place(q):
        d.qpos[:] = np.deg2rad(q)
        mj.mj_fwdPosition(model, d)

    target = result["target"]
    place(layout["angles"])
    if d.ncon:
        return contact("start")
    place(target)
    if d.ncon:
        return contact("end")
    q = list(layout["angles"])
    place(q)
    for i, (joint, angle) in enumerate(result["path"], 1):
        j = joint-1
        delta = angle-q[j]
        count = math.ceil(abs(delta)/STEP)
        for k in range(1, count+1):
            d.qpos[j] = math.radians(angle if k == count else q[j]+delta*k/count)
            mj.mj_fwdPosition(model, d)
            if d.ncon:
                return contact("sweep", i)
        q[j] = angle
    error = np.linalg.norm(d.site("attachment_site").xpos-layout["goal"])*1000
    if not np.allclose(q, target, rtol=0., atol=1e-8) or error > 1.:
        raise ValueError("Native endpoint mismatch")
    return dict(status="pass", error_mm=float(error))


def audit(pair):
    item, row = pair
    if any(item[k] != row[k] for k in ("seed", "robot", "group")):
        raise ValueError("Mismatched input and result logs")
    layout = item["scene"]
    model = native_model(item["robot"], layout)
    outcomes = {k: replay(model, layout, r) for k, r in row["results"].items()
                if r["status"] == "verified"}
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=outcomes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"dev.jsonl")
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    meta = json.loads((args.trial/"metrics.json").read_text(encoding="utf8"))
    if meta["sha256"] != fingerprint(args.input):
        p.error("Scene set differs from trial")
    log = args.trial/"episodes.jsonl"
    pairs = [(x, y) for x, y in zip(records(args.input), records(log), strict=True)
             if x["robot"] in ROBOTS]
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(audit, pairs))
    freeze(args.output/"replay.jsonl", rows)
    counts = {name: {k: dict(Counter(r["results"][k]["status"] for r in rows
                                     if r["robot"] == name and k in r["results"]))
                     for k in ("dfs", "rrt", "warm")} for name in ROBOTS}
    print(counts)
    write_json(args.output/"native.json", dict(step_deg=STEP, log_sha256=fingerprint(log),
                                               counts=counts))


if __name__ == "__main__":
    main()
