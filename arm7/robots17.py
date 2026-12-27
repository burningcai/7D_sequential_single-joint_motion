"""Serial capsule proxies derived from pinned MuJoCo Menagerie kinematics."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .controller import MODEL
from .scene import Scene, make_arm

SOURCES = Path(__file__).with_name("models17")
# XML path, capsule radii in metres. No mesh collision fidelity is implied.
ROBOTS = {
    "panda": ("franka_emika_panda/panda_nohand.xml", (.052, .048, .045, .043, .039, .034, .032)),
    "iiwa": ("kuka_iiwa_14/iiwa14.xml", (.055, .052, .048, .045, .041, .036, .032)),
    "ur5e": ("universal_robots_ur5e/ur5e.xml", (.05, .047, .043, .04, .035, .031)),
}
NAMES = ("generic", *ROBOTS)


def reference(name):
    """Keep the source frames, joints, inertias, home pose and attachment site."""
    root = ET.parse(SOURCES/ROBOTS[name][0]).getroot()
    for node in list(root):
        if node.tag not in ("compiler", "default", "worldbody", "keyframe"):
            root.remove(node)
    for parent in root.iter():
        for child in list(parent):
            if child.tag in ("geom", "camera", "light", "material"):
                parent.remove(child)
            if child.tag == "key":
                child.attrib.pop("ctrl", None)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def vector(v):
    return " ".join(str(float(x)) for x in v)


def robot_scene(name):
    if name == "generic":
        return Scene(make_arm())
    source = reference(name)
    data = mj.MjData(source)
    # Express every screw axis in the world frame at zero, even if zero is
    # outside a limit. This is a frame calculation, never an executable pose.
    data.qpos[:] = 0.
    mj.mj_forward(source, data)
    tip = data.site("attachment_site")
    points = np.vstack((data.xanchor, tip.xpos))
    if name == "panda":
        # Slide capsule junctions along hinge lines to separate coincident
        # origins. Rotation about the line and hence FK are unchanged.
        points[[0, 2, 4]] -= np.array([.20, .15, .18])[:, None]*data.xaxis[[0, 2, 4]]
    limits = source.jnt_range
    if name == "ur5e":
        limits = np.clip(limits, -np.pi, np.pi)
    tree = ET.parse(MODEL)
    tree.getroot().set("model", name+" capsule proxy")
    tree.find("compiler").set("angle", "radian")
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='link1']"))
    parent, origin = world, np.zeros(3)
    for i, radius in enumerate(ROBOTS[name][1]):
        n = str(i+1)
        parent = ET.SubElement(parent, "body", name="link"+n, pos=vector(points[i]-origin))
        ET.SubElement(parent, "joint", name="j"+n, axis=vector(data.xaxis[i]), range=vector(limits[i]))
        origin = points[i]
        ET.SubElement(parent, "geom", name="g"+n, size=str(radius),
                      fromto="0 0 0 "+vector(points[i+1]-origin))
        ET.SubElement(parent, "geom", {"class": "cover", "size": str(radius+.003)})
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, tip.xmat)
    ET.SubElement(parent, "site", name="tcp", pos=vector(tip.xpos-origin), quat=vector(quat),
                  size=".023", rgba="1 .68 .08 1")
    return Scene(make_arm(tree=tree, home=np.rad2deg(source.key("home").qpos)))


def audit_fk(name, count=100):
    source = reference(name)
    proxy = robot_scene(name).arm.model
    a, b = mj.MjData(source), mj.MjData(proxy)
    rng = np.random.default_rng(1700)
    worst = np.zeros(2)
    for q in rng.uniform(*proxy.jnt_range.T, size=(count, proxy.nq)):
        a.qpos[:] = b.qpos[:] = q
        mj.mj_forward(source, a)
        mj.mj_forward(proxy, b)
        u, v = a.site("attachment_site"), b.site("tcp")
        worst = np.maximum(worst, [np.linalg.norm(u.xpos-v.xpos), np.linalg.norm(u.xmat-v.xmat)])
    if not np.all(worst < 1e-10):
        raise ValueError(f"{name} FK mismatch {worst}")
    return dict(samples=count, max_position_m=float(worst[0]), max_rotation_fro=float(worst[1]))
