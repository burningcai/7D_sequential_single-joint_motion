"""Offline measurements along a replay. Nothing here selects or filters actions."""
from itertools import groupby

import mujoco as mj
import numpy as np


class ClearancePlot:
    def __init__(self, env):
        self.env = env
        self.samples = []
        self.record(0)

    def record(self, joint):
        arm = self.env.arm
        scene = self.env.scene
        gaps = [[mj.mj_geomDistance(arm.model, arm.data, link, obj, 10., None)
                 for obj in scene.active] for link in scene.links]
        self.samples.append((arm.data.time, self.env.steps, joint, gaps))

    def save(self, path, result):
        """Show all executed samples, including the initial pose and excluding rejected poses."""
        times, steps, joints, gaps = zip(*self.samples)
        cm = 100. * np.array(gaps)
        frame, link, obj = np.unravel_index(cm.argmin(), cm.shape)
        closest = cm[frame, link, obj]
        label = ("到达" if result["success"] else "碰撞停止" if result["collision"] else
                 "无可执行动作" if result["blocked"] else "超时")
        x0, width, stride = 102, 810, 40
        dx = width / len(times)
        colors = ["#b6383c", "#e98238", "#f7c961", "#87c7b2", "#388d87", "#19465b"]
        labels = ["&lt; 1", "1–2.5", "2.5–5", "5–10", "10–20", "≥ 20"]
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 490" '
               'width="1040" height="490" font-family="Segoe UI,Microsoft YaHei,sans-serif" '
               'font-size="14" fill="#203449">',
               '<rect width="1040" height="490" fill="#f8fafc"/>',
               '<text x="32" y="39" font-size="22" font-weight="bold">连杆与最近障碍物的表面间距</text>',
               f'<text x="32" y="69">最小采样间距 {closest:.2f} cm　·　连杆 {link+1} 与障碍物 '
               f'{obj+1}　·　{times[frame]:.2f} s　·　{label}</text>',
               '<text x="35" y="110">运动轴</text><text x="940" y="110">最小值</text>']
        for i, (color, name) in enumerate(zip(colors, labels)):
            x = 532 + i * 80
            svg.append(f'<rect x="{x}" y="30" width="68" height="10" fill="{color}"/>'
                       f'<text x="{x+34}" y="60" text-anchor="middle">{name}</text>')
        svg.append('<text x="495" y="40">cm</text>')
        start = 1
        for _, run in groupby(range(1, len(times)), key=steps.__getitem__):
            length = len(list(run))
            x = x0 + dx * start
            svg.append(f'<path d="M{x:.2f} 92v25" stroke="#90a7b9"/>')
            if dx * length > 22:
                svg.append(f'<text x="{x + dx*length/2:.2f}" y="110" text-anchor="middle">'
                           f'J{joints[start]}</text>')
            start += length
        nearest = cm.min(axis=2)
        bands = np.digitize(nearest, [1, 2.5, 5, 10, 20])
        for j in range(7):
            y = 121 + stride * j
            svg.append(f'<text x="35" y="{y+23}">连杆 {j+1}</text>'
                       f'<text x="940" y="{y+23}">{nearest[:, j].min():.2f} cm</text>')
            start = 0
            for band, run in groupby(bands[:, j]):
                length = len(list(run))
                svg.append(f'<rect x="{x0+start*dx:.2f}" y="{y}" width="{length*dx+.1:.2f}" '
                           f'height="36" fill="{colors[band]}"/>')
                start += length
        x = x0 + (frame + .5) * dx
        y = 139 + stride * link
        svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="7" fill="none" stroke="white" stroke-width="3"/>')
        for i in np.unique(np.linspace(0, len(times)-1, 6, dtype=int)):
            svg.append(f'<text x="{x0+(i+.5)*dx:.2f}" y="424" text-anchor="middle">{times[i]:.2f} s</text>')
        svg.append('<text x="32" y="466">从左到右为仿真时间。白圈标出最小间距，仅统计初始姿态和实际执行的无碰撞采样点。</text></svg>')
        path.write_text("\n".join(svg), encoding="utf-8")
        return dict(gap_cm=float(closest), link=int(link+1), obstacle=int(obj+1),
                    time_s=times[frame])
