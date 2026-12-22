"""3D view of the same building. It only draws: positions, smoke and effects come from the 2D Scene."""

import math
import random

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import (
    QColor,
    QFont,
    QImage,
    QMatrix4x4,
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVersionProfile,
    QPainter,
    QPainterPath,
    QPen,
    QSurfaceFormat,
    QVector3D,
)
from PyQt5.QtWidgets import QOpenGLWidget

from Environment.building import FIRE_CELLS, HYDRANT, MAP, ROOMS, STATIONS, H, W
from Environment.observations import BURNING, CLEAR
from GUI.scene import ROBOT_COLORS, C

FLOAT, TRIANGLES, DEPTH_TEST, BLEND, TEXTURE_2D, TEXTURE0 = 0x1406, 4, 0x0B71, 0x0BE2, 0x0DE1, 0x84C0
SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA, COLOR_AND_DEPTH, MULTISAMPLE = 0x0302, 1, 0x0303, 0x4100, 0x809D
WALL, LIGHTS, SHADOW = 0.78, 6, 2048
GLOW, WOOD, TILE, CONCRETE = 1, 2, 3, 4  # material numbers used by the shader
CLOTHES = ["#3d8f6f", "#8a5bb5", "#b5793c", "#3f78b8", "#b24d6c"]

VERTEX = """
#version 120
attribute vec3 pos; attribute vec3 normal; attribute vec4 color;
uniform mat4 model, camera, sun;
varying vec3 p, n; varying vec4 c, s;
void main() {
    vec4 w = model * vec4(pos, 1.0);
    p = w.xyz; n = mat3(model) * normal; c = color; s = sun * w;
    gl_Position = camera * w;
}"""

FRAGMENT = """
#version 120
varying vec3 p, n; varying vec4 c, s;
uniform vec3 eye, sunDir, lightPos[6], lightColor[6];
uniform sampler2D shadowMap, smoke;
uniform float wet, smokeAmount;
float hash(vec2 v) { return fract(sin(dot(v, vec2(12.99, 78.23))) * 43758.5); }
float depth(vec2 uv) { return dot(texture2D(shadowMap, uv), vec4(1.0, 1.0/255.0, 1.0/65025.0, 0.0)); }
void main() {
    vec3 N = normalize(n), base = c.rgb, V = normalize(eye - p);
    float shine = 0.12;
    if (c.a > 3.5) base *= 0.94 + 0.1 * hash(floor(p.xz * 24.0) + floor(p.y * 24.0));
    else if (c.a > 2.5) {
        vec2 g = fract(p.xz * 2.0);
        float line = step(0.03, g.x) * step(0.03, g.y);
        base *= mix(0.62, 0.94 + 0.1 * hash(floor(p.xz * 2.0)), line);
        shine = 0.25 + wet;
    } else if (c.a > 1.5) {
        float row = floor(p.z * 5.0), x = p.x + 0.7 * hash(vec2(row, 3.0));
        float gap = step(0.05, fract(p.z * 5.0)) * step(0.015, fract(x * 0.8));
        base *= mix(0.5, 0.82 + 0.3 * hash(vec2(row, floor(x * 0.8))), gap);
        base *= 0.96 + 0.08 * hash(vec2(floor(p.x * 9.0), floor(p.z * 70.0)));
        shine = 0.2;
    }
    vec3 m = s.xyz / s.w * 0.5 + 0.5;
    float lit = 0.0;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
        lit += step(m.z - 0.0035, depth(m.xy + vec2(i, j) / 2048.0)) / 9.0;
    float d = max(dot(N, sunDir), 0.0) * lit;
    vec3 light = vec3(0.30, 0.33, 0.39) * (0.75 + 0.25 * N.y) + vec3(0.78, 0.74, 0.66) * d;
    float spec = pow(max(dot(N, normalize(sunDir + V)), 0.0), 50.0) * lit;
    for (int i = 0; i < 6; i++) {
        vec3 L = lightPos[i] - p;
        float r2 = dot(L, L);
        L = normalize(L);
        light += lightColor[i] * (0.25 + 0.75 * max(dot(N, L), 0.0)) / (1.0 + 1.6 * r2);
        spec += lightColor[i].r * 0.5 * pow(max(dot(N, normalize(L + V)), 0.0), 40.0) / (1.0 + r2);
    }
    vec3 result = c.a > 0.5 && c.a < 1.5 ? base * 1.25 : base * light + shine * spec;
    float dark = texture2D(smoke, p.xz / vec2(15.0, 11.0)).r * smokeAmount;
    result = mix(result, result * 0.40 + vec3(0.03, 0.04, 0.055), dark);
    result = 1.35 * result * (1.0 + result / 5.0) / (1.0 + 0.6 * result);   // soft highlights
    gl_FragColor = vec4(result, 1.0);
}"""

DEPTH_FRAGMENT = """
#version 120
void main() {
    vec4 v = fract(gl_FragCoord.z * vec4(1.0, 255.0, 65025.0, 0.0));
    gl_FragColor = vec4(v.xy - v.yz / 255.0, v.z, 1.0);
}"""

PUFF_VERTEX = """
#version 120
attribute vec3 pos; attribute vec3 normal; attribute vec4 color;
uniform mat4 camera; varying vec2 uv; varying vec4 c;
void main() { uv = normal.xy; c = color; gl_Position = camera * vec4(pos, 1.0); }"""

PUFF_FRAGMENT = """
#version 120
varying vec2 uv; varying vec4 c;
void main() { float a = max(0.0, 1.0 - dot(uv, uv)); gl_FragColor = vec4(c.rgb, c.a * a * a); }"""


# ---------- shapes: rows of position(3), normal(3), color(3), material(1) ----------
def rgb(color):
    return QColor(color).getRgbF()[:3]


def finish(points, normals, color, material):
    n = len(points)
    return np.hstack([points, normals, np.tile([*rgb(color), material], (n, 1))]).astype(np.float32)


def box(x, y, z, sx, sy, sz, color, material=0):
    """Box with its center at (x, z) and its bottom at y."""
    points, normals = [], []
    for axis in range(3):
        for side in (-1, 1):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                q, nor = [0, 0, 0], [0, 0, 0]
                q[axis], q[a], q[b], nor[axis] = side, u, v, side
                points.append([x + q[0] * sx / 2, y + sy / 2 + q[1] * sy / 2, z + q[2] * sz / 2])
                normals.append(nor)
    return finish(np.array(points), np.array(normals), color, material)


def lathe(x, y, z, profile, color, material=0, n=18):
    """Round shape: profile is a list of (radius, height) from bottom to top."""
    points, normals = [], []
    for (r0, h0), (r1, h1) in zip(profile, profile[1:]):
        slope = np.array([h1 - h0, r0 - r1]) / (math.hypot(h1 - h0, r0 - r1) or 1)
        for k in range(n):
            a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            for r, h, t in ((r0, h0, a), (r1, h1, a), (r1, h1, b), (r0, h0, a), (r1, h1, b), (r0, h0, b)):
                points.append([x + r * math.cos(t), y + h, z + r * math.sin(t)])
                normals.append([slope[0] * math.cos(t), slope[1], slope[0] * math.sin(t)])
    return finish(np.array(points), np.array(normals), color, material)


def ball(x, y, z, r, color, material=0):
    arc = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
    return lathe(x, y, z, arc, color, material, 14)


def wheel():
    """Black tire with a yellow hub, like the real car. The axle is along z."""
    tire = lathe(
        0, 0, 0, [(0, -0.05), (0.12, -0.05), (0.135, -0.03), (0.135, 0.03), (0.12, 0.05), (0, 0.05)], "#1b1d20"
    )
    hub = lathe(0, 0, 0, [(0, -0.058), (0.075, -0.058), (0.075, 0.058), (0, 0.058)], "#f4c430", 0, 6)
    both = np.vstack([tire, hub])
    return both[:, [0, 2, 1, 3, 5, 4, 6, 7, 8, 9]]


def robot(color):
    return np.vstack(
        [
            box(0, 0.10, 0, 0.66, 0.08, 0.38, "#2b3036"),
            box(-0.02, 0.18, 0, 0.60, 0.13, 0.36, color),
            box(0.22, 0.31, 0, 0.14, 0.03, 0.30, "#23282e"),
            box(0.32, 0.13, 0, 0.04, 0.07, 0.40, "#d9dee3"),
            box(-0.16, 0.31, 0, 0.26, 0.02, 0.28, "#20262c"),
            lathe(0.12, 0.31, 0, [(0.08, 0), (0.08, 0.05), (0.05, 0.09), (0, 0.09)], "#dfe5ea"),
            box(0.25, 0.37, 0, 0.26, 0.05, 0.05, "#eef2f5"),
            box(0.38, 0.36, 0, 0.03, 0.07, 0.07, "#c23b22"),
            ball(0.33, 0.24, -0.13, 0.035, "#fff6cf", GLOW),
            ball(0.33, 0.24, 0.13, 0.035, "#fff6cf", GLOW),
        ]
    )


def person(color):
    return np.vstack(
        [
            lathe(0, 0, -0.055, [(0.05, 0), (0.045, 0.22)], "#2c3542"),
            lathe(0, 0, 0.055, [(0.05, 0), (0.045, 0.22)], "#2c3542"),
            lathe(0, 0.2, 0, [(0.10, 0), (0.13, 0.2), (0.10, 0.29), (0, 0.31)], color),
            ball(0, 0.58, 0, 0.085, "#f0c7a0"),
            lathe(0, 0.60, 0, [(0.09, 0), (0.075, 0.06), (0, 0.09)], "#3a2a20"),
            lathe(0.02, 0.24, -0.15, [(0.03, 0), (0.04, 0.2), (0, 0.22)], color),
            lathe(0.02, 0.24, 0.15, [(0.03, 0), (0.04, 0.2), (0, 0.22)], color),
        ]
    )


def furniture(x, z):
    kind = (int(x) + int(z)) % 3
    if kind == 0:  # plant
        rnd = random.Random(int(x) * 11 + int(z))
        leaves = [
            ball(
                x + rnd.gauss(0, 0.12),
                0.42 + rnd.random() * 0.28,
                z + rnd.gauss(0, 0.12),
                0.13,
                rnd.choice(["#3f9b57", "#2f7d45", "#58b870"]),
            )
            for _ in range(12)
        ]
        return [lathe(x, 0, z, [(0.15, 0), (0.21, 0.3), (0.17, 0.3), (0, 0.27)], "#a5603a"), *leaves]
    if kind == 1:  # desk with a laptop
        legs = [box(x + a, 0, z + b, 0.05, 0.36, 0.05, "#4a3020") for a in (-0.36, 0.36) for b in (-0.24, 0.24)]
        return [
            box(x, 0.36, z, 0.84, 0.05, 0.6, "#8a5a38"),
            *legs,
            box(x, 0.41, z + 0.05, 0.3, 0.02, 0.2, "#b9c1c8"),
            box(x, 0.43, z - 0.07, 0.3, 0.2, 0.02, "#222b33"),
            box(x, 0.45, z - 0.057, 0.26, 0.16, 0.01, "#7fc4f4", GLOW),
        ]
    return [
        box(x, 0.06, z + 0.04, 0.86, 0.18, 0.55, "#41698f"),
        box(x, 0.06, z - 0.26, 0.86, 0.46, 0.16, "#35587b"),
        box(x - 0.38, 0.06, z, 0.12, 0.32, 0.62, "#35587b"),
        box(x + 0.38, 0.06, z, 0.12, 0.32, 0.62, "#35587b"),
    ]


def building(stations):
    parts = [box(W / 2, -0.32, H / 2, W + 1.2, 0.3, H + 1.2, "#2a323b", CONCRETE)]
    for y in range(H):
        for x in range(W):
            cx, cz = x + 0.5, y + 0.5
            if MAP[y][x] == "#":
                parts += [
                    box(cx, 0, cz, 1, WALL, 1, "#dfe3e6"),
                    box(cx, WALL, cz, 1, 0.04, 1, "#8793a0"),
                    box(cx, 0, cz, 1.03, 0.07, 1.03, "#5a4636"),
                ]
                continue
            corridor, garage = 4 <= y <= 7, x <= 5 and y >= 8
            color, material = ("#b4bec8", TILE) if corridor else ("#7d8791", CONCRETE) if garage else ("#a9784f", WOOD)
            parts.append(box(cx, -0.04, cz, 1, 0.04, 1, color, material))
            if MAP[y][x] == "o":
                parts += furniture(cx, cz)
    for x, y in stations:
        for a, b, sx, sz in ((0, -0.43, 0.9, 0.05), (0, 0.43, 0.9, 0.05), (-0.43, 0, 0.05, 0.9), (0.43, 0, 0.05, 0.9)):
            parts.append(box(x + 0.5 + a, 0, y + 0.5 + b, sx, 0.012, sz, "#f2c230", GLOW))
    x, z = HYDRANT[0] + 0.5, HYDRANT[1] + 0.5  # the robot drives onto the blue plate
    parts += [
        box(x, 0, z, 0.84, 0.012, 0.84, "#1f7fd0", GLOW),
        lathe(x + 0.3, 0, z - 0.3, [(0.1, 0), (0.1, 0.34), (0.12, 0.36), (0.08, 0.46), (0, 0.5)], "#2f9bf0"),
    ]
    return np.vstack(parts)


def debris():
    rnd, parts = random.Random(4), []
    for _ in range(26):
        s = rnd.uniform(0.1, 0.26)
        parts.append(
            box(
                rnd.gauss(0, 0.2),
                rnd.uniform(0, 0.22),
                rnd.gauss(0, 0.2),
                s,
                s * 0.7,
                s * 1.2,
                rnd.choice(["#6d645c", "#857a70", "#574f49", "#9a8f84"]),
                CONCRETE,
            )
        )
    parts.append(box(0, 0.42, 0.1, 0.95, 0.1, 0.05, "#ffb52e", GLOW))
    return np.vstack(parts)


class Scene3D(QOpenGLWidget):
    def __init__(self, scene):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.scene, self.follow, self.meshes = scene, False, {}
        self.setToolTip("Drag: turn the camera.  Wheel: zoom.  Double click: reset.")
        self.reset_camera()
        self.chase = None
        rnd = np.random.default_rng(1)
        self.seeds = rnd.random((70, 4))  # one row per flame particle

    def reset_camera(self):
        self.turn, self.tilt, self.zoom = 0.0, 62.0, 1.0

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        move, self.last = e.pos() - self.last, e.pos()
        self.turn -= move.x() * 0.35
        self.tilt = min(88.0, max(18.0, self.tilt + move.y() * 0.3))

    def mouseDoubleClickEvent(self, _):
        self.reset_camera()

    def wheelEvent(self, e):
        self.zoom = min(1.6, max(0.3, self.zoom * 0.999 ** e.angleDelta().y()))

    # ---------- setup ----------
    def initializeGL(self):
        profile = QOpenGLVersionProfile()
        profile.setVersion(2, 0)
        self.gl = self.context().versionFunctions(profile)
        self.gl.initializeOpenGLFunctions()
        self.main = self.program(VERTEX, FRAGMENT)
        self.depth = self.program(VERTEX, DEPTH_FRAGMENT)
        self.puffs = self.program(PUFF_VERTEX, PUFF_FRAGMENT)
        self.shadow = QOpenGLFramebufferObject(
            QSize(SHADOW, SHADOW), QOpenGLFramebufferObject.CombinedDepthStencil, TEXTURE_2D, 0x8058
        )
        self.meshes = {
            name: self.mesh(data)
            for name, data in {
                1: building(STATIONS[:1]),
                2: building(STATIONS),
                "wheel": wheel(),
                "debris": debris(),
                "water": box(0, 0, 0, 1, 1, 1, "#46b4ff", GLOW),
                "beacon": ball(-0.02, 0.37, -0.13, 0.04, "#3f9dff", GLOW),
                "burnt": lathe(0, 0.004, 0, [(0.3, 0), (0, 0.004)], "#2e241d"),
                **{f"robot{i}": robot(c) for i, c in enumerate(ROBOT_COLORS)},
                **{f"person{i}": person(c) for i, c in enumerate(CLOTHES)},
            }.items()
        }
        self.puff_buffer = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.puff_buffer.create()
        self.sun_dir = QVector3D(-0.45, 1.0, 0.38).normalized()
        self.sun = QMatrix4x4()
        self.sun.ortho(-10, 10, -10, 10, 1, 40)
        middle = QVector3D(W / 2, 0, H / 2)
        self.sun.lookAt(middle + self.sun_dir * 20, middle, QVector3D(0, 0, -1))

    @staticmethod
    def program(vertex, fragment):
        p = QOpenGLShaderProgram()
        p.addShaderFromSourceCode(QOpenGLShader.Vertex, vertex)
        p.addShaderFromSourceCode(QOpenGLShader.Fragment, fragment)
        for k, name in enumerate(("pos", "normal", "color")):
            p.bindAttributeLocation(name, k)
        if not p.link():
            raise RuntimeError(p.log())
        return p

    @staticmethod
    def mesh(data):
        b = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        b.create()
        b.bind()
        raw = data.tobytes()
        b.allocate(raw, len(raw))
        b.release()
        return b, len(data)

    def draw(self, program, buffer, count):
        buffer.bind()
        for k, (offset, size) in enumerate(((0, 3), (12, 3), (24, 4))):
            program.enableAttributeArray(k)
            program.setAttributeBuffer(k, FLOAT, offset, size, 40)
        self.gl.glDrawArrays(TRIANGLES, 0, count)
        buffer.release()

    # ---------- what is in the building now ----------
    def objects(self):
        s, env = self.scene, self.scene.env
        yield len(env.pos), QMatrix4x4()
        for d in env.debris:
            yield "debris", self.at(d[0] + 0.5, d[1] + 0.5)
        for room in s.burnt - env.fires:
            yield "burnt", self.at(FIRE_CELLS[room][0] + 0.5, FIRE_CELLS[room][1] + 0.5)
        for k, (x, y) in enumerate(s.people_xy):
            m = self.at(x / C, y / C, abs(math.sin(s.time * 7 + k)) * 0.025)
            m.rotate(-math.degrees(s.time * 0.3 + k * 2), 0, 1, 0)
            yield f"person{k % 5}", m
        for i, (x, y) in enumerate(s.robot_xy):
            m = self.at(x / C, y / C)
            m.rotate(-s.angle[i], 0, 1, 0)
            yield f"robot{i}", m
            if int(s.time * 5) % 2:
                yield "beacon", m
            for wx in (-0.2, 0.2):
                for wz in (-0.24, 0.24):
                    w = QMatrix4x4(m)
                    w.translate(wx, 0.135, wz)
                    w.rotate(-s.wheel / C / 0.135 * 57.3, 0, 0, 1)
                    yield "wheel", w
            if env.water[i]:
                tank = QMatrix4x4(m)
                tank.translate(-0.16, 0.33, 0)
                tank.scale(0.22, 0.075 * env.water[i], 0.24)
                yield "water", tank

    @staticmethod
    def at(x, z, y=0.0):
        m = QMatrix4x4()
        m.translate(x, y, z)
        return m

    def camera(self):
        """Return the view matrix and the position of the eye."""
        s, m = self.scene, QMatrix4x4()
        m.perspective(42, self.width() / max(1, self.height()), 0.1, 80)
        if self.follow and s.robot_xy:
            x, y = s.robot_xy[0][0] / C, s.robot_xy[0][1] / C
            a = math.radians(s.angle[0])
            goal = np.array([x, y, math.cos(a), math.sin(a)])
            if self.chase is None or np.abs(self.chase[:2] - goal[:2]).max() > 3:
                self.chase = goal
            self.chase = self.chase + (goal - self.chase) * [0.25, 0.25, 0.05, 0.05]
            x, z, dx, dz = (float(v) for v in self.chase)
            eye, target = QVector3D(x - 2.1 * dx, 2.6, z - 2.1 * dz + 0.3), QVector3D(x + 1.1 * dx, 0.1, z + 1.1 * dz)
        else:
            t, u = math.radians(self.tilt), math.radians(self.turn)
            target = QVector3D(W / 2, 0, H / 2 + 0.2)
            distance = self.zoom * max(15.5, 23.5 * self.height() / max(1, self.width()))
            eye = target + QVector3D(math.sin(u) * math.cos(t), math.sin(t), math.cos(u) * math.cos(t)) * distance
        m.lookAt(eye, target, QVector3D(0, 1, 0))
        return m, eye

    def lights(self):
        s, env = self.scene, self.scene.env
        found = [
            (
                QVector3D(FIRE_CELLS[r][0] + 0.5, 0.55, FIRE_CELLS[r][1] + 0.5),
                QVector3D(2.4, 1.05, 0.3) * (1 + 0.18 * math.sin(s.time * 13 + r) + 0.1 * math.sin(s.time * 29 + r)),
            )
            for r in env.fires
        ]
        for i, (x, y) in enumerate(s.robot_xy):
            a = math.radians(s.angle[i])
            found.append(
                (QVector3D(x / C + 0.9 * math.cos(a), 0.35, y / C + 0.9 * math.sin(a)), QVector3D(0.9, 0.85, 0.65))
            )
        found += [(QVector3D(0, -50, 0), QVector3D(0, 0, 0))] * LIGHTS
        return found[:LIGHTS]

    # ---------- every frame ----------
    def paintGL(self):
        s, gl = self.scene, self.gl
        if not s.env:
            return
        things = list(self.objects())
        view, eye = self.camera()
        ratio = self.devicePixelRatioF()
        gl.glEnable(DEPTH_TEST)
        gl.glDisable(BLEND)

        self.shadow.bind()  # 1. the building as the sun sees it
        gl.glViewport(0, 0, SHADOW, SHADOW)
        gl.glClearColor(1, 1, 1, 1)
        gl.glClear(COLOR_AND_DEPTH)
        self.depth.bind()
        self.depth.setUniformValue("camera", self.sun)
        for name, model in things:
            self.depth.setUniformValue("model", model)
            self.draw(self.depth, *self.meshes[name])
        self.depth.release()
        self.shadow.release()

        gl.glViewport(0, 0, int(self.width() * ratio), int(self.height() * ratio))
        gl.glEnable(MULTISAMPLE)
        gl.glClearColor(0.05, 0.07, 0.095, 1)
        gl.glClear(COLOR_AND_DEPTH)
        img = QImage(W, H, QImage.Format_RGBA8888)
        for k, v in enumerate(s.fog):
            img.setPixelColor(k % W, k // W, QColor(int(255 * v), 0, 0))
        smoke = QOpenGLTexture(img, QOpenGLTexture.DontGenerateMipMaps)
        smoke.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
        smoke.setWrapMode(QOpenGLTexture.ClampToEdge)
        p = self.main  # 2. the building with light and shadow
        p.bind()
        gl.glActiveTexture(TEXTURE0)
        gl.glBindTexture(TEXTURE_2D, self.shadow.texture())
        smoke.bind(1)
        gl.glActiveTexture(TEXTURE0)
        p.setUniformValue(p.uniformLocation("shadowMap"), 0)
        p.setUniformValue(p.uniformLocation("smoke"), 1)
        p.setUniformValue("camera", view)
        p.setUniformValue("sun", self.sun)
        p.setUniformValue("sunDir", self.sun_dir)
        p.setUniformValue("eye", eye)
        p.setUniformValue(p.uniformLocation("wet"), 1.6 if s.env.slip > 0.15 else 0.0)
        p.setUniformValue(p.uniformLocation("smokeAmount"), 0.0 if s.reveal else 1.0)
        for k, (where, color) in enumerate(self.lights()):
            p.setUniformValue(f"lightPos[{k}]", where)
            p.setUniformValue(f"lightColor[{k}]", color)
        for name, model in things:
            p.setUniformValue("model", model)
            self.draw(p, *self.meshes[name])
        p.release()
        smoke.release(1)
        smoke.destroy()

        gl.glEnable(BLEND)  # 3. fire, smoke and water
        gl.glDepthMask(False)
        gl.glColorMask(True, True, True, False)  # keep the picture opaque
        self.draw_puffs(view, eye, self.smoke_puffs(), ONE_MINUS_SRC_ALPHA)
        self.draw_puffs(view, eye, self.flames(), ONE)
        gl.glColorMask(True, True, True, True)
        gl.glDepthMask(True)
        gl.glDisable(BLEND)
        gl.glDisable(DEPTH_TEST)
        self.labels(view)

    def flames(self):
        """Rows of x, y, z, size, r, g, b, a."""
        t, rows = self.scene.time, []
        for room in self.scene.env.fires:
            x, z = FIRE_CELLS[room][0] + 0.5, FIRE_CELLS[room][1] + 0.5
            a, speed, r, swing = self.seeds.T
            age = (a + t * (0.9 + speed)) % 1
            angle, radius = 6.28 * r, 0.26 * (1 - age) * np.sqrt(swing)
            rows.append(
                np.column_stack(
                    [
                        x + radius * np.cos(angle) + 0.05 * np.sin(t * 6 + 9 * a),
                        0.06 + age * (0.5 + 0.5 * swing),
                        z + radius * np.sin(angle),
                        0.20 * (1.1 - age),
                        np.ones(70),
                        0.62 - 0.45 * age,
                        0.16 * (1 - age),
                        0.55 * (1 - age),
                    ]
                )
            )
        for where, color in self.lights()[: len(rows)]:
            rows.append([[where.x(), 0.5, where.z(), 1.3, 1, 0.42, 0.1, 0.16 * color.x() / 2.4]])
        return np.vstack(rows) if rows else np.zeros((0, 8))

    def smoke_puffs(self):
        s, t, rows = self.scene, self.scene.time, []
        for room in s.env.fires:
            x, z = FIRE_CELLS[room][0] + 0.5, FIRE_CELLS[room][1] + 0.5
            for a, speed, r, _swing in self.seeds[:16]:
                age = (a + t * (0.2 + 0.15 * speed)) % 1
                rows.append(
                    [
                        x + 0.3 * age * math.cos(6 * r + t * 0.4),
                        0.75 + age * 1.5,
                        z + 0.3 * age * math.sin(6 * r),
                        0.16 + 0.34 * age,
                        0.13,
                        0.13,
                        0.14,
                        0.42 * (1 - age) * min(1, age * 5),
                    ]
                )
        if s.env.sight == 1 and not s.reveal:  # heavy smoke fills every place the robot cannot see
            for k, v in enumerate(s.fog):
                if v > 0.2 and MAP[k // W][k % W] != "#":
                    rows.append(
                        [
                            k % W + 0.5 + 0.25 * math.sin(t * 0.5 + k),
                            0.55,
                            k // W + 0.5 + 0.25 * math.cos(t * 0.4 + k),
                            0.95,
                            0.60,
                            0.62,
                            0.66,
                            0.55 * v,
                        ]
                    )
        for q in s.particles:
            age = q.life / q.full
            if q.kind == "water":
                rows.append(
                    [q.x / C, 0.39 + 0.25 * age * (1 - age), q.y / C, q.size / C * 0.9, 0.55, 0.82, 1, 0.9 * age]
                )
            elif q.kind == "steam":
                rows.append([q.x / C, 0.2 + 0.9 * (1 - age), q.y / C, q.size / C * 1.8, 0.9, 0.93, 0.96, 0.4 * age])
        return np.array(rows) if rows else np.zeros((0, 8))

    def draw_puffs(self, view, eye, rows, blend):
        """Every puff is a square that faces the camera."""
        if not len(rows):
            return
        rows = rows[np.argsort(-((rows[:, :3] - [eye.x(), eye.y(), eye.z()]) ** 2).sum(1))]
        right, up = (
            np.array([v.x(), v.y(), v.z()])
            for v in (view.row(0).toVector3D().normalized(), view.row(1).toVector3D().normalized())
        )
        corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], float)
        spread = corner[:, :1] * right + corner[:, 1:] * up
        data = np.zeros((len(rows), 6, 10), np.float32)
        data[:, :, :3] = rows[:, None, :3] + spread[None] * rows[:, None, 3:4]
        data[:, :, 3:5] = corner
        data[:, :, 6:] = rows[:, None, 4:]
        raw = data.tobytes()
        self.puff_buffer.bind()
        self.puff_buffer.allocate(raw, len(raw))
        self.puffs.bind()
        self.puffs.setUniformValue("camera", view)
        self.gl.glBlendFunc(SRC_ALPHA, blend)
        self.draw(self.puffs, self.puff_buffer, len(rows) * 6)
        self.puffs.release()

    def labels(self, view):
        s, env = self.scene, self.scene.env

        def screen(x, y, z):
            q = view.map(QVector3D(x, y, z))
            return QPointF((q.x() + 1) * self.width() / 2, (1 - q.y()) * self.height() / 2), q.z() < 1

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        for room, (x, z) in enumerate(((3, 0.4), (8, 0.4), (12.5, 0.4), (10.6, 7.4))):
            spot, visible = screen(x, WALL + 0.25, z)
            if not visible:
                continue
            b = env.belief[room]
            text, color = (
                ("FIRE", "#ff5a36") if b == BURNING else ("CLEAR", "#2fb673") if b == CLEAR else ("UNKNOWN", "#5f6b78")
            )
            r = QRectF(spot.x() - 80, spot.y() - 12, 160, 24)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawRoundedRect(r, 11, 11)
            p.setPen(QColor("white"))
            p.drawText(r, Qt.AlignCenter, f"Room {ROOMS[room]}: {text}")
        font = QFont("Segoe UI", 13, QFont.Bold)
        for x, y, life, text, color in s.floating:
            spot, visible = screen(x / C, 1.3 - life * 0.4, y / C + 0.4)
            if visible:
                path = QPainterPath()
                path.addText(spot - QPointF(45, 0), font, text)
                p.setOpacity(min(1, life * 1.6))
                p.strokePath(path, QPen(QColor("#0b0f13"), 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.fillPath(path, QColor(color))
                p.setOpacity(1)
        if s.banner:
            p.translate(self.width() / 2 - W * C / 2, self.height() / 2 - H * C / 2)
            s.draw_banner(p)
        p.end()
