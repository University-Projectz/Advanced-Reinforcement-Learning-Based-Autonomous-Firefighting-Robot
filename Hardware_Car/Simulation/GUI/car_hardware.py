"""The two views of the car simulation: Car2D (from above) and Car3D. They only draw.

Everything they show comes from the program in app.py (its env, pose, trail and banner).
In 3D the simulation x, y (metres) become x, -z, and y is up.
"""

import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import (
    QColor,
    QFont,
    QMatrix4x4,
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVersionProfile,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QSurfaceFormat,
    QVector3D,
)
from PyQt5.QtWidgets import QOpenGLWidget, QWidget

from config import SENSOR_ANGLE

FLOAT, TRIANGLES, DEPTH_TEST, BLEND, TEXTURE_2D, TEXTURE0 = 0x1406, 4, 0x0B71, 0x0BE2, 0x0DE1, 0x84C0
SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA, COLOR_AND_DEPTH, MULTISAMPLE = 0x0302, 1, 0x0303, 0x4100, 0x809D
SHADOW, LIGHTS = 2048, 3
GLOW, WOOD, TILE, PLASTIC = 1, 2, 3, 4  # material numbers used by the shader
BOARD = 0.12  # height of the wooden boards around the free space (metres)
WHEEL_R, WHEEL_X, WHEEL_Z = 0.033, 0.062, 0.082
SENSOR_DISTANCE = 0.105  # the sensors sit on the front edge of the car
SEEN_RANGE = 1.1  # length of the drawn sensor cones (about how far a sensor can see a flame)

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
uniform vec3 eye, sunDir, lightPos[3], lightColor[3];
uniform sampler2D shadowMap;
float hash(vec2 v) { return fract(sin(dot(v, vec2(12.99, 78.23))) * 43758.5); }
float depth(vec2 uv) { return dot(texture2D(shadowMap, uv), vec4(1.0, 1.0/255.0, 1.0/65025.0, 0.0)); }
void main() {
    vec3 N = normalize(n), base = c.rgb, V = normalize(eye - p);
    float shine = 0.15;
    if (c.a > 3.5) shine = 0.45;
    else if (c.a > 2.5) {
        vec2 g = fract(p.xz * 2.0);
        float line = step(0.012, g.x) * step(0.012, g.y);
        base *= mix(0.7, 0.95 + 0.08 * hash(floor(p.xz * 2.0)), line);
        shine = 0.35;
    } else if (c.a > 1.5) {
        float grain = 0.9 + 0.1 * sin(p.x * 90.0 + 6.0 * sin(p.z * 40.0)) * sin(p.z * 70.0 + p.y * 50.0);
        base *= grain;
    }
    vec3 m = s.xyz / s.w * 0.5 + 0.5;
    float lit = 0.0;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
        lit += step(m.z - 0.002, depth(m.xy + vec2(i, j) / 2048.0)) / 9.0;
    float d = max(dot(N, sunDir), 0.0) * (0.35 + 0.65 * lit);
    vec3 light = vec3(0.34, 0.36, 0.40) * (0.7 + 0.3 * N.y) + vec3(0.72, 0.70, 0.66) * d;
    float spec = pow(max(dot(N, normalize(sunDir + V)), 0.0), 40.0) * lit;
    for (int i = 0; i < 3; i++) {
        vec3 L = lightPos[i] - p;
        float r2 = dot(L, L);
        L = normalize(L);
        light += lightColor[i] * (0.3 + 0.7 * max(dot(N, L), 0.0)) / (1.0 + 18.0 * r2);
    }
    vec3 result = c.a > 0.5 && c.a < 1.5 ? base * 1.3 : base * light + shine * spec;
    result = 1.3 * result * (1.0 + result / 5.0) / (1.0 + 0.6 * result);
    gl_FragColor = vec4(result, 1.0);
}"""

DEPTH_FRAGMENT = """
#version 120
void main() {
    vec4 v = fract(gl_FragCoord.z * vec4(1.0, 255.0, 65025.0, 0.0));
    gl_FragColor = vec4(v.xy - v.yz / 255.0, v.z, 1.0);
}"""

FLAT_VERTEX = """
#version 120
attribute vec3 pos; attribute vec3 normal; attribute vec4 color;
uniform mat4 camera; varying vec4 c;
void main() { c = color; gl_Position = camera * vec4(pos, 1.0); }"""

FLAT_FRAGMENT = """
#version 120
varying vec4 c;
void main() { gl_FragColor = c; }"""

PUFF_VERTEX = """
#version 120
attribute vec3 pos; attribute vec3 normal; attribute vec4 color;
uniform mat4 camera; varying vec2 uv; varying vec4 c;
void main() { uv = normal.xy; c = color; gl_Position = camera * vec4(pos, 1.0); }"""

PUFF_FRAGMENT = """
#version 120
varying vec2 uv; varying vec4 c;
void main() { float a = max(0.0, 1.0 - dot(uv, uv)); gl_FragColor = vec4(c.rgb, c.a * a * a); }"""


# ---------- shapes: rows of position(3), normal(3), color(3), material or alpha(1) ----------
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


def turn_y(mesh, angle):
    """Turn a shape around the up axis; a positive angle turns to the car's left."""
    c, s = math.cos(angle), math.sin(angle)
    out = mesh.copy()
    for k in (0, 3):  # position, then normal
        x, z = mesh[:, k].copy(), mesh[:, k + 2].copy()
        out[:, k], out[:, k + 2] = x * c + z * s, -x * s + z * c
    return out


def wall_distance(arena, x, y, angle, limit=SEEN_RANGE):
    """How far a ray from (x, y) goes before it meets a wall, at most limit."""
    c, s, hx, hy = math.cos(angle), math.sin(angle), arena.width / 2, arena.height / 2
    if abs(c) > 1e-9:
        limit = min(limit, ((hx if c > 0 else -hx) - x) / c)
    if abs(s) > 1e-9:
        limit = min(limit, ((hy if s > 0 else -hy) - y) / s)
    return max(limit, 0.0)


def flat(points, color, alpha):
    """Flat see-through triangles: rows of position(3), unused(3), color(3), alpha(1)."""
    points = np.asarray(points, float).reshape(-1, 3)
    return finish(points, np.zeros_like(points), color, alpha)


# ---------- the objects ----------
def wheel():
    """Black tire with a yellow hub, like the real car. The axle is along z."""
    r, w = WHEEL_R, 0.013
    tire = lathe(
        0, 0, 0, [(0, -w), (r - 0.004, -w), (r, -w + 0.004), (r, w - 0.004), (r - 0.004, w), (0, w)], "#1b1d20"
    )
    hub = lathe(0, 0, 0, [(0, -w - 0.001), (0.017, -w - 0.001), (0.017, w + 0.001), (0, w + 0.001)], "#f4c430", 0, 6)
    both = np.vstack([tire, hub])
    return both[:, [0, 2, 1, 3, 5, 4, 6, 7, 8, 9]]


def sensor_module(angle):
    """One flame sensor: a small blue board with a black infrared receiver at the front."""
    d = SENSOR_DISTANCE
    parts = [
        box(d - 0.012, 0.052, 0, 0.032, 0.003, 0.016, "#1d5fa8", PLASTIC),
        lathe(d + 0.006, 0.058, 0, [(0.0045, 0), (0.0045, 0.006), (0.003, 0.009), (0, 0.0095)], "#151515", PLASTIC),
        box(d - 0.022, 0.0555, 0.004, 0.008, 0.006, 0.006, "#2a6fdb", PLASTIC),  # the blue potentiometer
    ]
    return turn_y(np.vstack(parts), angle)


def sensor_led(angle, on):
    return turn_y(
        ball(SENSOR_DISTANCE - 0.02, 0.056, -0.005, 0.0025, "#39ff6a" if on else "#3a2222", GLOW if on else 0), angle
    )


def car():
    """The car body without wheels, facing +x."""
    parts = [
        box(0, 0.033, 0, 0.21, 0.005, 0.135, "#c9a227", PLASTIC),  # lower acrylic deck
        box(-0.005, 0.078, 0, 0.18, 0.004, 0.125, "#c9a227", PLASTIC),  # upper deck
        box(0, 0.010, 0, 0.17, 0.004, 0.11, "#c9a227", PLASTIC),  # bottom deck under the motors
        box(-0.035, 0.082, 0, 0.069, 0.012, 0.053, "#0b7a9e", PLASTIC),  # Arduino UNO
        box(-0.012, 0.094, 0.012, 0.016, 0.008, 0.012, "#c0c6cc"),  # USB socket
        box(0.035, 0.082, 0, 0.044, 0.018, 0.044, "#b01e2a", PLASTIC),  # motor driver board
        box(-0.05, 0.038, 0, 0.07, 0.024, 0.045, "#202326"),  # battery pack
    ]
    for x in (-0.08, 0.08):  # brass spacers between the decks
        for z in (-0.055, 0.055):
            parts.append(lathe(x, 0.035, z, [(0.003, 0), (0.003, 0.043)], "#d4a64a", 0, 6))
    for x in (-WHEEL_X, WHEEL_X):  # yellow gear motors
        for z in (-1, 1):
            parts.append(box(x, 0.014, z * 0.05, 0.065, 0.022, 0.022, "#f1c40f", PLASTIC))
    for angle in (SENSOR_ANGLE, 0.0, -SENSOR_ANGLE):
        parts.append(sensor_module(angle))
    return np.vstack(parts)


def candle():
    return np.vstack(
        [
            lathe(0, 0, 0, [(0.05, 0), (0.05, 0.008), (0.03, 0.012), (0, 0.012)], "#9aa3ab", PLASTIC),  # metal plate
            lathe(0, 0.012, 0, [(0.017, 0), (0.017, 0.085), (0.012, 0.09), (0, 0.09)], "#f3ead8"),
            lathe(0, 0.10, 0, [(0.0012, 0), (0.0012, 0.012)], "#222"),  # wick
        ]
    )


def lamp():
    """The infrared lamp that is not a fire, facing +x."""
    return np.vstack(
        [
            box(-0.02, 0, 0, 0.04, 0.10, 0.04, "#3b3f45", PLASTIC),
            lathe(0, 0.10, 0, [(0.0, 0), (0.03, 0), (0.035, 0.035), (0, 0.035)], "#2c2f34", PLASTIC),
            ball(0.012, 0.118, 0, 0.018, "#ff4d6d", GLOW),
        ]
    )


def arena(width, height):
    w, h, t = width / 2, height / 2, 0.025
    parts = [box(0, -0.02, 0, 9, 0.02, 9, "#c8ccd0", TILE)]  # the hall floor
    for z in (-h - t / 2, h + t / 2):
        parts.append(box(0, 0, z, width + 2 * t, BOARD, t, "#b98a55", WOOD))
    for x in (-w - t / 2, w + t / 2):
        parts.append(box(x, 0, 0, t, BOARD, height, "#b98a55", WOOD))
    return np.vstack(parts)


class Car2D(QWidget):
    """The space seen from above. Click to move the flame."""

    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.setToolTip("Click: move the flame.")

    def frame(self):
        """Return (scale in pixels per metre, center point)."""
        a = self.sim.env.arena
        scale = min(self.width() / (a.width + 0.5), (self.height() - 60) / (a.height + 0.5))
        return scale, QPointF(self.width() / 2, self.height() / 2 + 20)

    def to_screen(self, x, y):
        scale, c = self.frame()
        return QPointF(c.x() + x * scale, c.y() - y * scale)

    def mousePressEvent(self, e):
        scale, c = self.frame()
        self.sim.move_flame((e.x() - c.x()) / scale, (c.y() - e.y()) / scale)

    def paintEvent(self, _):
        sim = self.sim
        if sim.env is None:
            return
        env, a = sim.env, sim.env.arena
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#0d1218"))
        scale, _ = self.frame()
        corner = self.to_screen(-a.width / 2, a.height / 2)
        room = QRectF(corner.x(), corner.y(), a.width * scale, a.height * scale)
        p.fillRect(room, QColor("#c8ccd0"))
        p.setPen(QPen(QColor("#b3b8bd"), 1))
        for k in range(1, int(a.width / 0.5) + 1):  # 50 cm floor tiles
            x = room.left() + k * 0.5 * scale
            if x < room.right():
                p.drawLine(QPointF(x, room.top()), QPointF(x, room.bottom()))
        for k in range(1, int(a.height / 0.5) + 1):
            y = room.top() + k * 0.5 * scale
            if y < room.bottom():
                p.drawLine(QPointF(room.left(), y), QPointF(room.right(), y))
        p.setPen(QPen(QColor("#b98a55"), 7))
        p.setBrush(Qt.NoBrush)
        p.drawRect(room.adjusted(-4, -4, 4, 4))

        x, y, heading = sim.pose()
        if sim.show_cones:  # what every sensor can see
            half, levels = math.degrees(env.sensors.half_fov), sim.sensor_levels()
            for k, offset in enumerate((SENSOR_ANGLE, 0.0, -SENSOR_ANGLE)):
                mid = heading + offset
                sx, sy = x + SENSOR_DISTANCE * math.cos(mid), y + SENSOR_DISTANCE * math.sin(mid)
                spot, r = self.to_screen(sx, sy), SEEN_RANGE * scale
                color = QColor("#ff8a3d" if levels[k] < 2 else "#4a8fd8")
                color.setAlpha(70 if levels[k] < 2 else 32)
                path = QPainterPath(spot)
                path.arcTo(QRectF(spot.x() - r, spot.y() - r, 2 * r, 2 * r), math.degrees(mid) - half, 2 * half)
                path.closeSubpath()
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.save()
                p.setClipRect(room)
                p.drawPath(path)
                p.restore()
        if len(sim.trail) > 1:
            p.setPen(QPen(QColor("#2a6fbb"), 2))
            p.drawPolyline(QPolygonF([self.to_screen(*q) for q in sim.trail]))
        if a.distractor:
            spot = self.to_screen(*a.distractor[:2])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#c0397a"))
            p.drawEllipse(spot, 7, 7)
            p.setPen(QColor("#8e3b9e"))
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            p.drawText(spot + QPointF(10, -8), "Fake IR lamp")
        power = a.strength / a.flame_gain
        spot = self.to_screen(*a.flame)
        for radius, color in ((26 * power, "#40ffb347"), (13 * power, "#ccff8a3d"), (6, "#ffe8401c")):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawEllipse(spot, radius, radius)

        p.save()  # the car
        p.translate(self.to_screen(x, y))
        p.rotate(-math.degrees(heading))
        p.scale(scale, scale)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1b1d20"))
        for wx in (-WHEEL_X, WHEEL_X):
            for wz in (-WHEEL_Z, WHEEL_Z):
                p.drawRoundedRect(QRectF(wx - WHEEL_R, wz - 0.013, 2 * WHEEL_R, 0.026), 0.008, 0.008)
        p.setBrush(QColor("#c9a227"))
        p.drawRoundedRect(QRectF(-0.105, -0.0675, 0.21, 0.135), 0.015, 0.015)
        p.setBrush(QColor("#0b7a9e"))
        p.drawRect(QRectF(-0.07, -0.026, 0.069, 0.053))
        levels = sim.sensor_levels()
        for k, offset in enumerate((SENSOR_ANGLE, 0.0, -SENSOR_ANGLE)):
            c = QPointF(SENSOR_DISTANCE * math.cos(offset), -SENSOR_DISTANCE * math.sin(offset))
            p.setBrush(QColor("#39ff6a" if levels[k] < 2 else "#1d5fa8"))
            p.drawEllipse(c, 0.012, 0.012)
        p.restore()

        p.setPen(QColor("#e3eaf1"))
        p.setFont(QFont("Segoe UI", 10))
        p.drawText(
            QRectF(12, 8, self.width() - 24, 22),
            Qt.AlignLeft,
            f"Free space {a.width:.2f} x {a.height:.2f} m   (tiles: 50 cm)",
        )
        if sim.banner:
            text, color = sim.banner
            p.setFont(QFont("Segoe UI", 24, QFont.Black))
            p.setPen(QColor(color))
            p.drawText(QRectF(0, 34, self.width(), 44), Qt.AlignCenter, text)
        p.end()


class Car3D(QOpenGLWidget):
    def __init__(self, sim):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.sim, self.follow, self.meshes, self.arena_key = sim, False, {}, None
        self.setToolTip("Drag: turn the camera.  Wheel: zoom.  Double click: reset.")
        self.reset_camera()
        self.seeds = np.random.default_rng(1).random((40, 4))  # one row per flame particle

    def reset_camera(self):
        self.turn, self.tilt, self.zoom = -20.0, 48.0, 1.0

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        move, self.last = e.pos() - self.last, e.pos()
        self.turn -= move.x() * 0.35
        self.tilt = min(88.0, max(8.0, self.tilt + move.y() * 0.3))

    def mouseDoubleClickEvent(self, _):
        self.reset_camera()

    def wheelEvent(self, e):
        self.zoom = min(2.5, max(0.25, self.zoom * 0.999 ** e.angleDelta().y()))

    # ---------- setup ----------
    def initializeGL(self):
        profile = QOpenGLVersionProfile()
        profile.setVersion(2, 0)
        self.gl = self.context().versionFunctions(profile)
        self.gl.initializeOpenGLFunctions()
        self.main = self.program(VERTEX, FRAGMENT)
        self.depth = self.program(VERTEX, DEPTH_FRAGMENT)
        self.flat = self.program(FLAT_VERTEX, FLAT_FRAGMENT)
        self.puffs = self.program(PUFF_VERTEX, PUFF_FRAGMENT)
        self.shadow = QOpenGLFramebufferObject(
            QSize(SHADOW, SHADOW), QOpenGLFramebufferObject.CombinedDepthStencil, TEXTURE_2D, 0x8058
        )
        shapes = {"car": car(), "wheel": wheel(), "candle": candle(), "lamp": lamp()}
        for k, angle in enumerate((SENSOR_ANGLE, 0.0, -SENSOR_ANGLE)):
            shapes[f"led{k}_on"], shapes[f"led{k}_off"] = sensor_led(angle, True), sensor_led(angle, False)
        self.meshes = {name: self.mesh(data) for name, data in shapes.items()}
        self.dynamic = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.dynamic.create()
        self.sun_dir = QVector3D(-0.35, 1.0, 0.45).normalized()
        self.sun = QMatrix4x4()
        self.sun.ortho(-3, 3, -3, 3, 1, 20)
        self.sun.lookAt(self.sun_dir * 10, QVector3D(0, 0, 0), QVector3D(0, 0, -1))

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

    def draw_rows(self, program, data):
        raw = np.ascontiguousarray(data, np.float32).tobytes()
        self.dynamic.bind()
        self.dynamic.allocate(raw, len(raw))
        self.dynamic.release()
        self.draw(program, self.dynamic, len(data))

    # ---------- what is in the scene now ----------
    @staticmethod
    def at(x, y, height=0.0):
        """Matrix for a simulation point (x, y) at this height."""
        m = QMatrix4x4()
        m.translate(x, height, -y)
        return m

    def objects(self):
        env, sim = self.sim.env, self.sim
        a = env.arena
        key = (a.width, a.height)
        if key != self.arena_key:  # a new episode drew a new space
            if "arena" in self.meshes:
                self.meshes["arena"][0].destroy()
            self.meshes["arena"], self.arena_key = self.mesh(arena(*key)), key
        yield "arena", QMatrix4x4()
        yield "candle", self.at(*a.flame)
        if a.distractor:
            m = self.at(*a.distractor[:2])
            m.rotate(math.degrees(self.wall_facing(*a.distractor[:2])), 0, 1, 0)
            yield "lamp", m
        x, y, heading = sim.pose()
        body = self.at(x, y)
        body.rotate(math.degrees(heading), 0, 1, 0)
        yield "car", body
        levels = sim.sensor_levels()
        for k in range(3):
            yield f"led{k}_{'on' if levels[k] < 2 else 'off'}", body
        left, right = sim.wheel_turns()
        for wx in (-WHEEL_X, WHEEL_X):
            for side, turned in ((-1, left), (1, right)):
                w = QMatrix4x4(body)
                w.translate(wx, WHEEL_R, side * WHEEL_Z)
                w.rotate(-math.degrees(turned / WHEEL_R), 0, 0, 1)
                yield "wheel", w

    def wall_facing(self, x, y):
        """Heading that points from a wall point into the space."""
        a = self.sim.env.arena
        if abs(abs(y) - a.height / 2) < 1e-6:
            return -math.pi / 2 if y > 0 else math.pi / 2
        return math.pi if x > 0 else 0.0

    def camera(self):
        """Return the view matrix and the position of the eye."""
        env, m = self.sim.env, QMatrix4x4()
        m.perspective(40, self.width() / max(1, self.height()), 0.02, 40)
        if self.follow:
            x, y, heading = self.sim.pose()
            dx, dz = math.cos(heading), -math.sin(heading)
            eye = QVector3D(x - 0.85 * dx, 0.55, -y - 0.85 * dz)
            target = QVector3D(x + 0.7 * dx, 0.0, -y + 0.7 * dz)
        else:
            t, u = math.radians(self.tilt), math.radians(self.turn)
            size = max(env.arena.width, env.arena.height)
            distance = self.zoom * (1.3 * size + 1.0) * max(1.0, 0.75 * self.height() / max(1, self.width()) + 0.4)
            target = QVector3D(0, 0, 0)
            eye = target + QVector3D(math.sin(u) * math.cos(t), math.sin(t), math.cos(u) * math.cos(t)) * distance
        m.lookAt(eye, target, QVector3D(0, 1, 0))
        return m, eye

    def lights(self):
        a, t = self.sim.env.arena, self.sim.time
        power = a.strength / a.flame_gain * (1 + 0.08 * math.sin(t * 17) + 0.05 * math.sin(t * 31))
        found = [(QVector3D(a.flame[0], 0.14, -a.flame[1]), QVector3D(1.6, 0.75, 0.25) * power)]
        if a.distractor:
            x, y = a.distractor[:2]
            found.append((QVector3D(x, 0.12, -y), QVector3D(0.9, 0.15, 0.25)))
        found += [(QVector3D(0, -50, 0), QVector3D(0, 0, 0))] * LIGHTS
        return found[:LIGHTS]

    # ---------- every frame ----------
    def paintGL(self):
        if self.sim.env is None:
            return
        gl = self.gl
        things = list(self.objects())
        view, eye = self.camera()
        ratio = self.devicePixelRatioF()
        gl.glEnable(DEPTH_TEST)
        gl.glDisable(BLEND)

        self.shadow.bind()  # 1. the scene as the ceiling light sees it
        gl.glViewport(0, 0, SHADOW, SHADOW)
        gl.glClearColor(1, 1, 1, 1)
        gl.glClear(COLOR_AND_DEPTH)
        self.depth.bind()
        self.depth.setUniformValue("camera", self.sun)
        for name, model in things:
            if name != "arena":  # the floor does not cast a shadow
                self.depth.setUniformValue("model", model)
                self.draw(self.depth, *self.meshes[name])
        self.depth.release()
        self.shadow.release()

        gl.glViewport(0, 0, int(self.width() * ratio), int(self.height() * ratio))
        gl.glEnable(MULTISAMPLE)
        gl.glClearColor(0.07, 0.09, 0.115, 1)
        gl.glClear(COLOR_AND_DEPTH)
        p = self.main  # 2. the scene with light and shadow
        p.bind()
        gl.glActiveTexture(TEXTURE0)
        gl.glBindTexture(TEXTURE_2D, self.shadow.texture())
        p.setUniformValue(p.uniformLocation("shadowMap"), 0)
        p.setUniformValue("camera", view)
        p.setUniformValue("sun", self.sun)
        p.setUniformValue("sunDir", self.sun_dir)
        p.setUniformValue("eye", eye)
        for k, (where, color) in enumerate(self.lights()):
            p.setUniformValue(f"lightPos[{k}]", where)
            p.setUniformValue(f"lightColor[{k}]", color)
        for name, model in things:
            p.setUniformValue("model", model)
            self.draw(p, *self.meshes[name])
        p.release()

        gl.glEnable(BLEND)  # 3. see-through things: sensor cones, the path, the flame
        gl.glDepthMask(False)
        gl.glColorMask(True, True, True, False)
        overlay = self.overlay()
        if len(overlay):
            self.flat.bind()
            self.flat.setUniformValue("camera", view)
            gl.glBlendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
            self.draw_rows(self.flat, overlay)
            self.flat.release()
        self.draw_puffs(view, self.flame())
        gl.glColorMask(True, True, True, True)
        gl.glDepthMask(True)
        gl.glDisable(BLEND)
        gl.glDisable(DEPTH_TEST)
        self.labels(view)

    def overlay(self):
        sim, rows = self.sim, []
        if sim.show_cones:
            x, y, heading = sim.pose()
            half = sim.env.sensors.half_fov
            levels = sim.sensor_levels()
            for k, offset in enumerate((SENSOR_ANGLE, 0.0, -SENSOR_ANGLE)):
                color = "#ffb347" if levels[k] < 2 else ("#ffd27a" if k == 1 else "#7fb8ff")
                alpha = 0.30 if levels[k] < 2 else 0.12
                mid = heading + offset
                sx, sy = x + SENSOR_DISTANCE * math.cos(mid), y + SENSOR_DISTANCE * math.sin(mid)
                ends = [(a, wall_distance(sim.env.arena, sx, sy, a)) for a in np.linspace(mid - half, mid + half, 25)]
                for (a0, r0), (a1, r1) in zip(ends, ends[1:]):
                    rows.append(
                        flat(
                            [
                                [sx, 0.004, -sy],
                                [sx + r0 * math.cos(a0), 0.004, -(sy + r0 * math.sin(a0))],
                                [sx + r1 * math.cos(a1), 0.004, -(sy + r1 * math.sin(a1))],
                            ],
                            color,
                            alpha,
                        )
                    )
        trail = sim.trail
        for (x0, y0), (x1, y1) in zip(trail, trail[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            if length < 1e-6:
                continue
            nx, ny = -(y1 - y0) / length * 0.006, (x1 - x0) / length * 0.006
            quad = [
                [x0 + nx, 0.003, -(y0 + ny)],
                [x0 - nx, 0.003, -(y0 - ny)],
                [x1 - nx, 0.003, -(y1 - ny)],
                [x0 + nx, 0.003, -(y0 + ny)],
                [x1 - nx, 0.003, -(y1 - ny)],
                [x1 + nx, 0.003, -(y1 + ny)],
            ]
            rows.append(flat(quad, "#2a6fbb", 0.75))
        return np.vstack(rows) if rows else np.zeros((0, 10), np.float32)

    def flame(self):
        """Rows of x, y, z, size, r, g, b, a for the candle flame."""
        a, t = self.sim.env.arena, self.sim.time
        power = a.strength / a.flame_gain
        x, z = a.flame[0], -a.flame[1]
        s, speed, r, swing = self.seeds.T
        age = (s + t * (1.6 + speed)) % 1
        angle, radius = 6.28 * r, 0.008 * (1 - age) * np.sqrt(swing)
        h = 0.045 * power
        rows = np.column_stack(
            [
                x + radius * np.cos(angle) + 0.002 * np.sin(t * 9 + 9 * s),
                0.108 + age * h,
                z + radius * np.sin(angle),
                0.011 * (1.1 - age) * (0.8 + 0.4 * power),
                np.ones(len(s)),
                0.70 - 0.45 * age,
                0.22 * (1 - age),
                0.55 * (1 - age),
            ]
        )
        glow = [[x, 0.12, z, 0.09 * power, 1, 0.5, 0.15, 0.18]]
        return np.vstack([rows, glow])

    def draw_puffs(self, view, rows):
        """Every puff is a square that faces the camera."""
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
        self.puffs.bind()
        self.puffs.setUniformValue("camera", view)
        self.gl.glBlendFunc(SRC_ALPHA, ONE)
        self.draw_rows(self.puffs, data.reshape(-1, 10))
        self.puffs.release()

    def labels(self, view):
        sim, env = self.sim, self.sim.env

        def screen(x, y, height):
            q = view.map(QVector3D(x, height, -y))
            return QPointF((q.x() + 1) * self.width() / 2, (1 - q.y()) * self.height() / 2), q.z() < 1

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        def tag(x, y, height, text, color):
            spot, visible = screen(x, y, height)
            if not visible:
                return
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            width = p.fontMetrics().horizontalAdvance(text) + 18
            r = QRectF(spot.x() - width / 2, spot.y() - 24, width, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawRoundedRect(r, 11, 11)
            p.setPen(QColor("white"))
            p.drawText(r, Qt.AlignCenter, text)

        fx, fy = env.arena.flame
        tag(fx, fy, 0.2, "Flame", "#d9481c")
        if env.arena.distractor:
            lx, ly, _ = env.arena.distractor
            tag(lx, ly, 0.2, "Fake IR lamp", "#8e3b9e")
        x, y, _ = sim.pose()
        tag(x, y, 0.16, f"L {env.left}   F {env.front}   R {env.right}", "#22303d")
        if sim.banner:
            text, color = sim.banner
            font = QFont("Segoe UI", 26, QFont.Black)
            p.setFont(font)
            width = p.fontMetrics().horizontalAdvance(text)
            path = QPainterPath()
            path.addText(QPointF(self.width() / 2 - width / 2, 70), font, text)
            p.strokePath(path, QPen(QColor("#0b0f13"), 6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.fillPath(path, QColor(color))
        p.end()
