"""Draws the building: rooms, fire, smoke, people and the robot."""

import math
import random
from typing import TYPE_CHECKING

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import QWidget

if TYPE_CHECKING:
    from Environment.rescue_env import FireRescueEnv

from Environment.building import FIRE_CELLS, FREE, HYDRANT, MAP, ROOMS, SPRAY, STATIONS, H, W, line_of_sight
from Environment.observations import BURNING, CLEAR

C = 60  # pixels per cell in drawing coordinates
ROOM_LABELS = [(3, 3), (7, 3), (12, 3), (9, 8)]
HEADING = [-90, 90, 180, 0]  # degrees for Up, Down, Left, Right
ROBOT_COLORS = ["#e5482d", "#2f86d6"]
_visible = {}


def visible_cells(cell, sight):
    if (cell, sight) not in _visible:
        _visible[cell, sight] = {
            (x, y)
            for y in range(H)
            for x in range(W)
            if max(abs(x - cell[0]), abs(y - cell[1])) <= sight and ((x, y) == cell or line_of_sight(cell, (x, y)))
        }
    return _visible[cell, sight]


def center(cell):
    return QPointF((cell[0] + 0.5) * C, (cell[1] + 0.5) * C)


class Particle:
    def __init__(self, x, y, vx, vy, life, size, kind):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.full = life
        self.size, self.kind = size, kind


class Scene(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(660, 484)
        self.env: FireRescueEnv = None  # type: ignore[assignment]  # set by the program before drawing
        self.banner: tuple[str, str, bool] | None = None  # (title, detail, good) shown over the map
        self.reveal, self.background = False, None
        self.reset_visuals()

    # ---------- animation ----------
    def reset_visuals(self):
        self.particles, self.floating, self.burnt = [], [], set()
        self.fog = [1.0] * (W * H)
        self.banner, self.time, self.wheel = None, 0.0, 0.0
        env = self.env
        robots, people = (env.pos, [w[0] for w in env.walkers]) if env else ([], [])
        self.robot_xy = [[center(p).x(), center(p).y()] for p in robots]
        self.angle, self.goal_angle = [0.0] * len(robots), [0.0] * len(robots)
        self.trail = [[p] for p in robots]
        self.people_xy = [[center(p).x(), center(p).y()] for p in people]

    def after_step(self, actions, rewards, fires_before):
        """Start the effects that belong to the step that just happened."""
        env = self.env
        for i, (action, reward) in enumerate(zip(actions, rewards)):
            here, events = center(env.pos[i]), env.events[i]
            if self.trail[i][-1] != env.pos[i]:
                a, b = self.trail[i][-1], env.pos[i]
                self.goal_angle[i] = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                self.trail[i].append(b)
            elif action != SPRAY:
                self.goal_angle[i] = HEADING[action]
            else:
                self.spray(i, here, fires_before - env.fires)
            shown = [e for e in events if e not in ("mission complete", "battery empty")]
            if shown:
                good = any(e in ("fire out", "refill") for e in shown)
                self.floating.append(
                    [here.x(), here.y() - 24, 1.3, f"{reward:+.0f}  {shown[0]}", "#59e0a0" if good else "#ff8d7a"]
                )

    def spray(self, i, here, put_out):
        fire = next((center(FIRE_CELLS[r]) for r in put_out if math.dist(FIRE_CELLS[r], self.env.pos[i]) < 1.5), None)
        if fire is not None:
            self.goal_angle[i] = math.degrees(math.atan2(fire.y() - here.y(), fire.x() - here.x()))
            self.burnt |= put_out
            for _ in range(25):
                self.particles.append(
                    Particle(
                        fire.x() + random.gauss(0, 10),
                        fire.y() + random.gauss(0, 10),
                        random.gauss(0, 14),
                        random.uniform(-45, -15),
                        random.uniform(0.8, 1.8),
                        random.uniform(10, 20),
                        "steam",
                    )
                )
        angle = math.radians(self.goal_angle[i])
        for _ in range(45):
            a, v = angle + random.gauss(0, 0.16), random.uniform(90, 210)
            self.particles.append(
                Particle(
                    here.x() + 20 * math.cos(angle),
                    here.y() + 20 * math.sin(angle),
                    v * math.cos(a),
                    v * math.sin(a),
                    random.uniform(0.25, 0.6),
                    random.uniform(3, 7),
                    "water",
                )
            )

    def animate(self, dt, rate):
        """Move everything a little; `rate` is steps per second."""
        env = self.env
        if not env:
            return
        self.time += dt
        ease = 1 - math.exp(-dt * max(9.0, rate * 2.2))
        for k, (xy, p) in enumerate(zip(self.robot_xy, env.pos)):
            t = center(p)
            self.wheel += (abs(t.x() - xy[0]) + abs(t.y() - xy[1])) * ease
            xy[0] += (t.x() - xy[0]) * ease
            xy[1] += (t.y() - xy[1]) * ease
            turn = (self.goal_angle[k] - self.angle[k] + 180) % 360 - 180
            self.angle[k] += turn * ease
        while len(self.people_xy) < len(env.walkers):
            c = center(env.walkers[len(self.people_xy)][0])
            self.people_xy.append([c.x(), c.y()])
        del self.people_xy[len(env.walkers) :]
        for xy, w in zip(self.people_xy, env.walkers):
            t = center(w[0])
            xy[0] += (t.x() - xy[0]) * ease
            xy[1] += (t.y() - xy[1]) * ease

        seen = set().union(*(visible_cells(p, env.sight) for p in env.pos))
        for k in range(W * H):
            goal = 0.0 if (k % W, k // W) in seen else 1.0
            self.fog[k] += (goal - self.fog[k]) * min(1, dt * 7)

        for room in env.fires:
            f = center(FIRE_CELLS[room])
            for _ in range(2):
                self.particles.append(
                    Particle(
                        f.x() + random.gauss(0, 9),
                        f.y() + random.uniform(2, 14),
                        random.gauss(0, 9),
                        random.uniform(-62, -28),
                        random.uniform(0.35, 0.85),
                        random.uniform(9, 18),
                        "fire",
                    )
                )
            if random.random() < 0.25:
                self.particles.append(
                    Particle(
                        f.x(),
                        f.y() - 16,
                        random.gauss(0, 10),
                        random.uniform(-32, -18),
                        random.uniform(1.0, 2.0),
                        random.uniform(12, 22),
                        "smoke",
                    )
                )
        for p in self.particles:
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.life -= dt
        self.particles = [p for p in self.particles if p.life > 0]
        for f in self.floating:
            f[1] -= 26 * dt
            f[2] -= dt
        self.floating = [f for f in self.floating if f[2] > 0]
        self.update()

    # ---------- the parts that never move ----------
    def make_background(self, scale):
        img = QPixmap(int(W * C * scale), int(H * C * scale))
        img.fill(QColor("#11161c"))
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(scale, scale)
        rnd = random.Random(3)
        wood, tile, garage = [QColor(c) for c in ("#8d6b4c", "#8e98a3", "#6c7680")]
        for y in range(H):
            for x in range(W):
                if MAP[y][x] == "#":
                    continue
                if 4 <= y <= 7:  # tiled corridor and doorways
                    p.fillRect(QRectF(x * C, y * C, C, C), tile)
                    for i in range(2):
                        for j in range(2):
                            p.fillRect(
                                QRectF(x * C + i * 30 + 1, y * C + j * 30 + 1, 28, 28),
                                tile.lighter(rnd.randint(104, 111)),
                            )
                elif x <= 5 and y >= 8:  # station floor
                    p.fillRect(QRectF(x * C, y * C, C, C), garage.lighter(rnd.randint(98, 103)))
                else:  # wooden rooms
                    for j in range(4):
                        p.fillRect(QRectF(x * C, y * C + j * 15, C, 14.2), wood.lighter(rnd.randint(94, 110)))
                        p.fillRect(QRectF(x * C + rnd.randint(8, 50), y * C + j * 15, 1, 14.2), wood.darker(135))
        for y in range(H - 1):  # soft shadow next to every wall
            for x in range(W - 1):
                if MAP[y][x] != "#":
                    continue
                if MAP[y + 1][x] != "#":
                    g = QLinearGradient(0, (y + 1) * C, 0, (y + 1) * C + 26)
                    g.setColorAt(0, QColor(0, 0, 0, 120))
                    g.setColorAt(1, QColor(0, 0, 0, 0))
                    p.fillRect(QRectF(x * C, (y + 1) * C, C, 26), g)
                if MAP[y][x + 1] != "#":
                    g = QLinearGradient((x + 1) * C, 0, (x + 1) * C + 14, 0)
                    g.setColorAt(0, QColor(0, 0, 0, 80))
                    g.setColorAt(1, QColor(0, 0, 0, 0))
                    p.fillRect(QRectF((x + 1) * C, y * C, 14, C), g)
        for y in range(H):  # walls: dark top, lit front side
            for x in range(W):
                if MAP[y][x] != "#":
                    continue
                p.fillRect(QRectF(x * C, y * C, C + 0.5, C + 0.5), QColor("#46525f"))
                if y < H - 1 and MAP[y + 1][x] != "#":
                    g = QLinearGradient(0, (y + 1) * C - 20, 0, (y + 1) * C)
                    g.setColorAt(0, QColor("#c9d0d6"))
                    g.setColorAt(1, QColor("#8f99a3"))
                    p.fillRect(QRectF(x * C, (y + 1) * C - 20, C + 0.5, 20), g)
                    p.fillRect(QRectF(x * C, (y + 1) * C - 22, C + 0.5, 2), QColor("#55616e"))
        self.station(p)
        self.hydrant(p)
        for y in range(H):
            for x in range(W):
                if MAP[y][x] == "o":
                    self.furniture(p, x, y)
        p.setFont(QFont("Segoe UI", 30, QFont.Black))
        p.setPen(QColor(255, 255, 255, 60))
        for name, (x, y) in zip(ROOMS, ROOM_LABELS):
            p.drawText(QRectF(x * C, y * C, C, C), Qt.AlignCenter, name)
        p.end()
        return img

    def station(self, p):
        for x, y in STATIONS[: 1 if len(self.env.pos) == 1 else 2]:
            p.setPen(QPen(QColor("#f2c230"), 4, Qt.DashLine))
            p.setBrush(QColor(20, 24, 28, 90))
            p.drawRoundedRect(QRectF(x * C + 5, y * C + 5, C - 10, C - 10), 7, 7)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRectF(2 * C, 9 * C + 36, 110, 20), Qt.AlignLeft, "STATION")

    @staticmethod
    def hydrant(p):
        c = center(HYDRANT)
        p.setPen(Qt.NoPen)
        g = QRadialGradient(c, 30)
        g.setColorAt(0, QColor(40, 150, 240, 190))
        g.setColorAt(1, QColor(40, 150, 240, 0))
        p.setBrush(g)
        p.drawEllipse(c, 30, 30)
        p.setPen(QPen(QColor("#0f4d86"), 2))
        p.setBrush(QColor("#2f9bf0"))
        p.drawRoundedRect(QRectF(c.x() - 17, c.y() - 17, 34, 34), 9, 9)
        drop = QPainterPath(QPointF(c.x(), c.y() - 12))
        drop.cubicTo(c.x() + 13, c.y() + 3, c.x() + 7, c.y() + 12, c.x(), c.y() + 12)
        drop.cubicTo(c.x() - 7, c.y() + 12, c.x() - 13, c.y() + 3, c.x(), c.y() - 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("white"))
        p.drawPath(drop)

    @staticmethod
    def furniture(p, x, y):
        r = QRectF(x * C + 6, y * C + 8, C - 12, C - 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 90))
        p.drawRoundedRect(r.translated(4, 5), 6, 6)
        kind = (x + y) % 3
        if kind == 0:  # plant
            c = r.center()
            p.setBrush(QColor("#7a4a2e"))
            p.drawEllipse(c, 13, 13)
            for k in range(9):
                a = k * 2 * math.pi / 9
                p.setBrush(QColor("#3f9b57" if k % 2 else "#2f7d45"))
                p.drawEllipse(QPointF(c.x() + 13 * math.cos(a), c.y() + 13 * math.sin(a)), 9, 9)
            p.setBrush(QColor("#58b870"))
            p.drawEllipse(c, 9, 9)
        elif kind == 1:  # desk with a laptop
            p.setBrush(QColor("#5b3c26"))
            p.drawRoundedRect(r, 5, 5)
            p.setBrush(QColor("#6f4b31"))
            p.drawRoundedRect(r.adjusted(3, 3, -3, -3), 4, 4)
            p.setBrush(QColor("#222b33"))
            p.drawRoundedRect(QRectF(r.x() + 12, r.y() + 8, 24, 15), 2, 2)
            p.setBrush(QColor("#7fc4f4"))
            p.drawRect(QRectF(r.x() + 14, r.y() + 10, 20, 11))
            p.setBrush(QColor("#c9d1d8"))
            p.drawRect(QRectF(r.x() + 13, r.y() + 25, 22, 8))
        else:  # sofa
            p.setBrush(QColor("#2f4f6f"))
            p.drawRoundedRect(r, 9, 9)
            p.setBrush(QColor("#41698f"))
            p.drawRoundedRect(r.adjusted(7, 11, -25, -5), 4, 4)
            p.drawRoundedRect(r.adjusted(25, 11, -7, -5), 4, 4)

    # ---------- every frame ----------
    def paintEvent(self, _):
        p = QPainter(self)
        width, height, env = self.width(), self.height(), self.env
        p.fillRect(0, 0, width, height, QColor("#0d1218"))
        if not env:
            return
        scale, dpr = min(width / (W * C), height / (H * C)), self.devicePixelRatioF()
        key = (scale * dpr, len(env.pos))
        if self.background is None or self.background[0] != key:
            self.background = (key, self.make_background(scale * dpr))
        p.translate((width - W * C * scale) / 2, (height - H * C * scale) / 2)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.save()
        p.scale(1 / dpr, 1 / dpr)
        p.drawPixmap(0, 0, self.background[1])
        p.restore()
        p.scale(scale, scale)
        p.setClipRect(QRectF(0, 0, W * C, H * C))

        p.setPen(Qt.NoPen)
        for room in self.burnt - env.fires:
            c = center(FIRE_CELLS[room])
            g = QRadialGradient(c, 30)
            g.setColorAt(0, QColor(15, 12, 10, 210))
            g.setColorAt(1, QColor(15, 12, 10, 0))
            p.setBrush(g)
            p.drawEllipse(c, 30, 30)
        if env.slip > 0.15:
            self.wet_floor(p)
        for d in env.debris:
            self.debris(p, d)
        self.draw_trail(p)
        for k, xy in enumerate(self.people_xy):
            self.person(p, xy, k)
        for i, xy in enumerate(self.robot_xy):
            self.robot(p, xy, self.angle[i], ROBOT_COLORS[i], env.water[i])
        self.draw_particles(p, ("fire", "smoke"))
        if not self.reveal:
            self.draw_fog(p)
        self.draw_particles(p, ("water", "steam"))
        self.room_tags(p)
        font = QFont("Segoe UI", 12, QFont.Bold)
        for x, y, life, text, color in self.floating:
            path = QPainterPath()
            path.addText(QPointF(min(max(x - 45, 8), W * C - 150), y), font, text)
            p.setOpacity(min(1, life * 1.6))
            p.strokePath(path, QPen(QColor("#0b0f13"), 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.fillPath(path, QColor(color))
            p.setOpacity(1)
        if self.banner:
            self.draw_banner(p)

    @staticmethod
    def wet_floor(p):
        rnd = random.Random(8)
        p.setPen(Qt.NoPen)
        for x, y in FREE:
            if y in (5, 6) and (x, y) != HYDRANT and rnd.random() < 0.6:
                c = center((x, y))
                p.setBrush(QColor(120, 200, 255, 85))
                p.drawEllipse(c, rnd.randint(14, 26), rnd.randint(8, 14))
                p.setBrush(QColor(255, 255, 255, 110))
                p.drawEllipse(QPointF(c.x() - 5, c.y() - 4), 7, 2)

    @staticmethod
    def debris(p, cell):
        rnd, c = random.Random(cell[0] * 7 + cell[1]), center(cell)
        p.setPen(QPen(QColor("#2a2623"), 1.5))
        for _ in range(16):
            x, y, s = c.x() + rnd.gauss(0, 13), c.y() + rnd.gauss(0, 13), rnd.uniform(8, 17)
            p.setBrush(QColor(rnd.choice(["#6d645c", "#857a70", "#574f49", "#9a8f84"])))
            a0 = rnd.random() * 6
            p.drawPolygon(
                QPolygonF([QPointF(x + s * math.cos(a0 + a), y + s * math.sin(a0 + a)) for a in (0, 1.4, 2.7, 4.3)])
            )
        p.setPen(QPen(QColor("#ffb52e"), 5))
        p.drawLine(QPointF(c.x() - 25, c.y() - 20), QPointF(c.x() + 25, c.y() + 20))
        p.drawLine(QPointF(c.x() - 25, c.y() + 20), QPointF(c.x() + 25, c.y() - 20))

    def draw_trail(self, p):
        for i, cells in enumerate(self.trail):
            color, recent = QColor(ROBOT_COLORS[i]).lighter(140), cells[-28:]
            for k, (a, b) in enumerate(zip(recent, recent[1:])):
                color.setAlpha(int(170 * (k + 1) / len(recent)))
                p.setPen(QPen(color, 4, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(center(a), center(b))

    def person(self, p, xy, k):
        x, y = xy
        bob = math.sin(self.time * 8 + k) * 1.5
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 80))
        p.drawEllipse(QPointF(x + 3, y + 5), 17, 13)
        p.setBrush(QColor(["#3d8f6f", "#8a5bb5", "#b5793c", "#3f78b8", "#b24d6c"][k % 5]))
        p.drawEllipse(QPointF(x, y + bob), 17, 11)
        p.setBrush(QColor("#f0c7a0"))
        p.drawEllipse(QPointF(x, y + bob - 1), 8.5, 8.5)
        p.setBrush(QColor("#3a2a20"))
        p.drawPie(QRectF(x - 8.5, y + bob - 9.5, 17, 17), 0, 180 * 16)

    def robot(self, p, xy, angle, color, water):
        p.save()
        p.translate(*xy)
        p.rotate(angle)
        light = QRadialGradient(QPointF(20, 0), 105)
        light.setColorAt(0, QColor(255, 244, 200, 105))
        light.setColorAt(1, QColor(255, 244, 200, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(light)
        p.drawPie(QRectF(-85, -105, 210, 210), -24 * 16, 48 * 16)
        p.setBrush(QColor(0, 0, 0, 100))
        p.drawRoundedRect(QRectF(-21, -15, 46, 38), 8, 8)
        for wx in (-20, 6):  # yellow hubs like the real car
            for wy in (-23, 14):
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#17191c"))
                p.drawRoundedRect(QRectF(wx, wy, 15, 9), 3, 3)
                p.setPen(QPen(QColor("#4b5158"), 1))
                for s in range(3):
                    t = wx + (self.wheel * 0.4 + s * 5) % 15
                    p.drawLine(QPointF(t, wy + 1), QPointF(t, wy + 8))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#f4c430"))
                p.drawRect(QRectF(wx + 4, wy + (7.5 if wy < 0 else 0), 7, 2))
        body = QLinearGradient(0, -17, 0, 17)
        body.setColorAt(0, QColor(color).lighter(125))
        body.setColorAt(1, QColor(color).darker(125))
        p.setPen(QPen(QColor("#20160f"), 1.5))
        p.setBrush(body)
        p.drawRoundedRect(QRectF(-22, -16, 45, 32), 8, 8)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(20, 26, 32, 210))  # water tank, filled by what is left
        p.drawRoundedRect(QRectF(-18, -9, 17, 18), 4, 4)
        p.setBrush(QColor("#46b4ff"))
        p.drawRoundedRect(QRectF(-16, -7, 13 * water / 2 + 0.1, 14), 3, 3)
        p.setBrush(QColor("#dfe5ea"))  # water cannon
        p.drawEllipse(QPointF(7, 0), 7, 7)
        p.drawRoundedRect(QRectF(7, -2.5, 18, 5), 2, 2)
        p.setBrush(QColor("#fff4c2"))
        for wy in (-11, 11):
            p.drawEllipse(QPointF(21, wy), 2.8, 2.8)
        p.setBrush(QColor("#4aa3ff" if int(self.time * 5) % 2 else "#ffffff"))
        p.drawEllipse(QPointF(-1, -12), 2.5, 2.5)
        p.restore()

    def draw_particles(self, p, kinds):
        p.setPen(Qt.NoPen)
        if "fire" in kinds:
            for room in self.env.fires:
                c, size = center(FIRE_CELLS[room]), 78 + 8 * math.sin(self.time * 11 + room)
                g = QRadialGradient(c, size)
                g.setColorAt(0, QColor(255, 140, 40, 130))
                g.setColorAt(1, QColor(255, 90, 10, 0))
                p.setBrush(g)
                p.drawEllipse(c, size, size)
        for q in self.particles:
            if q.kind not in kinds:
                continue
            age, c = q.life / q.full, QPointF(q.x, q.y)
            if q.kind == "fire":
                color = QColor(255, int(60 + 180 * age), int(20 + 110 * max(0, age - 0.5)), int(230 * age))
                size = q.size * (0.35 + 0.65 * age)
                p.setCompositionMode(QPainter.CompositionMode_Plus)
            elif q.kind == "water":
                color, size = QColor(120, 205, 255, int(230 * age)), q.size
            elif q.kind == "steam":
                color, size = QColor(235, 240, 245, int(90 * age)), q.size * (1.6 - age * 0.6)
            else:
                color, size = QColor(45, 45, 50, int(95 * age)), q.size * (1.7 - age * 0.7)
            edge = QColor(color)
            edge.setAlpha(0)
            g = QRadialGradient(c, size)
            g.setColorAt(0, color)
            g.setColorAt(1, edge)
            p.setBrush(g)
            p.drawEllipse(c, size, size)
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)

    def draw_fog(self, p):
        """Smoke hides every cell the robot cannot see now. Scaling a tiny image gives soft edges."""
        img = QImage(W, H, QImage.Format_ARGB32)
        for k, v in enumerate(self.fog):
            img.setPixelColor(k % W, k // W, QColor(22, 27, 34, int(150 * v)))
        p.drawImage(QRectF(0, 0, W * C, H * C), img.scaled(W * 8, H * 8, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))

    def room_tags(self, p):
        """What the robot believes about each room."""
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        for room, (x, y) in enumerate(((1, 0), (6, 0), (11, 0), (9, 7))):
            b = self.env.belief[room]
            text, color = (
                ("FIRE", "#ff5a36") if b == BURNING else ("CLEAR", "#2fb673") if b == CLEAR else ("UNKNOWN", "#5f6b78")
            )
            r = QRectF(x * C + 2, y * C + 10, 148, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawRoundedRect(r, 11, 11)
            p.setPen(QColor("white"))
            p.drawText(r, Qt.AlignCenter, f"Room {ROOMS[room]}: {text}")

    def draw_banner(self, p):
        if self.banner is None:
            return
        title, detail, good = self.banner
        r = QRectF(W * C / 2 - 215, H * C / 2 - 58, 430, 116)
        p.setPen(QPen(QColor("#2fb673" if good else "#e5482d"), 3))
        p.setBrush(QColor(13, 18, 24, 235))
        p.drawRoundedRect(r, 16, 16)
        p.setPen(QColor("#59e0a0" if good else "#ff8d7a"))
        p.setFont(QFont("Segoe UI", 20, QFont.Black))
        p.drawText(r.adjusted(0, 16, 0, -50), Qt.AlignCenter, title)
        p.setPen(QColor("#dbe3ea"))
        p.setFont(QFont("Segoe UI", 12))
        p.drawText(r.adjusted(0, 58, 0, -12), Qt.AlignCenter, detail)
