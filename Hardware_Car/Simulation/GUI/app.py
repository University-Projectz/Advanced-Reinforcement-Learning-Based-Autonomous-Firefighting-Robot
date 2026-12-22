"""Train the car's Q-table and watch it in 2D or 3D, then save it and export it to the Arduino.

Run:  python Hardware_Car/Simulation/GUI/app.py
- "Train" starts from an empty table and learns while you watch. "Fast train" learns 10,000 steps at once.
- "Save model" keeps the table in models/. "Export to Arduino" writes it to Arduino/rl_car/pretrained.h.
- Click in the 2D view to move the flame. In 3D: drag to turn the camera, wheel to zoom.
"""

import math
import sys
import time
from pathlib import Path

SIMULATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION))
sys.path.insert(0, str(SIMULATION / "Experiments"))

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    ALPHA,
    ALPHA_END,
    EPSILON_MIN,
    EPSILON_START,
    EXPLORE_SHARE,
    FRONT_FAR,
    FRONT_NEAR,
    GOAL_STEPS,
    MODEL_FILE,
    MODELS,
    SEARCH_PHASES,
    SIDE_FAR,
    SIDE_NEAR,
    TEST_MAX_STEPS,
    TEST_SEED,
    TESTS,
    TRAIN_STEPS,
    TRAINING,
)
from Environment.flame_env import ACTION_NAMES, FORWARD, LEFT, N_STATES, NO_FLAME, RIGHT, FireEnv, level
from export_to_arduino import arduino_mismatch, export
from GUI.car_hardware import WHEEL_Z, Car2D, Car3D
from RL_Algorithms import QLearning, RuleBased

TRAIN, TRAINED, RULES = "Train", "Trained model", "Rule-based"
MODE_HELP = {
    TRAIN: "A new Q-table learns while it drives. Every episode is a new space, car and flame.",
    TRAINED: f"The saved table in models/{MODEL_FILE}, without random actions.",
    RULES: "Hand-written if/else rules: the baseline that does not learn.",
}
SPEEDS = [1, 3, 6, 12, 25, 60, 150, 400, 1000]  # steps per second; 3 is about the real car
LEVELS = ["near", "far", "none"]
FAST_STEPS = 10_000

STYLE = """
* { font-family: 'Segoe UI'; color: #e3eaf1; font-size: 13px; }
QWidget#root { background: #0d1218; }
QFrame[card="true"] { background: #161e27; border: 1px solid #243140; border-radius: 12px; }
QLabel[head="true"] { color: #8fa1b3; font-size: 11px; font-weight: 700; }
QLabel#title { font-size: 21px; font-weight: 800; }
QLabel#dim { color: #8fa1b3; font-size: 12px; }
QPushButton { background: #202b37; border: 1px solid #2e3d4d; border-radius: 8px; padding: 7px 10px; }
QPushButton:hover { background: #2a3847; }
QPushButton:checked { background: #23415f; border-color: #4aa8ff; font-weight: 600; }
QPushButton:disabled { color: #566473; }
QPushButton#start { background: #e8602c; border: none; font-size: 15px; font-weight: 700; padding: 10px; }
QPushButton#start:hover { background: #f5743f; }
QPushButton#export { background: #1f4f3a; border-color: #3ecf8e; }
QSlider::groove:horizontal { height: 4px; background: #2e3d4d; border-radius: 2px; }
QSlider::handle:horizontal { width: 16px; margin: -6px 0; border-radius: 8px; background: #ff8a3d; }
QMessageBox { background: #161e27; }
"""


def card(title=None):
    frame = QFrame()
    frame.setProperty("card", True)
    box = QVBoxLayout(frame)
    box.setContentsMargins(14, 12, 14, 12)
    box.setSpacing(8)
    if title:
        box.addWidget(heading(title))
    return frame, box


def heading(text):
    label = QLabel(text.upper())
    label.setProperty("head", True)
    return label


class SensorPanel(QWidget):
    """The three sensor readings. A longer bar means more flame light (a lower reading)."""

    def __init__(self):
        super().__init__()
        self.values: tuple[int, int, int] = (800, 800, 800)
        self.setMinimumHeight(128)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, width = 48, self.width() - 140
        for k, (name, value) in enumerate(zip(("Left", "Front", "Right"), self.values)):
            near, far = (FRONT_NEAR, FRONT_FAR) if k == 1 else (SIDE_NEAR, SIDE_FAR)
            y = 6 + k * 36
            bar = QRectF(left, y + 4, width, 16)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#0d1218"))
            p.drawRoundedRect(bar, 5, 5)
            state = level(value, near, far)
            p.setBrush(QColor(["#ff5a36", "#ff9f40", "#54657a"][state]))
            p.drawRoundedRect(QRectF(bar.x(), bar.y(), width * (1023 - value) / 1023, 16), 5, 5)
            p.setPen(QPen(QColor("#e3eaf1"), 1, Qt.DashLine))
            for mark in (near, far):
                x = left + width * (1023 - mark) / 1023
                p.drawLine(int(x), int(y), int(x), int(y + 24))
            p.setPen(QColor("#8fa1b3"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(QRectF(0, y, left - 8, 24), Qt.AlignRight | Qt.AlignVCenter, name)
            p.setPen(QColor("#e3eaf1"))
            p.drawText(QRectF(left + width + 10, y, 90, 24), Qt.AlignVCenter, f"{value}  {LEVELS[state]}")
        p.setPen(QColor("#8fa1b3"))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(0, 110, self.width(), 16), Qt.AlignCenter, "Dashed lines: the far and near thresholds")


class ValuePanel(QWidget):
    """The Q-value of every action in the current state; the chosen action is highlighted."""

    def __init__(self):
        super().__init__()
        self.values: np.ndarray = np.zeros(4)
        self.action = 0
        self.setMinimumHeight(118)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        values = self.values
        low, high = min(0.0, values.min()), max(1e-9, values.max())
        span = high - low or 1
        zero = 92 - 74 * (0 - low) / span
        w = self.width() / 4
        for k, (name, v) in enumerate(zip(ACTION_NAMES, values)):
            x = k * w + w * 0.2
            top = 92 - 74 * (v - low) / span
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ff8a3d" if k == self.action else "#54657a"))
            p.drawRoundedRect(QRectF(x, min(top, zero), w * 0.6, max(2, abs(zero - top))), 3, 3)
            p.setPen(QColor("#e3eaf1"))
            p.setFont(QFont("Segoe UI", 9, QFont.Bold if k == self.action else QFont.Normal))
            p.drawText(QRectF(k * w, 96, w, 18), Qt.AlignCenter, name)
            p.setPen(QColor("#8fa1b3"))
            p.drawText(QRectF(k * w, 0, w, 16), Qt.AlignCenter, f"{v:.1f}")


class Chart(QWidget):
    """How often the car found the flame, over the last 20 episodes."""

    def __init__(self):
        super().__init__()
        self.found = []
        self.setMinimumHeight(140)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(34, 8, self.width() - 44, self.height() - 30)
        p.setPen(QPen(QColor("#243140"), 1))
        p.setFont(QFont("Segoe UI", 8))
        for pct in (0, 50, 100):
            y = r.bottom() - r.height() * pct / 100
            p.drawLine(int(r.left()), int(y), int(r.right()), int(y))
            p.setPen(QColor("#8fa1b3"))
            p.drawText(QRectF(0, y - 8, 30, 16), Qt.AlignRight | Qt.AlignVCenter, f"{pct}%")
            p.setPen(QPen(QColor("#243140"), 1))
        found = np.array(self.found, float)
        if len(found) < 2:
            p.setPen(QColor("#8fa1b3"))
            p.drawText(r, Qt.AlignCenter, "Finish a few episodes to see the curve")
            return
        window = min(20, len(found))
        rate = np.convolve(found, np.ones(window) / window, "valid") * 100
        step = r.width() / max(1, len(rate) - 1)
        line = QPolygonF([QPointF(r.left() + k * step, r.bottom() - r.height() * v / 100) for k, v in enumerate(rate)])
        p.setPen(QPen(QColor("#3ecf8e"), 2))
        p.drawPolyline(line)
        p.setPen(QColor("#8fa1b3"))
        p.drawText(
            QRectF(r.left(), r.bottom() + 4, r.width(), 16),
            Qt.AlignCenter,
            f"{len(found)} episodes   (last 20: {rate[-1]:.0f}% found the flame)",
        )


class CarApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Flame-following car: Q-Learning training")
        self.setStyleSheet(STYLE)
        self.resize(1480, 860)
        self.mode, self.test, self.running = TRAIN, "normal", False
        self.env: FireEnv = None  # type: ignore[assignment]  # set_mode() makes it before anything is drawn
        self.trail, self.banner, self.banner_left = [], None, 0.0
        self.show_cones, self.time, self.budget, self.frac = True, 0.0, 0.0, 1.0
        self.learner, self.learned = QLearning(seed=0), 0
        self.train_env = FireEnv(TRAINING)
        self.train_env.reset(seed=1)
        self.rules, self.trained = RuleBased(), self.load_trained()
        self.found, self.steps_to_flame, self.episode = [], [], 0
        self.prev = self.cur = (0.0, 0.0, 0.0)
        self.wheels_prev = self.wheels = (0.0, 0.0)
        self.last_action, self.last_reward, self.ep_return = None, 0.0, 0.0
        self.build()
        self.set_mode(TRAIN)
        self.last = time.perf_counter()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    # ---------- layout ----------
    def build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)
        root.addWidget(self.left_side(), 0)
        root.addWidget(self.middle(), 1)
        root.addWidget(self.right_side(), 0)

    def left_side(self):
        side = QWidget()
        side.setFixedWidth(270)
        box = QVBoxLayout(side)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)
        title = QLabel("Flame Car RL")
        title.setObjectName("title")
        box.addWidget(title)
        sub = QLabel("Train the Q-table here, then put it on the real car.")
        sub.setObjectName("dim")
        sub.setWordWrap(True)
        box.addWidget(sub)

        frame, b = card("Mode")
        self.mode_buttons = QButtonGroup(self)
        for name in (TRAIN, TRAINED, RULES):
            button = self.toggle(name)
            button.clicked.connect(lambda _, n=name: self.set_mode(n))
            self.mode_buttons.addButton(button)
            b.addWidget(button)
            if name == TRAINED and self.trained is None:
                button.setEnabled(False)
                button.setToolTip("No saved model for this state design yet: train and press Save model.")
        self.help = QLabel()
        self.help.setObjectName("dim")
        self.help.setWordWrap(True)
        b.addWidget(self.help)
        box.addWidget(frame)

        frame, b = card("Test space")
        row = QHBoxLayout()
        self.test_buttons = QButtonGroup(self)
        for name in TESTS:
            button = self.toggle(name.capitalize())
            button.setChecked(name == self.test)
            button.clicked.connect(lambda _, n=name: self.set_test(n))
            self.test_buttons.addButton(button)
            row.addWidget(button)
        b.addLayout(row)
        self.test_note = QLabel("Hard: weak flame, more noise and slip, and a fake IR lamp.")
        self.test_note.setObjectName("dim")
        self.test_note.setWordWrap(True)
        b.addWidget(self.test_note)
        box.addWidget(frame)

        frame, b = card("Run")
        self.start = QPushButton("Start")
        self.start.setObjectName("start")
        self.start.clicked.connect(self.toggle_run)
        b.addWidget(self.start)
        row = QHBoxLayout()
        for text, slot in (("Step", self.one_step), ("New episode", self.new_episode)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        b.addLayout(row)
        self.speed_label = QLabel()
        b.addWidget(self.speed_label)
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(0, len(SPEEDS) - 1)
        self.speed.setValue(2)
        self.speed.valueChanged.connect(self.show_speed)
        b.addWidget(self.speed)
        self.show_speed()
        box.addWidget(frame)

        frame, b = card("Training")
        self.fast = QPushButton(f"Fast train  +{FAST_STEPS:,} steps")
        self.fast.clicked.connect(self.fast_train)
        b.addWidget(self.fast)
        self.restart = QPushButton("Start learning again")
        self.restart.clicked.connect(self.restart_learning)
        b.addWidget(self.restart)
        save = QPushButton("Save model")
        save.clicked.connect(self.save_model)
        b.addWidget(save)
        export_button = QPushButton("Export to Arduino")
        export_button.setObjectName("export")
        export_button.clicked.connect(self.export_model)
        b.addWidget(export_button)
        box.addWidget(frame)
        box.addStretch(1)
        return side

    def middle(self):
        frame, b = card()
        row = QHBoxLayout()
        self.view_buttons = QButtonGroup(self)
        for k, name in enumerate(("3D", "2D")):
            button = self.toggle(name)
            button.setChecked(k == 0)
            button.setFixedWidth(70)
            button.clicked.connect(lambda _, k=k: self.set_view(k))
            self.view_buttons.addButton(button)
            row.addWidget(button)
        self.follow = QCheckBox("Follow the car")
        self.follow.toggled.connect(lambda on: setattr(self.view3d, "follow", on))
        row.addWidget(self.follow)
        cones = QCheckBox("Sensor cones")
        cones.setChecked(True)
        cones.toggled.connect(lambda on: setattr(self, "show_cones", on))
        row.addWidget(cones)
        row.addStretch(1)
        self.status = QLabel()
        self.status.setObjectName("dim")
        row.addWidget(self.status)
        b.addLayout(row)
        self.views = QStackedWidget()
        self.view3d, self.view2d = Car3D(self), Car2D(self)
        self.views.addWidget(self.view3d)
        self.views.addWidget(self.view2d)
        b.addWidget(self.views, 1)
        return frame

    def right_side(self):
        side = QWidget()
        side.setFixedWidth(330)
        box = QVBoxLayout(side)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)
        frame, b = card("Flame sensors")
        self.sensor_panel = SensorPanel()
        b.addWidget(self.sensor_panel)
        box.addWidget(frame)
        frame, b = card("State")
        self.state_label = QLabel()
        self.state_label.setWordWrap(True)
        b.addWidget(self.state_label)
        box.addWidget(frame)
        frame, b = card("Q-values of this state")
        self.value_panel = ValuePanel()
        b.addWidget(self.value_panel)
        box.addWidget(frame)
        frame, b = card("Results")
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        b.addWidget(self.stats)
        self.chart = Chart()
        b.addWidget(self.chart)
        box.addWidget(frame)
        box.addStretch(1)
        return side

    @staticmethod
    def toggle(text):
        button = QPushButton(text)
        button.setCheckable(True)
        return button

    # ---------- what the views ask for ----------
    def pose(self):
        f = self.frac
        (x0, y0, h0), (x1, y1, h1) = self.prev, self.cur
        turn = math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
        return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, h0 + turn * f

    def wheel_turns(self):
        f = self.frac
        return tuple(a + (b - a) * f for a, b in zip(self.wheels_prev, self.wheels))

    def sensor_levels(self):
        env = self.env
        return (
            level(env.left, SIDE_NEAR, SIDE_FAR),
            level(env.front, FRONT_NEAR, FRONT_FAR),
            level(env.right, SIDE_NEAR, SIDE_FAR),
        )

    def move_flame(self, x, y):
        env = self.env
        env.fx, env.fy = x, y
        env.goal_steps = env.lost_steps = env.steps = 0
        env.read_sensors()
        self.state, self.banner = env.state(), None
        self.trail = [(env.x, env.y)]

    # ---------- controls ----------
    def set_mode(self, mode):
        self.mode = mode
        for button in self.mode_buttons.buttons():
            button.setChecked(button.text() == mode)
        self.help.setText(MODE_HELP[mode])
        for button in self.test_buttons.buttons():
            button.setEnabled(mode != TRAIN)
        self.test_note.setVisible(mode != TRAIN)
        self.fast.setEnabled(mode == TRAIN)
        self.restart.setEnabled(mode == TRAIN)
        self.found, self.steps_to_flame, self.episode = [], [], 0
        self.env = FireEnv(TRAINING if mode == TRAIN else TESTS[self.test])
        self.env.reset(seed=0)
        self.new_episode()

    def set_test(self, test):
        self.test = test
        for button in self.test_buttons.buttons():
            button.setChecked(button.text().lower() == test)
        self.set_mode(self.mode)

    def set_view(self, k):
        self.views.setCurrentIndex(k)
        for n, button in enumerate(self.view_buttons.buttons()):
            button.setChecked(n == k)

    def show_speed(self):
        rate = SPEEDS[self.speed.value()]
        self.speed_label.setText(f"Speed: {rate} steps/s" + ("  (about the real car)" if rate == 3 else ""))

    def toggle_run(self):
        self.running = not self.running
        self.start.setText("Pause" if self.running else "Start")

    def one_step(self):
        if self.running:
            self.toggle_run()
        if self.banner:
            self.banner = None
            self.new_episode()
        else:
            self.do_step()
            self.frac = 1.0

    def agent(self):
        return {TRAIN: self.learner, TRAINED: self.trained, RULES: self.rules}[self.mode]

    def load_trained(self):
        path = MODELS / MODEL_FILE
        if path.exists():
            table = np.load(path)
            if table.shape == (N_STATES, 4):
                agent = QLearning()
                agent.q = table
                return agent
        return None

    def restart_learning(self):
        self.learner, self.learned = QLearning(seed=int(time.time()) % 10_000), 0
        self.set_mode(TRAIN)

    def schedule(self):
        """The same epsilon and alpha schedule as Experiments/train.py."""
        share = min(1.0, self.learned / TRAIN_STEPS)
        self.learner.epsilon = max(EPSILON_MIN, EPSILON_START + (EPSILON_MIN - EPSILON_START) * share / EXPLORE_SHARE)
        self.learner.alpha = ALPHA + (ALPHA_END - ALPHA) * share

    def fast_train(self):
        """Learn FAST_STEPS steps without drawing, in a second copy of the training space."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        env, agent = self.train_env, self.learner
        s = env.state()
        for _ in range(FAST_STEPS):
            self.schedule()
            a = agent.choose_action(s)
            s2, r, _, truncated, _ = env.step(a)
            agent.learn(s, a, r, s2)
            self.learned += 1
            s = s2
            if truncated:
                self.found.append(env.goal_steps >= GOAL_STEPS)
                s, _ = env.reset()
        QApplication.restoreOverrideCursor()
        self.new_episode()

    def save_model(self):
        path = MODELS / MODEL_FILE
        if self.learned == 0:
            QMessageBox.information(self, "Save model", "Train first: the table is still empty.")
            return
        answer = QMessageBox.question(
            self,
            "Save model",
            f"Replace {path.relative_to(SIMULATION.parent)} with the table trained here ({self.learned:,} steps)?",
        )
        if answer == QMessageBox.Yes:
            MODELS.mkdir(exist_ok=True)
            self.learner.save(path)
            self.trained = self.load_trained()
            for button in self.mode_buttons.buttons():
                button.setEnabled(True)

    def export_model(self):
        path = MODELS / MODEL_FILE
        if self.trained is None:
            QMessageBox.information(self, "Export to Arduino", "Save a model first.")
            return
        problem = arduino_mismatch()
        if problem:
            QMessageBox.warning(self, "Export to Arduino", f"{problem}\nMake them the same first, then export.")
            return
        answer = QMessageBox.question(
            self,
            "Export to Arduino",
            f"Write the saved model ({path.name}) to Arduino/rl_car/pretrained.h?\n"
            "Upload the sketch again to put it on the car.",
        )
        if answer == QMessageBox.Yes:
            written = export(self.trained.q)
            QMessageBox.information(self, "Export to Arduino", f"Saved {written.relative_to(SIMULATION.parent)}")

    # ---------- the simulation ----------
    def new_episode(self):
        env = self.env
        seed = None if self.mode == TRAIN else TEST_SEED + self.episode
        self.state, _ = env.reset(seed=seed)
        self.episode += 1
        self.prev = self.cur = (env.x, env.y, env.heading)
        self.wheels_prev = self.wheels = (0.0, 0.0)
        self.trail, self.banner, self.ep_return, self.last_action = [(env.x, env.y)], None, 0.0, None

    def do_step(self):
        env, agent, s = self.env, self.agent(), self.state
        if self.mode == TRAIN:
            self.schedule()
            a = agent.choose_action(s)
        else:
            a = agent.best_action(s)
        self.prev = (env.x, env.y, env.heading)
        before = env.heading
        s2, r, _, truncated, _ = env.step(a)
        if self.mode == TRAIN:
            agent.learn(s, a, r, s2)
            self.learned += 1
        self.cur = (env.x, env.y, env.heading)
        left, right = self.wheels_prev = self.wheels
        if a == FORWARD:
            moved = math.dist(self.prev[:2], self.cur[:2])
            left, right = left + moved, right + moved
        elif a in (LEFT, RIGHT):
            turned = (env.heading - before) * WHEEL_Z
            left, right = left - turned, right + turned
        self.wheels = (left, right)
        self.state, self.last_action, self.last_reward = s2, a, r
        self.ep_return += r
        self.trail.append((env.x, env.y))
        if self.mode == TRAIN:
            if truncated:
                self.finish(env.goal_steps >= GOAL_STEPS)
        elif env.at_goal():
            self.finish(True)
        elif env.steps >= TEST_MAX_STEPS:
            self.finish(False)

    def finish(self, found):
        self.found.append(found)
        if found:
            self.steps_to_flame.append(self.env.steps)
        self.banner = ("FOUND THE FLAME", "#3ecf8e") if found else ("NOT FOUND", "#ff5a36")
        self.banner_left = 1.0 if SPEEDS[self.speed.value()] <= 60 else 0.15

    def tick(self):
        now = time.perf_counter()
        dt, self.last = min(0.1, now - self.last), now
        self.time += dt
        rate = SPEEDS[self.speed.value()]
        if self.running:
            if self.banner:
                self.banner_left -= dt
                if self.banner_left <= 0:
                    self.new_episode()
            else:
                self.budget += rate * dt
                while self.budget >= 1 and not self.banner:
                    self.budget -= 1
                    self.do_step()
                if self.banner:
                    self.budget = 0.0
            self.frac = min(1.0, self.budget) if rate <= 25 and not self.banner else 1.0
        self.refresh()

    def refresh(self):
        env = self.env
        self.views.currentWidget().update()
        self.sensor_panel.values = (env.left, env.front, env.right)
        self.sensor_panel.update()
        s = self.state
        if s < NO_FLAME:
            left, front, right = s // 9, s // 3 % 3, s % 3
            text = f"<b>State {s}</b>: left {LEVELS[left]}, front {LEVELS[front]}, right {LEVELS[right]}"
        elif SEARCH_PHASES:
            text = f"<b>State {s}</b>: no flame, searching (phase {s - NO_FLAME + 1} of {SEARCH_PHASES})"
        else:
            text = f"<b>State {s}</b>: no flame, last turn {'left' if s == NO_FLAME + 1 else 'right'}"
        if env.at_goal():
            text += f"<br><span style='color:#3ecf8e'>At the flame (front sensor below {FRONT_NEAR})</span>"
        self.state_label.setText(text)
        agent = self.agent()
        if isinstance(agent, QLearning):
            self.value_panel.values = agent.q[s].copy()
        else:
            self.value_panel.values = np.eye(4)[agent.best_action(s)]
        self.value_panel.action = agent.best_action(s)
        self.value_panel.update()
        lines = [f"Episodes: {len(self.found)}"]
        if self.found:
            lines.append(f"Found the flame: {100 * np.mean(self.found):.0f}%")
        if self.steps_to_flame:
            lines.append(f"Steps to the flame: {np.mean(self.steps_to_flame):.0f} on average")
        if self.mode == TRAIN:
            lines.append(
                f"Learned: {self.learned:,} of {TRAIN_STEPS:,} steps   "
                f"(random actions {100 * self.learner.epsilon:.0f}%)"
            )
        self.stats.setText("<br>".join(lines))
        self.chart.found = self.found
        self.chart.update()
        action = ACTION_NAMES[self.last_action] if self.last_action is not None else "-"
        self.status.setText(
            f"Episode {self.episode}   step {env.steps}   action {action}   "
            f"reward {self.last_reward:+.0f}   total {self.ep_return:+.0f}"
        )


def main():
    app = QApplication(sys.argv)
    window = CarApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
