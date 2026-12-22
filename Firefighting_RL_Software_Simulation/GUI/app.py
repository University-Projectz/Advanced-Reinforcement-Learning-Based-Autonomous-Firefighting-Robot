"""Advanced RL-Based Autonomous Firefighting Robot: the main program. Uses the saved models, no training needed.

Run:  python Firefighting_RL_Software_Simulation/GUI/app.py
"""

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Firefighting_RL_Software_Simulation"))
for bonus in ("Online_RL", "Adaptive_Environment", "Multi_Agent_RL"):
    sys.path.insert(0, str(ROOT / "Bonus" / bonus))

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from adaptive import LEVELS, Difficulty
from config import MODELS
from Environment.building import ACTIONS, CORRIDOR, DOORS, MAX_WATER, ROOMS
from Environment.rescue_env import FireRescueEnv
from GUI.scene import ROBOT_COLORS, Scene
from GUI.scene3d import Scene3D
from multi_agent import load_team
from online_rl import OnlineAgent, play
from RL_Algorithms import ALGORITHMS, Ensemble, preferences

MODES = ["Single robot", "Two robots", "Online RL", "Adaptive", "Learn from zero"]
LEARNING = ("Online RL", "Learn from zero")  # modes where the robot learns while it drives
MODE_HELP = {
    "Single robot": "One robot searches the building with the agent you choose.",
    "Two robots": "Two Q-learning robots work together. Each one sees what the other discovers.",
    "Online RL": "Q-Learning keeps updating its table while it drives. Change the building, then fast-forward.",
    "Learn from zero": "The table starts empty, so the first drive is random. Train, then watch it drive again.",
    "Adaptive": "Every 10 episodes: 80% success makes it harder, 50% or less makes it easier.",
}
BELIEF = ["?", "fire", "clear"]
ARROWS = ["↑", "↓", "←", "→", "✹"]
COLORS = {
    "Q-Learning": "#4aa8ff",
    "SARSA": "#b58cff",
    "Double DQN": "#3ecf8e",
    "Ensemble": "#ff8a3d",
    "Robot 1": ROBOT_COLORS[0],
    "Robot 2": ROBOT_COLORS[1],
    "Online Q-Learning": "#ff8a3d",
    "Fixed policy": "#8a97a5",
    "Beginner": "#ff8a3d",
}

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
QPushButton[event="true"]:checked { background: #5a3a14; border-color: #ffb02e; }
QProgressBar { background: #0d1218; border: none; border-radius: 5px; height: 10px; }
QProgressBar::chunk { border-radius: 5px; background: #3ecf8e; }
QProgressBar#water::chunk { background: #46b4ff; }
QSlider::groove:horizontal { height: 4px; background: #2e3d4d; border-radius: 2px; }
QSlider::handle:horizontal { width: 16px; margin: -6px 0; border-radius: 8px; background: #ff8a3d; }
QSpinBox { background: #0d1218; border: 1px solid #2e3d4d; border-radius: 6px; padding: 4px; }
QTableWidget { background: #161e27; border: none; gridline-color: #243140; font-size: 12px; }
QHeaderView::section { background: #161e27; color: #8fa1b3; border: none; padding: 4px; font-size: 11px; }
"""


class DecisionPanel(QWidget):
    """One row per agent: what it suggests and how sure it is about each action."""

    def __init__(self):
        super().__init__()
        self.rows, self.final, self.note = [], "", ""
        self.setMinimumHeight(292)

    def show_rows(self, rows, final, note):
        self.rows, self.final, self.note = rows, final, note  # rows: (name, preferences, action, is_active)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, row_h = self.width(), 54
        bars = QRectF(w - 150, 0, 150, 0)
        p.setFont(QFont("Segoe UI", 11))
        p.setPen(QColor("#8fa1b3"))
        for k, arrow in enumerate(ARROWS):
            p.drawText(QRectF(bars.x() + k * 30, 0, 26, 18), Qt.AlignCenter, arrow)
        for n, (name, values, action, active) in enumerate(self.rows):
            y, color = 20 + n * row_h, QColor(COLORS[name])
            back = QColor(color)
            back.setAlpha(50 if active else 14)
            p.setPen(QPen(color, 1.6) if active else Qt.NoPen)
            p.setBrush(back)
            p.drawRoundedRect(QRectF(1, y, w - 2, row_h - 6), 8, 8)
            p.setPen(color)
            p.setFont(QFont("Segoe UI", 10, QFont.Bold))
            p.drawText(QRectF(10, y + 4, 150, 20), Qt.AlignVCenter, name)
            p.setPen(QColor("#e3eaf1"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(
                QRectF(10, y + 23, 150, 20),
                Qt.AlignVCenter,
                f"{ARROWS[action]}  {ACTIONS[action]}   {100 * values[action]:.0f}%",
            )
            p.setPen(Qt.NoPen)
            for k, v in enumerate(values):
                box = QRectF(bars.x() + k * 30 + 3, y + 5, 20, row_h - 16)
                p.setBrush(QColor("#0d1218"))
                p.drawRoundedRect(box, 3, 3)
                p.setBrush(color if k == action else QColor("#54657a"))
                height = max(2.0, box.height() * float(v))
                p.drawRoundedRect(QRectF(box.x(), box.bottom() - height, box.width(), height), 3, 3)
        y = 20 + len(self.rows) * row_h
        p.setPen(QColor("#ffffff"))
        p.setFont(QFont("Segoe UI", 13, QFont.Bold))
        p.drawText(QRectF(4, y, w - 8, 26), Qt.AlignVCenter, self.final)
        p.setPen(QColor("#8fa1b3"))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(4, y + 25, w - 8, 20), Qt.AlignVCenter, self.note)


class Chart(QWidget):
    """Small line chart for success % or difficulty level."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(128)
        self.series, self.top, self.caption = {}, 100, ""

    def show_series(self, series, top, caption):
        self.series, self.top, self.caption = series, top, caption
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        box = QRectF(30, 22, self.width() - 38, self.height() - 42)
        p.setFont(QFont("Segoe UI", 8))
        for part in (0, 0.5, 1):
            y = box.bottom() - part * box.height()
            p.setPen(QColor("#243140"))
            p.drawLine(QPointF(box.x(), y), QPointF(box.right(), y))
            p.setPen(QColor("#8fa1b3"))
            p.drawText(QRectF(0, y - 8, 26, 16), Qt.AlignRight | Qt.AlignVCenter, f"{self.top * part:g}")
        p.drawText(QRectF(box.x(), box.bottom() + 3, box.width(), 16), Qt.AlignCenter, self.caption)
        x = box.x()
        for name, data in self.series.items():
            color = QColor(COLORS.get(name, "#ff8a3d"))
            p.setPen(color)
            p.drawText(QPointF(x, 13), f"● {name}")
            x += 130
            if len(data) > 1:
                step = box.width() / (len(data) - 1)
                p.setPen(QPen(color, 2))
                p.drawPolyline(
                    QPolygonF(
                        [
                            QPointF(box.x() + i * step, box.bottom() - v / self.top * box.height())
                            for i, v in enumerate(data)
                        ]
                    )
                )
            elif data:
                p.setBrush(color)
                p.drawEllipse(QPointF(box.x(), box.bottom() - data[0] / self.top * box.height()), 3, 3)


class Beginner(OnlineAgent):
    """Q-Learning with an empty table. It explores less as it gets more episodes."""

    name = "Beginner"

    def __init__(self):
        super().__init__(epsilon=1.0, alpha=0.4)
        self.q[:] = 0
        self.episodes = 0

    def episode_done(self):
        self.episodes += 1
        self.epsilon = max(0.02, 1 - self.episodes / 15_000)
        self.alpha = max(0.1, 0.4 * (1 - self.episodes / 30_000))


def card(title=None):
    frame = QFrame()
    frame.setProperty("card", True)
    box = QVBoxLayout(frame)
    box.setContentsMargins(12, 10, 12, 10)
    box.setSpacing(7)
    if title:
        box.addWidget(heading(title))
    return frame, box


def heading(text):
    label = QLabel(text.upper())
    label.setProperty("head", True)
    return label


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Advanced RL-Based Autonomous Firefighting Robot")
        self.setStyleSheet(STYLE)
        trained = [cls().load(MODELS / cls.file) for cls in ALGORITHMS]
        self.trained = {a.name: a for a in trained}
        self.ensemble = Ensemble(trained)
        self.team, self.online = load_team(), OnlineAgent()
        self.mode, self.agent_name, self.running, self.queue = MODES[0], "Ensemble", False, []
        self.fast = 0  # online episodes still to fast-forward
        self.build()
        self.difficulty, self.levels = Difficulty(), [1]
        self.history = {"Online Q-Learning": [], "Fixed policy": []}
        self.blocks = [[], []]
        self.since_step, self.wait, self.last_time = 0.0, 0.0, time.perf_counter()
        self.new_episode()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(25)

    # ---------- layout ----------
    def build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addLayout(self.left_side())
        root.addLayout(self.middle(), 1)
        root.addLayout(self.right_side())

    def left_side(self):
        side = QVBoxLayout()
        side.setSpacing(10)
        title = QLabel("🔥 Advanced RL-Based<br><span style='font-size:15px'>Autonomous Firefighting Robot</span>")
        title.setObjectName("title")
        side.addWidget(title)

        frame, box = card("Mode")
        grid, self.mode_buttons = QGridLayout(), QButtonGroup(self)
        for k, name in enumerate(MODES):
            b = self.toggle(name)
            b.clicked.connect(lambda _, n=name: self.set_mode(n))
            self.mode_buttons.addButton(b)
            grid.addWidget(b, k // 2, k % 2, 1, 2 if k == 4 else 1)
        self.mode_buttons.buttons()[0].setChecked(True)
        box.addLayout(grid)
        self.help = QLabel(MODE_HELP[self.mode])
        self.help.setObjectName("dim")
        self.help.setWordWrap(True)
        box.addWidget(self.help)
        side.addWidget(frame)

        frame, box = card("Agent")
        grid, self.agent_buttons = QGridLayout(), QButtonGroup(self)
        for k, name in enumerate([*self.trained, "Ensemble"]):
            b = self.toggle(name)
            b.setChecked(name == self.agent_name)
            b.clicked.connect(lambda _, n=name: self.set_agent(n))
            self.agent_buttons.addButton(b)
            grid.addWidget(b, k // 2, k % 2)
        box.addLayout(grid)
        self.compare = QPushButton("Run all from the same start")
        self.compare.clicked.connect(self.run_all)
        box.addWidget(self.compare)
        side.addWidget(frame)

        frame, box = card("Controls")
        self.start = QPushButton("▶  Start")
        self.start.setObjectName("start")
        self.start.clicked.connect(self.toggle_run)
        box.addWidget(self.start)
        row = QHBoxLayout()
        for text, action in (("Step", self.one_step), ("Reset", self.reset), ("New setup", self.new_setup)):
            b = QPushButton(text)
            b.clicked.connect(action)
            row.addWidget(b)
        box.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Setup no."))
        self.seed = QSpinBox()
        self.seed.setRange(1, 9999)
        self.seed.setValue(7)
        self.seed.valueChanged.connect(self.reset)
        row.addWidget(self.seed)
        row.addWidget(QLabel("Speed"))
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(1, 20)
        self.speed.setValue(4)
        row.addWidget(self.speed, 1)
        box.addLayout(row)
        self.reveal = QCheckBox("Hide the smoke (for the viewer only)")
        self.reveal.toggled.connect(lambda on: setattr(self.scene, "reveal", on))
        self.reveal.setStyleSheet("font-size: 11px;")
        box.addWidget(self.reveal)
        side.addWidget(frame)

        frame, box = card("Change the environment")
        grid, self.changes = QGridLayout(), {}
        for k, name in enumerate(["Blocked door", "Small tank", "Heavy smoke", "Wet floor", "Crowded"]):
            b = self.toggle(name)
            b.setProperty("event", True)
            b.clicked.connect(self.apply_changes)
            self.changes[name] = b
            grid.addWidget(b, k // 2, k % 2)
        self.fire_button = QPushButton("🔥 New fire")
        self.fire_button.clicked.connect(self.new_fire)
        grid.addWidget(self.fire_button, 2, 1)
        box.addLayout(grid)
        side.addWidget(frame)
        side.addStretch()
        holder = QVBoxLayout()
        wrap = QWidget()
        wrap.setFixedWidth(300)
        wrap.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.addWidget(wrap)
        return holder

    def middle(self):
        box = QVBoxLayout()
        box.setSpacing(10)
        row, self.view_buttons = QHBoxLayout(), QButtonGroup(self)
        for k, name in enumerate(("2D map", "3D view", "3D follow robot")):
            b = self.toggle(name)
            b.setChecked(k == 0)
            b.clicked.connect(lambda _, n=k: self.set_view(n))
            self.view_buttons.addButton(b)
            row.addWidget(b)
        box.addLayout(row)
        self.scene = Scene()
        self.scene3d = Scene3D(self.scene)
        self.views = QStackedWidget()
        self.views.addWidget(self.scene)
        self.views.addWidget(self.scene3d)
        box.addWidget(self.views, 1)
        frame, status = card()
        row = QHBoxLayout()
        row.setSpacing(18)
        self.numbers = {}
        for name in ("Steps", "Total reward", "Fires left"):
            cell, value = QVBoxLayout(), QLabel("0")
            value.setStyleSheet("font-size: 20px; font-weight: 700;")
            cell.addWidget(heading(name))
            cell.addWidget(value)
            self.numbers[name] = value
            row.addLayout(cell)
        self.bars = {}
        for name in ("Battery", "Water"):
            cell, bar, text = QVBoxLayout(), QProgressBar(), heading(name)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            if name == "Water":
                bar.setObjectName("water")
            cell.addWidget(text)
            cell.addWidget(bar)
            self.bars[name] = (text, bar)
            row.addLayout(cell, 1)
        status.addLayout(row)
        box.addWidget(frame)
        return box

    def right_side(self):
        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(10)
        frame, box = card("Live decision panel")
        self.panel = DecisionPanel()
        box.addWidget(self.panel)
        side.addWidget(frame)

        frame, box = card("Last transition")
        self.transition = QLabel("Press Start")
        self.transition.setWordWrap(True)
        self.transition.setMinimumHeight(74)
        self.transition.setAlignment(Qt.AlignTop)
        box.addWidget(self.transition)
        side.addWidget(frame)

        self.chart_card, box = card("Progress")
        self.chart = Chart()
        box.addWidget(self.chart)
        self.forward = QPushButton("⏩  Keep learning for 1000 episodes")
        self.forward.clicked.connect(self.fast_forward)
        box.addWidget(self.forward)
        side.addWidget(self.chart_card)
        self.chart_card.hide()

        frame, box = card("Finished episodes")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Agent", "Setup", "Result", "Reward", "Steps"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        box.addWidget(self.table)
        side.addWidget(frame, 1)
        wrap = QWidget()
        wrap.setFixedWidth(370)
        wrap.setLayout(side)
        holder = QVBoxLayout()
        holder.addWidget(wrap)
        return holder

    @staticmethod
    def toggle(text):
        b = QPushButton(text)
        b.setCheckable(True)
        return b

    # ---------- choices ----------
    def set_view(self, k):
        self.views.setCurrentIndex(min(k, 1))
        self.scene3d.follow = k == 2
        self.view_buttons.buttons()[k].setChecked(True)

    def set_mode(self, mode):
        self.mode, self.queue, self.fast = mode, [], 0
        for b in self.mode_buttons.buttons():
            b.setChecked(b.text() == mode)
        self.set_running(False)
        self.help.setText(MODE_HELP[mode])
        single = mode in ("Single robot", "Adaptive")
        for b in self.agent_buttons.buttons():
            b.setEnabled(single)
        self.compare.setEnabled(mode == "Single robot")
        self.chart_card.setVisible(mode in (*LEARNING, "Adaptive"))
        self.forward.setVisible(mode in LEARNING)
        for b in self.changes.values():  # in adaptive mode the program sets the difficulty
            b.setEnabled(mode != "Adaptive")
            if mode == "Adaptive":
                b.setChecked(False)
        if mode in LEARNING:
            self.online = OnlineAgent() if mode == "Online RL" else Beginner()
            self.history = {self.online.name: [], "Fixed policy": []}
            self.blocks = [[], []]
        if mode == "Adaptive":
            self.difficulty, self.levels = Difficulty(), [1]
        self.new_episode()

    def set_agent(self, name):
        self.queue = []
        self.set_running(False)
        self.use_agent(name)

    def run_all(self):
        self.queue = [*self.trained, "Ensemble"]
        self.next_in_queue()

    def next_in_queue(self):
        self.use_agent(self.queue.pop(0))
        self.set_running(True)

    def use_agent(self, name):
        self.agent_name = name
        for b in self.agent_buttons.buttons():
            b.setChecked(b.text() == name)
        self.new_episode()

    def set_running(self, on):
        self.running = on
        self.start.setText("⏸  Pause" if on else "▶  Start")

    def toggle_run(self):
        if self.env.done and not self.running:
            self.new_episode()
        self.set_running(not self.running)

    def reset(self):
        self.queue, self.fast = [], 0
        self.set_running(False)
        self.new_episode()

    def new_setup(self):
        self.seed.setValue(random.randint(1, 9999))

    def one_step(self):
        self.set_running(False)
        if self.env.done:
            self.new_episode()
        else:
            self.step()

    # ---------- environment ----------
    def settings(self):
        if self.mode == "Adaptive":
            return dict(self.difficulty.settings())
        on = {name for name, b in self.changes.items() if b.isChecked()}
        return {
            "capacity": 1 if "Small tank" in on else MAX_WATER,
            "sight": 1 if "Heavy smoke" in on else 4,
            "slip": 0.3 if "Wet floor" in on else 0.1,
            "people": 5 if "Crowded" in on else 2,
            "debris": [DOORS[0]] if "Blocked door" in on else [],
        }

    def new_episode(self):
        self.env = FireRescueEnv(robots=2 if self.mode == "Two robots" else 1, observation="table", **self.settings())
        self.env.reset(seed=self.seed.value())
        self.total = [0.0] * self.env.n_robots
        self.since_step = self.wait = 0.0
        self.scene.env = self.env
        self.scene.reset_visuals()
        self.transition.setText("Press Start")
        self.decide()
        self.refresh()

    def apply_changes(self):
        """The switches work in the middle of an episode too."""
        env, s = self.env, self.settings()
        env.capacity, env.sight, env.slip, env.people = s["capacity"], s["sight"], s["slip"], s["people"]
        env.water = [min(w, env.capacity) for w in env.water]
        env.debris = {d for d in s["debris"] if d not in env.pos}
        taken = env.pos + [w[0] for w in env.walkers]
        while len(env.walkers) < env.people:
            cell = random.choice([c for c in CORRIDOR if c not in taken])
            taken.append(cell)
            env.walkers.append([cell, random.randrange(4)])
        del env.walkers[env.people :]
        self.decide()
        self.refresh()

    def new_fire(self):
        if not self.env.done and self.env.ignite() is not None:
            self.decide()
            self.refresh()

    # ---------- one decision and one step ----------
    def decide(self):
        """Ask every agent, fill the panel and return the action of each robot."""
        env = self.env
        if self.mode == "Two robots":
            rows = []
            for i, agent in enumerate(self.team):
                p = preferences(agent.q_values(env, i))
                rows.append((f"Robot {i + 1}", p, int(p.argmax()), True))
            self.panel.show_rows(
                rows, "  |  ".join(f"{r[0]}: {ACTIONS[r[2]]}" for r in rows), "Own Q-table each, shared room map."
            )
            return [r[2] for r in rows]
        if self.mode in LEARNING:
            new, old = preferences(self.online.q_values(env)), preferences(self.trained["Q-Learning"].q_values(env))
            rows = [(self.online.name, new, int(new.argmax()), True), ("Fixed policy", old, int(old.argmax()), False)]
            self.panel.show_rows(
                rows,
                f"Action: {ACTIONS[rows[0][2]]}",
                f"{self.online.epsilon:.0%} of the actions are random, to explore.",
            )
            return [rows[0][2]]
        each, score = self.ensemble.explain(env)
        rows = [(name, p, int(p.argmax()), name == self.agent_name) for name, p in zip(self.trained, each)]
        choice = int(score.argmax())
        agree = sum(r[2] == choice for r in rows)
        rows.append(("Ensemble", score, choice, self.agent_name == "Ensemble"))
        final = next(r[2] for r in rows if r[0] == self.agent_name)
        self.panel.show_rows(
            rows,
            f"{self.agent_name} decides: {ARROWS[final]} {ACTIONS[final]}",
            f"{agree} of {len(self.trained)} agents suggest the ensemble's choice.",
        )
        return [final]

    def describe(self):
        env = self.env
        rooms = " ".join(f"{r}:{BELIEF[b]}" for r, b in zip(ROOMS, env.belief))
        return f"cell {env.pos[0]}, water {env.water[0]}, {rooms}"

    def step(self):
        env, before, fires = self.env, self.describe(), set(self.env.fires)
        actions = self.decide()
        if self.mode in LEARNING:
            action, reward = self.online.act_and_learn(env)
            actions, rewards = [action], [reward]
        else:
            rewards = env.step_all(actions)
        self.total = [t + r for t, r in zip(self.total, rewards)]
        self.scene.after_step(actions, rewards, fires)
        self.transition.setText(
            f"<span style='color:#8fa1b3'>State</span> {before}<br>"
            f"<b>{ACTIONS[actions[0]]}</b> → reward <b>{rewards[0]:+.0f}</b><br>"
            f"<span style='color:#8fa1b3'>Next</span> {self.describe()}"
        )
        if env.done:
            self.finish()
        self.refresh()

    def finish(self):
        env = self.env
        name = (
            self.online.name if self.mode in LEARNING else self.mode if self.mode == "Two robots" else self.agent_name
        )
        result, reward = "Success" if env.success else "Battery empty", sum(self.total)
        detail = f"{name}   |   reward {reward:.0f}   |   {env.steps} steps"
        if self.mode == "Two robots":
            detail = f"Fires out: robot 1 = {env.put_out[0]}, robot 2 = {env.put_out[1]}   |   {env.steps} steps"
        self.scene.banner = ("MISSION COMPLETE" if env.success else "BATTERY EMPTY", detail, env.success)
        self.table.insertRow(0)
        for col, text in enumerate((name, str(self.seed.value()), result, f"{reward:.0f}", str(env.steps))):
            item = QTableWidgetItem(text)
            if col == 2:
                item.setForeground(QColor("#59e0a0" if env.success else "#ff8d7a"))
            self.table.setItem(0, col, item)
        self.wait = 1.6
        if self.mode == "Adaptive":
            change = self.difficulty.record(env.success)
            self.levels.append(self.difficulty.level + 1)
            if change:
                self.scene.banner = (
                    f"LEVEL {self.difficulty.level + 1}",
                    "Harder: the robot is doing well" if change > 0 else "Easier: the robot is struggling",
                    change > 0,
                )
                self.wait = 2.5
        elif self.mode in LEARNING:
            self.record_online(env.success, None)
        if self.mode in ("Single robot", "Two robots") and not self.queue:
            self.set_running(False)

    # ---------- online learning ----------
    def fast_forward(self):
        self.fast = 0 if self.fast else self.batch()
        if self.fast:
            self.set_running(False)
            self.fast_envs = [FireRescueEnv(observation="table", **self.settings()) for _ in range(2)]
            for e in self.fast_envs:
                e.reset(seed=self.seed.value())
        self.refresh()

    def batch(self):
        return 3000 if self.mode == "Online RL" else 5000

    def learn_some(self):
        until = time.perf_counter() + 0.04
        while self.fast and time.perf_counter() < until:
            won = play(self.fast_envs[0], self.online, learn=True)[0]
            base = play(self.fast_envs[1], self.trained["Q-Learning"], learn=False)[0]
            self.record_online(won, base)
            if isinstance(self.online, Beginner):  # the "Learn from zero" mode
                self.online.episode_done()
            self.fast -= 1
        if not self.fast:
            self.new_episode()
        self.refresh()

    def record_online(self, won, base):
        """One chart point for every 50 fast-forward episodes."""
        if base is None:
            return
        for block, value, name in zip(self.blocks, (won, base), self.history):
            block.append(value)
            if len(block) == 50:
                self.history[name].append(100 * sum(block) / 50)
                block.clear()

    # ---------- every frame ----------
    def tick(self):
        now = time.perf_counter()
        dt, self.last_time = min(now - self.last_time, 0.1), now
        if self.fast:
            self.learn_some()
        elif self.running:
            if self.env.done:
                self.wait -= dt * max(1, self.speed.value() / 4)
                if self.wait <= 0:
                    if self.queue:
                        self.next_in_queue()
                    else:
                        self.seed.blockSignals(True)
                        self.seed.setValue(self.seed.value() % 9999 + 1)
                        self.seed.blockSignals(False)
                        self.new_episode()
            else:
                self.since_step += dt
                if self.since_step >= 1 / self.speed.value():
                    self.since_step = 0.0
                    self.step()
        self.scene.animate(dt, self.speed.value())
        if self.views.currentIndex():
            self.scene3d.update()

    def refresh(self):
        env = self.env
        self.numbers["Steps"].setText(str(env.steps))
        self.numbers["Total reward"].setText(f"{sum(self.total):.0f}")
        self.numbers["Fires left"].setText(str(len(env.fires)))
        text, bar = self.bars["Battery"]
        bar.setRange(0, env.battery_max)
        bar.setValue(max(0, env.battery))
        text.setText(f"BATTERY  {max(0, env.battery)}/{env.battery_max}")
        text, bar = self.bars["Water"]
        bar.setRange(0, env.capacity * env.n_robots)
        bar.setValue(sum(env.water))
        text.setText(f"WATER  {' + '.join(map(str, env.water))} of {env.capacity}")
        if self.mode in LEARNING:
            self.forward.setText(
                f"⏸  Stop ({self.fast} episodes left)" if self.fast else f"⏩  Train for {self.batch()} episodes"
            )
            self.chart.show_series(self.history, 100, "success %, one point per 50 fast-forward episodes")
        elif self.mode == "Adaptive":
            s = self.difficulty.settings()
            self.chart.show_series(
                {"Difficulty level": self.levels},
                len(LEVELS),
                f"now: {s['people']} people, slip {s['slip']:.0%}, sight {s['sight']}, "
                f"battery {s['battery']}  ({len(self.difficulty.recent)}/10)",
            )


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    app = QApplication(sys.argv)
    window = App()
    window.resize(1500, 880)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
