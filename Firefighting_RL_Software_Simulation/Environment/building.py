"""The building: the map, the rooms, where fires can start, the doors, the water point,
the stations, and which cells the robot can see from each cell.

Map symbols: # wall, o furniture, S station, W water point, . floor.
"""

MAP = [
    "###############",
    "#...o#....#..o#",
    "#....#.o......#",
    "#.........#...#",
    "###.####.##.###",
    "#............W#",
    "#.............#",
    "##.#####.###.##",
    "#.....#.......#",
    "#S....#..o....#",
    "###############",
]
H, W = len(MAP), len(MAP[0])
UP, DOWN, LEFT, RIGHT, SPRAY = range(5)
ACTIONS = ["Up", "Down", "Left", "Right", "Spray"]
N_ACTIONS = 5
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0)]
SIDEWAYS = {UP: (LEFT, RIGHT), DOWN: (LEFT, RIGHT), LEFT: (UP, DOWN), RIGHT: (UP, DOWN)}

FREE = [(x, y) for y in range(H) for x in range(W) if MAP[y][x] not in "#o"]
CELL_ID = {c: i for i, c in enumerate(FREE)}
HYDRANT = (13, 5)
STATIONS = [(1, 9), (8, 8)]  # the second one is used by the second robot
ROOMS = ["A", "B", "C", "D"]
FIRE_CELLS = [(2, 1), (8, 1), (13, 2), (13, 9)]  # where each room can burn
DOORS = [(3, 4), (8, 4), (11, 4), (8, 7), (12, 7)]  # debris can block one of these
CORRIDOR = [(x, y) for y in (5, 6) for x in range(1, 14) if (x, y) != HYDRANT]
MAX_WATER = 2


def line_of_sight(a, b):
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 4
    return all(
        MAP[round(a[1] + (b[1] - a[1]) * i / n)][round(a[0] + (b[0] - a[0]) * i / n)] != "#" for i in range(1, n)
    )


# SIGHT[cell] = [(room, distance), ...] for the fire cells visible from that cell.
SIGHT = {
    c: [(r, max(abs(c[0] - f[0]), abs(c[1] - f[1]))) for r, f in enumerate(FIRE_CELLS) if c == f or line_of_sight(c, f)]
    for c in FREE
}
DOOR_SIGHT = {
    c: [(k + 1, max(abs(c[0] - d[0]), abs(c[1] - d[1]))) for k, d in enumerate(DOORS) if c == d or line_of_sight(c, d)]
    for c in FREE
}
