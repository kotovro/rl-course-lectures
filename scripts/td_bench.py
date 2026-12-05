"""Эксперименты для лекции 6: два разных вопроса об обучении без модели.

1. Сетка 6x6 (скольжение 0.1, gamma=0.95): сколько стоит постоянное
   исследование? Сравниваются Q-learning с epsilon=0.1 и с epsilon=0.
   Здесь среда сама шумит, поэтому «жадный» агент всё же исследует.

2. Cliff Walking (сетка 4x12, обрыв, gamma=1): как расходятся on-policy
   и off-policy, когда ошибка дорого стоит. Q-learning учит оптимальный
   путь вдоль края, SARSA — безопасный на клетку выше.

Запуск: python scripts/td_bench.py
Пишет: figures/data/td_grid.dat, figures/data/td_grid_smooth.dat,
       figures/data/td_cliff.dat, figures/data/td_cliff_smooth.dat
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "data"

# ---------------------------------------------------------------- сетка 6x6
N = 6
GAMMA = 0.95
SLIP = 0.1
ALPHA = 0.1
EPISODES = 800
RUNS = 100
MAX_STEPS = 120
TERMINAL = N * N - 1


def grid_step(s: int, a: int, rng: np.random.Generator) -> tuple[int, float]:
    if s == TERMINAL:
        return s, 0.0
    r, c = divmod(s, N)
    dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
    if rng.random() < SLIP:
        dr, dc = [(dc, dr), (-dc, -dr)][rng.integers(2)]
    r, c = divmod(s, N)
    nr = min(max(r + dr, 0), N - 1)
    nc = min(max(c + dc, 0), N - 1)
    s2 = nr * N + nc
    return s2, 0.0 if s2 == TERMINAL else -1.0


def pick(Q, s, rng, eps):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    best = np.flatnonzero(q == q.max())
    return int(best[rng.integers(best.size)])


def grid_run(eps: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q = np.zeros((N * N, 4))
    out = np.zeros(EPISODES)
    for ep in range(EPISODES):
        s, a, total = 0, 0, 0.0
        a = pick(Q, s, rng, eps)
        for _ in range(MAX_STEPS):
            s2, r = grid_step(s, a, rng)
            total += r
            target = r + (GAMMA * Q[s2].max() if s2 != TERMINAL else 0.0)
            Q[s, a] += ALPHA * (target - Q[s, a])
            s = s2
            if s == TERMINAL:
                break
            a = pick(Q, s, rng, eps)
        out[ep] = total
    return out


# ---------------------------------------------------------- cliff walking
ROWS, COLS = 4, 12
START = (ROWS - 1) * COLS
GOAL = (ROWS - 1) * COLS + (COLS - 1)
CLIFF = {(ROWS - 1) * COLS + c for c in range(1, COLS - 1)}
C_GAMMA, C_ALPHA, C_EPS = 1.0, 0.5, 0.1
C_EPISODES, C_RUNS, C_MAX = 500, 50, 200


def cliff_step(s: int, a: int):
    r, c = divmod(s, COLS)
    dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
    nr = min(max(r + dr, 0), ROWS - 1)
    nc = min(max(c + dc, 0), COLS - 1)
    s2 = nr * COLS + nc
    if s2 in CLIFF:
        return START, -100.0, False
    if s2 == GOAL:
        return s2, -1.0, True
    return s2, -1.0, False


def cliff_run(agent: str, seed: int):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS * COLS, 4))
    out = np.zeros(C_EPISODES)
    falls = 0
    for ep in range(C_EPISODES):
        s = START
        a = pick(Q, s, rng, C_EPS)
        total = 0.0
        for _ in range(C_MAX):
            s2, r, done = cliff_step(s, a)
            total += r
            if r <= -100:
                falls += 1
            a2 = pick(Q, s2, rng, C_EPS)
            if done:
                target = r
            elif agent == "ql":
                target = r + C_GAMMA * Q[s2].max()
            else:
                target = r + C_GAMMA * Q[s2, a2]
            Q[s, a] += C_ALPHA * (target - Q[s, a])
            s, a = s2, a2
            if done:
                break
        out[ep] = total
    return out, falls


def smooth(v: np.ndarray, win: int = 25) -> np.ndarray:
    return np.convolve(v, np.ones(win) / win, mode="valid")


def dump(name: str, header: str, cols: list[np.ndarray]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [header]
    for row in zip(*cols):
        lines.append(" ".join(f"{x:.4f}" for x in row))
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # 1. сетка 6x6
    curves = {}
    for name, eps in (("eps01", 0.1), ("eps0", 0.0)):
        acc = np.zeros(EPISODES)
        for k in range(RUNS):
            acc += grid_run(eps, 1000 + k)
        curves[name] = acc / RUNS
        print(f"сетка {name:6}: награда в конце {curves[name][-100:].mean():7.2f}")
    idx = np.arange(1, EPISODES + 1)
    dump("td_grid.dat", "episode eps01 eps0",
         [idx, curves["eps01"], curves["eps0"]])
    dump("td_grid_smooth.dat", "episode eps01_s eps0_s",
         [idx[24:], smooth(curves["eps01"]), smooth(curves["eps0"])])

    # 2. обрыв
    cliff = {}
    for name, agent in (("ql", "ql"), ("sarsa", "sarsa")):
        acc = np.zeros(C_EPISODES)
        falls = 0
        for k in range(C_RUNS):
            ret, f = cliff_run(agent, 500 + k)
            acc += ret
            falls += f
        cliff[name] = acc / C_RUNS
        print(f"обрыв {name:6}: награда в конце {cliff[name][-100:].mean():7.2f}, "
              f"падений {falls}")
    cidx = np.arange(1, C_EPISODES + 1)
    dump("td_cliff.dat", "episode ql sarsa", [cidx, cliff["ql"], cliff["sarsa"]])
    dump("td_cliff_smooth.dat", "episode ql_s sarsa_s",
         [cidx[24:], smooth(cliff["ql"]), smooth(cliff["sarsa"])])
    print("записано в", OUT)


if __name__ == "__main__":
    main()
