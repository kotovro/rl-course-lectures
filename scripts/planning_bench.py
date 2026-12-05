"""Бенчмарк методов планирования для лекции 4.

Сравнивает итерацию по ценности (синхронную и «на месте»), приоритизированные
обновления и итерацию по политике на сетке 6x6 со скольжением в двух
постановках:

  dense  — штраф −1 за каждый шаг, γ = 0.95 (та же задача, что в лекции 3);
  sparse — награда +1 только за вход в выход, γ = 0.99.

Метрика — число обновлений (вычислений max_a по одному состоянию): именно они
определяют стоимость, |A| обновлений на состояние за проход.

Запуск: python scripts/planning_bench.py
Пишет: figures/data/planning_bench.dat
"""
from __future__ import annotations

import heapq
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "data"

N = 6
SLIP = 0.1
TOL = 1e-6


def make_grid(mode: str, gamma: float, n: int = N, slip: float = SLIP):
    idx = lambda r, c: r * n + c
    terminal = {idx(n - 1, n - 1)}

    def move(s: int, a: int) -> int:
        r, c = divmod(s, n)
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        return idx(min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1))

    S, A = n * n, 4
    P = np.zeros((A, S, S))
    for a in range(A):
        for s in range(S):
            if s in terminal:
                P[a, s, s] = 1.0
                continue
            P[a, s, move(s, a)] += 1.0 - slip
            P[a, s, move(s, (a + 2) % 4)] += slip / 2
            P[a, s, move(s, (a + 3) % 4)] += slip / 2

    R = np.zeros((A, S))
    for a in range(A):
        for s in range(S):
            if s in terminal:
                continue
            if mode == "dense":
                R[a, s] = -1.0
            else:                                   # награда за вход в выход
                R[a, s] = sum(P[a, s, sp] for sp in terminal)
    return P, R, gamma


def bellman(P, R, gamma, V):
    return (R + gamma * (P @ V)).max(axis=0)


def stop_rule(gamma, tol=TOL):
    """Порог на изменение, чтобы ошибка до V* была меньше tol."""
    return tol * (1 - gamma) / gamma


def value_iteration(P, R, gamma, tol=TOL):
    S, A = R.shape[1], R.shape[0]
    V = np.zeros(S)
    sweeps = backups = 0
    t0 = time.perf_counter()
    while True:
        V_new = bellman(P, R, gamma, V)
        sweeps += 1
        backups += S * A
        d = np.max(np.abs(V_new - V))
        V = V_new
        if d < stop_rule(gamma, tol):
            break
    return V, sweeps, backups, time.perf_counter() - t0


def gauss_seidel(P, R, gamma, tol=TOL):
    S, A = R.shape[1], R.shape[0]
    V = np.zeros(S)
    sweeps = backups = 0
    t0 = time.perf_counter()
    while True:
        delta = 0.0
        for s in range(S):
            q = R[:, s] + gamma * (P[:, s, :] @ V)
            new = float(q.max())
            delta = max(delta, abs(new - V[s]))
            V[s] = new
            backups += A
        sweeps += 1
        if delta < stop_rule(gamma, tol):
            break
    return V, sweeps, backups, time.perf_counter() - t0


def prioritized_sweeping(P, R, gamma, tol=TOL):
    S, A = R.shape[1], R.shape[0]
    V = np.zeros(S)
    backups = 0
    preds = [[] for _ in range(S)]
    for a in range(A):
        for s in range(S):
            for sp in np.nonzero(P[a, s])[0]:
                preds[sp].append((s, P[a, s, sp]))
    theta = stop_rule(gamma, tol) / 10
    heap = [(-1e18, s) for s in range(S)]
    heapq.heapify(heap)
    in_heap = set(range(S))
    t0 = time.perf_counter()
    while heap:
        neg, s = heapq.heappop(heap)
        in_heap.discard(s)
        if -neg < theta:
            break
        q = R[:, s] + gamma * (P[:, s, :] @ V)
        new = float(q.max())
        backups += A
        d = abs(new - V[s])
        V[s] = new
        if d > 0:
            for s0, p in preds[s]:
                pr = gamma * p * d
                if pr > theta and s0 not in in_heap:
                    heapq.heappush(heap, (-pr, s0))
                    in_heap.add(s0)
    return V, 0, backups, time.perf_counter() - t0


def policy_iteration(P, R, gamma):
    S, A = R.shape[1], R.shape[0]
    policy = np.zeros(S, dtype=int)
    iters = 0
    t0 = time.perf_counter()
    while True:
        Pm = np.zeros((S, S))
        rm = np.zeros(S)
        for s in range(S):
            a = policy[s]
            Pm[s] = P[a, s]
            rm[s] = R[a, s]
        V = np.linalg.solve(np.eye(S) - gamma * Pm, rm)
        q = R + gamma * (P @ V)
        new = q.argmax(axis=0)
        iters += 1
        if np.array_equal(new, policy):
            break
        policy = new
    return V, iters, iters * S * A, time.perf_counter() - t0


def run(mode: str, gamma: float):
    P, R, g = make_grid(mode, gamma)
    S, A = R.shape[1], R.shape[0]
    v_star, _, _, _ = value_iteration(P, R, g, tol=1e-13)
    rows = []
    for name, fn in (("VI", value_iteration), ("GS", gauss_seidel)):
        V, sweeps, backups, dt = fn(P, R, g)
        rows.append((mode, name, backups, sweeps, dt * 1000,
                     float(np.max(np.abs(V - v_star)))))
    V, iters, backups, dt = policy_iteration(P, R, g)
    rows.append((mode, "PI", backups, iters, dt * 1000,
                 float(np.max(np.abs(V - v_star)))))
    return rows


def main() -> None:
    settings = (("dense", 0.95), ("sparse", 0.99))
    all_rows = []
    for mode, gamma in settings:
        print(f"\n=== {mode}, gamma = {gamma}")
        print(f"{'метод':5} {'обновлений':>9} {'проходов':>9} {'время, мс':>10} {'ошибка':>10}")
        rows = run(mode, gamma)
        for _, name, b, sw, ms, err in rows:
            print(f"{name:5} {b:9d} {sw:9d} {ms:10.1f} {err:10.2e}")
        all_rows += rows

    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["setting method backups passes msec"]
    for mode, name, b, sw, ms, _ in all_rows:
        lines.append(f"{mode} {name} {b} {sw} {ms:.1f}")
    (OUT / "planning_bench.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # для рисунка: только VI и GS, по два столбца
    fig = ["setting VI GS"]
    for mode, _gamma in settings:
        vals = {n: b for m, n, b, _, _, _ in all_rows if m == mode}
        fig.append(f"{1 if mode == 'dense' else 2} {vals['VI']} {vals['GS']}")
    (OUT / "planning_bench_fig.dat").write_text("\n".join(fig) + "\n", encoding="utf-8")
    print("\nзаписано", OUT / "planning_bench.dat", "и planning_bench_fig.dat")


if __name__ == "__main__":
    main()
