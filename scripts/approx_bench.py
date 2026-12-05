"""Эксперимент для лекции 5: приближение V* линейными признаками.

Сетка 10x10 со скольжением, gamma=0.95, штраф -1 за шаг. Точная V*
считается итерацией по ценности, затем она приближается линейной
комбинацией гауссовых радиальных базисов (RBF) на сетке k x k.

Сравниваются две величины:
  approx — наилучшее приближение V* в пространстве признаков (чистая
           регрессия, нижняя граница для любого метода с этими признаками);
  pvi    — ошибка проекционной итерации V <- Π T V после сходимости.

Запуск: python scripts/approx_bench.py
Пишет: figures/data/approx_bench.dat
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "data"

N = 10
GAMMA = 0.95
SLIP = 0.1
ITERS = 300


def make_grid(n: int = N, gamma: float = GAMMA, slip: float = SLIP):
    idx = lambda r, c: r * n + c
    terminal = {idx(n - 1, n - 1)}

    def move(s: int, a: int) -> int:
        r, c = divmod(s, n)
        dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][a]
        return idx(min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1))

    S, A = n * n, 4
    P = np.zeros((A, S, S))
    R = np.zeros((A, S))
    for a in range(A):
        for s in range(S):
            if s in terminal:
                P[a, s, s] = 1.0
            else:
                P[a, s, move(s, a)] += 1.0 - slip
                P[a, s, move(s, (a + 2) % 4)] += slip / 2
                P[a, s, move(s, (a + 3) % 4)] += slip / 2
                R[a, s] = -1.0
    return P, R, gamma, n


def exact(P, R, gamma):
    V = np.zeros(R.shape[1])
    for _ in range(20000):
        Vn = (R + gamma * (P @ V)).max(axis=0)
        if np.max(np.abs(Vn - V)) < 1e-13:
            return Vn
        V = Vn
    return V


def features(n: int, k: int):
    """Гауссовы RBF в k x k узлах сетки состояний.

    Ширина фиксирована (1.2 клетки), поэтому с ростом k растёт разрешение,
    а не меняется гладкость базиса: так рост числа признаков честно
    сравнивать.
    """
    coords = np.array([(s // n, s % n) for s in range(n * n)], dtype=float)
    centers = np.array([(i * (n - 1) / (k - 1), j * (n - 1) / (k - 1))
                        for i in range(k) for j in range(k)])
    sigma = 1.2
    d2 = ((coords[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def project(Phi, V):
    """Ортогональная проекция V на span(Phi) в равномерной метрике."""
    coef, *_ = np.linalg.lstsq(Phi, V, rcond=None)
    return Phi @ coef


def main() -> None:
    P, R, gamma, n = make_grid()
    S = R.shape[1]
    v_star = exact(P, R, gamma)
    scale = np.sqrt(np.mean(v_star ** 2))
    mu = np.ones(S) / S

    print(f"состояний {S}, gamma = {gamma}, ||V*||_2 = {scale:.2f}")
    print(f"{'k':>2} {'d':>4} {'приближение':>12} {'проекц. итерация':>18} {'итераций':>9}")

    rows = []
    for k in (2, 3, 4, 5, 6, 8):
        Phi = features(n, k)
        d = Phi.shape[1]

        # нижняя граница: наилучшее приближение в пространстве признаков
        coef, *_ = np.linalg.lstsq(Phi, v_star, rcond=None)
        v_th = Phi @ coef
        approx = float(np.sqrt(np.mean((v_th - v_star) ** 2)) / scale)

        # невязка Беллмана в sup-норме: считается без знания V*
        TV = (R + gamma * (P @ v_th)).max(axis=0)
        scale_sup = float(np.max(np.abs(v_star)))
        res = float(np.max(np.abs(TV - v_th)) / scale_sup)
        bound = res / (1 - gamma)          # ||V - V*||_inf <= res / (1-gamma)
        err_sup = float(np.max(np.abs(v_th - v_star)) / scale_sup)

        # что даёт жадная по V_θ политика (сами значения могут быть плохими)
        q = R + gamma * (P @ v_th)
        policy = q.argmax(axis=0)
        Pm = np.zeros((S, S))
        rm = np.zeros(S)
        for s in range(S):
            a = policy[s]
            Pm[s] = P[a, s]
            rm[s] = R[a, s]
        v_pi = np.linalg.solve(np.eye(S) - gamma * Pm, rm)
        pol = float(np.sqrt(np.mean((v_pi - v_star) ** 2)) / scale)

        # проекционная итерация V <- Π T V (сходимости не гарантирует)
        V = np.zeros(S)
        it = 0
        for it in range(1, ITERS + 1):
            V_new = project(Phi, (R + gamma * (P @ V)).max(axis=0))
            delta = np.max(np.abs(V_new - V))
            V = V_new
            if delta < 1e-12:
                break
        pvi = float(np.sqrt(np.mean((V - v_star) ** 2)) / scale)
        print(f"{k:2d} {d:4d} {approx:9.4f} {err_sup:9.4f} {res:9.4f} "
              f"{bound:9.4f} {pol:8.4f} {pvi:8.4f} {it:6d}")

        rows.append((k, d, approx, pol, pvi, res, bound, err_sup, it))

    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["k d approx policy pvi residual bound err_sup iters"]
    for k, d, a, pol, p, res, bound, es, it in rows:
        lines.append(f"{k} {d} {a:.6f} {pol:.6f} {p:.6f} {res:.6f} "
                     f"{bound:.6f} {es:.6f} {it}")
    (OUT / "approx_bench.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("записано", OUT / "approx_bench.dat")


if __name__ == "__main__":
    main()
