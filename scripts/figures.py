"""Данные для рисунков лекции 1 (regret разных стратегий).

Запуск:  python scripts/figures.py
Пишет:   figures/data/regret.dat, figures/data/lowerbound.dat

Эксперимент одинаков для всех стратегий по сиду, поэтому кривые сравнимы.
Числа в подписях рисунков (средний regret на горизонте) печатаются в конце.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "data"
SEED = 20261013


def simulate(means: np.ndarray, T: int, policy: str, runs: int,
             eps: float = 0.1, seed: int = SEED) -> np.ndarray:
    """Возвращает массив regret[t] — средний по runs накопленный regret после t шагов."""
    rng = np.random.default_rng(seed)
    K = means.size
    mu_star = means.max()
    counts = np.zeros((runs, K))
    sums = np.zeros((runs, K))
    regret = np.zeros(T + 1)

    for t in range(1, T + 1):
        if t <= K:
            actions = np.full(runs, t - 1)          # первые K шагов — по разу каждую руку
        else:
            est = np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)
            if policy == "greedy":
                actions = np.argmax(est, axis=1)
            elif policy == "eps":
                greedy = np.argmax(est, axis=1)
                random = rng.integers(0, K, size=runs)
                explore = rng.random(runs) < eps
                actions = np.where(explore, random, greedy)
            elif policy == "ucb1":
                bonus = np.sqrt(2.0 * math.log(t - 1) / np.maximum(counts, 1))
                idx = np.where(counts > 0, est + bonus, np.inf)
                actions = np.argmax(idx, axis=1)
            else:
                raise ValueError(policy)

        rewards = (rng.random(runs) < means[actions]).astype(float)
        rows = np.arange(runs)
        counts[rows, actions] += 1
        sums[rows, actions] += rewards
        regret[t] = regret[t - 1] + np.mean(mu_star - means[actions])

    return regret


def write(path: Path, header: str, columns: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.column_stack(columns)
    # Заголовок без «%»: pgfplots читает первую непустую строку как имена колонок.
    np.savetxt(path, data, header=header, comments="", fmt="%.6g")
    print(f"{path.relative_to(ROOT)}: {data.shape[0]} строк")


def main() -> None:
    # --- Рисунок «рост regret у разных стратегий»: 5 рук, 10^4 шагов ----------
    # Одна рука заметно лучше остальных, зазоры крупные: у жадной и ε-жадной
    # виден линейный рост, у UCB1 — логарифмический, и уровни хорошо различимы.
    # (При 10 руках с тесными средними UCB1 на горизонте 10^4 сам платит за
    # разведку всех рук, и картинка перестаёт что-либо объяснять.)
    means = np.array([0.90, 0.60, 0.45, 0.30, 0.15])
    T = 10_000
    runs = 300
    checkpoints = np.arange(25, T + 1, 25)

    curves = {}
    for name, eps in (("greedy", 0.0), ("eps03", 0.3), ("eps005", 0.05)):
        r = simulate(means, T, "eps" if eps > 0 else "greedy", runs, eps=eps)
        curves[name] = r[checkpoints]
    curves["ucb1"] = simulate(means, T, "ucb1", runs)[checkpoints]

    write(OUT / "regret.dat", "T greedy eps03 eps005 ucb1",
          [checkpoints.astype(float), curves["greedy"], curves["eps03"],
           curves["eps005"], curves["ucb1"]])

    for k, v in curves.items():
        print(f"  regret[{k}] при T={T}: {v[-1]:.1f}")

    # --- Рисунок «нижние границы»: K=2, μ=(0.4, 0.5), до 1e5 шагов -------------
    means2 = np.array([0.40, 0.50])
    T2 = 200_000
    runs2 = 400
    r2 = simulate(means2, T2, "ucb1", runs2)

    ts = np.unique(np.round(np.logspace(1, math.log10(T2), 120)).astype(int))
    ts = ts[ts <= T2]
    ln_t = np.log(ts)
    regret2 = r2[ts]

    delta = means2.max() - means2.min()
    kl = 0.4 * math.log(0.4 / 0.5) + 0.6 * math.log(0.6 / 0.5)   # kl(μ_a, μ*)
    lr_line = delta / kl * ln_t          # граница Лая--Роббинса
    thm_line = 8.0 / delta * ln_t        # оценка теоремы UCB1 (главный член)

    write(OUT / "lowerbound.dat", "T lnT regret lr thm",
          [ts.astype(float), ln_t, regret2, lr_line, thm_line])

    print(f"  Δ={delta:.2f}  kl(μ_a,μ*)={kl:.4f}")
    print(f"  наклон Лая--Роббинса Δ/kl = {delta / kl:.2f}, "
          f"оценки UCB1 8/Δ = {8.0 / delta:.1f}")
    print(f"  эмпирический regret UCB1 при T={T2}: {regret2[-1]:.1f}")

    # --- Лекция 3: сходимость планирования на сетке 6x6 со скольжением ------
    planning()


def gridworld(n: int = 6, gamma: float = 0.95, slip: float = 0.1):
    """Сетка n×n: выход в правом нижнем углу, награда -1 за шаг.

    С вероятностью 1-slip агент идёт в выбранную сторону, иначе (поровну)
    в одну из двух перпендикулярных: так ценность перестаёт быть просто
    минус расстоянием, и итерация по ценности сходится геометрически.
    """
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
    return P, R, gamma


def planning():
    """Данные для рисунка «сходимость итерации по ценности и по политике»."""
    P, R, gamma = gridworld()
    S = R.shape[1]

    def bellman(V: np.ndarray) -> np.ndarray:
        return (R + gamma * (P @ V)).max(axis=0)

    # V* — итерацией по ценности до машинной точности
    V = np.zeros(S)
    for _ in range(5000):
        V_new = bellman(V)
        if np.max(np.abs(V_new - V)) < 1e-15:
            V = V_new
            break
        V = V_new
    v_star = V

    # итерация по ценности: ошибка на каждой итерации
    V = np.zeros(S)
    err, bound = [], []
    e0 = float(np.max(np.abs(v_star)))     # ||V_0 - V*|| при V_0 = 0
    for k in range(120):
        V_new = bellman(V)
        cur = np.max(np.abs(V_new - v_star))
        err.append(max(float(cur), 1e-16))  # log-шкала не терпит нуля
        bound.append(e0 * gamma ** (k + 1))
        V = V_new
    write(OUT / "planning.dat", "k vi_err vi_bound",
          [np.arange(1, 121).astype(float), np.array(err), np.array(bound)])

    # итерация по политике: точная оценка на каждой итерации
    def evaluate(policy: np.ndarray) -> np.ndarray:
        Pm = np.zeros((S, S))
        rm = np.zeros(S)
        for s in range(S):
            a = policy[s]
            Pm[s] = P[a, s]
            rm[s] = R[a, s]
        return np.linalg.solve(np.eye(S) - gamma * Pm, rm)

    policy = np.zeros(S, dtype=int)          # старт: «всегда вверх»
    rows = []
    for it in range(50):
        v = evaluate(policy)
        q = R + gamma * (P @ v)
        new = q.argmax(axis=0)
        changed = int((new != policy).sum())
        rows.append((it, float(np.max(np.abs(v - v_star))), changed))
        if changed == 0:
            break
        policy = new

    write(OUT / "policy_iter.dat", "iter pi_err changed",
          [np.array([r[0] for r in rows], dtype=float),
           np.array([r[1] for r in rows]),
           np.array([r[2] for r in rows], dtype=float)])

    print(f"  V*: max|V*|={np.abs(v_star).max():.2f}; "
          f"VI: {len(err)} итераций до {err[-1]:.1e}")
    print("  PI: " + ", ".join(f"{c}" for _, _, c in rows) + " изменённых действий")


if __name__ == "__main__":
    main()
