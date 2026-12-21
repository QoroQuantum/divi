# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Mean-variance portfolio optimisation with QAOA and PCE.

* ``PortfolioSelectionProblem`` picks ``K`` of ``N`` assets at equal weight,
  here with an ESG floor on the chosen assets. QAOA runs with a ring XY mixer,
  which conserves the number of held assets, from a Dicke state of weight
  ``K``; the ESG floor is enforced by a penalty and by repair.
* Sector quotas pick 6 of 12 industries, 2 from each of three sectors: one
  ``LinearConstraint`` per sector under the ring mixer, against a subclass
  with a complete XY mixer inside each sector (``build_block_xy_mixer_edges``)
  and a Dicke state per sector, and against a repaired random bitstring.
* ``PortfolioAllocationProblem`` chooses weights on a grid of step ``1/L``.
  PCE runs on it, and ``feasibility="repair"`` turns its samples into fully
  invested portfolios, improved by a local search and ranked by objective.

Each result is compared against an exhaustive classical search. The sector
correlations are from daily returns of the Kenneth R. French 49 industry
portfolios, 30 June 2025 to 30 June 2026.
"""

import itertools

import numpy as np
from qiskit.circuit import QuantumCircuit

from divi.hamiltonians import compute_cost_scale, xy_mixer
from divi.qprog.algorithms import PCE, QAOA, PolyEncoding
from divi.qprog.initial_states import (
    DickeState,
    InitialState,
    build_block_xy_mixer_edges,
)
from divi.qprog.optimizers import MonteCarloOptimizer, ScipyMethod, ScipyOptimizer
from divi.qprog.problems import (
    LinearConstraint,
    PortfolioAllocationProblem,
    PortfolioSelectionProblem,
)
from tutorials._backend import get_backend

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
MU = np.array([0.10, 0.12, 0.08, 0.15, 0.09, 0.11])
ESG = np.array([70.0, 55.0, 80.0, 60.0, 75.0, 65.0])
RISK_TOLERANCE = 0.5

SECTORS = {
    "Technology": ["Hardw", "Softw", "Chips", "LabEq"],
    "Finance": ["Banks", "Insur", "RlEst", "Fin"],
    "Staples": ["Food", "Beer", "Smoke", "Hshld"],
}
INDUSTRIES = [name for names in SECTORS.values() for name in names]
BLOCKS = [list(range(4 * s, 4 * s + 4)) for s in range(len(SECTORS))]
PER_SECTOR = 2
INDUSTRY_CORR = np.array(
    [
        [1.00, 0.44, 0.68, 0.58, 0.31, -0.01, 0.17, 0.47, -0.17, -0.16, -0.14, -0.14],
        [0.44, 1.00, 0.52, 0.31, 0.32, 0.12, 0.35, 0.54, -0.17, -0.22, -0.16, -0.09],
        [0.68, 0.52, 1.00, 0.62, 0.25, -0.10, 0.19, 0.49, -0.29, -0.20, -0.20, -0.14],
        [0.58, 0.31, 0.62, 1.00, 0.43, 0.13, 0.44, 0.53, 0.02, 0.02, -0.20, 0.11],
        [0.31, 0.32, 0.25, 0.43, 1.00, 0.52, 0.57, 0.75, 0.09, 0.04, -0.04, 0.25],
        [-0.01, 0.12, -0.10, 0.13, 0.52, 1.00, 0.37, 0.39, 0.26, 0.12, 0.11, 0.34],
        [0.17, 0.35, 0.19, 0.44, 0.57, 0.37, 1.00, 0.58, 0.22, 0.12, -0.02, 0.30],
        [0.47, 0.54, 0.49, 0.53, 0.75, 0.39, 0.58, 1.00, -0.03, -0.08, -0.06, 0.10],
        [-0.17, -0.17, -0.29, 0.02, 0.09, 0.26, 0.22, -0.03, 1.00, 0.66, 0.32, 0.61],
        [-0.16, -0.22, -0.20, 0.02, 0.04, 0.12, 0.12, -0.08, 0.66, 1.00, 0.22, 0.55],
        [-0.14, -0.16, -0.20, -0.20, -0.04, 0.11, -0.02, -0.06, 0.32, 0.22, 1.00, 0.29],
        [-0.14, -0.09, -0.14, 0.11, 0.25, 0.34, 0.30, 0.10, 0.61, 0.55, 0.29, 1.00],
    ]
)


class SectorDickeState(InitialState):
    """A Dicke state of weight ``PER_SECTOR`` inside each sector."""

    def build(self, wires) -> QuantumCircuit:
        qc = QuantumCircuit(len(wires))
        for block in BLOCKS:
            qc.compose(DickeState(PER_SECTOR).build(block), qubits=block, inplace=True)
        return qc


class SectorMixerProblem(PortfolioSelectionProblem):
    """Portfolio selection with a complete XY mixer inside each sector."""

    @property
    def mixer_hamiltonian(self):
        edges = build_block_xy_mixer_edges(4, len(BLOCKS), range(self.n_assets))
        return xy_mixer(edges, n_qubits=self.n_assets)

    @property
    def recommended_initial_state(self) -> InitialState:
        return SectorDickeState()


def _covariance() -> np.ndarray:
    vol = np.array([0.20, 0.22, 0.17, 0.30, 0.19, 0.21])
    corr = np.full((6, 6), 0.3) + 0.7 * np.eye(6)
    return corr * np.outer(vol, vol)


def _print_metrics(label: str, holdings: str, metrics: dict) -> None:
    print(
        f"  {label:<10} {holdings:<32} return {metrics['expected_return']:.2%}  "
        f"volatility {metrics['volatility']:.2%}  Sharpe {metrics['sharpe']:.2f}"
    )


def select_assets(backend, sigma: np.ndarray) -> None:
    k = 3
    problem = PortfolioSelectionProblem(
        MU,
        sigma,
        n_holdings=k,
        risk_tolerance=RISK_TOLERANCE,
        constraints=[LinearConstraint(ESG, ">=", 68)],  # mean ESG >= 68
        # ESG sums move in steps of 5, so the smallest shortfall costs 0.05 * 5**2.
        penalty_weight=0.05,
        use_constrained_mixer=True,
    )
    n_slack = problem.cost_hamiltonian.num_qubits - len(TICKERS)
    print(f"Selection: {k} of {len(TICKERS)} assets, mean ESG >= 68")
    print(f"  qubits: {len(TICKERS)} assets + {n_slack} slack")

    # Exhaustive search over the C(6, 3) = 20 equal-weight portfolios.
    def objective(held):
        w = np.zeros(len(MU))
        w[list(held)] = 1 / k
        return w @ sigma @ w - RISK_TOLERANCE * MU @ w

    subsets = list(itertools.combinations(range(len(MU)), k))
    feasible = [h for h in subsets if ESG[list(h)].mean() >= 68]
    exact = min(feasible, key=objective)

    qaoa = QAOA(
        problem,
        n_layers=2,
        cost_scale_fn=compute_cost_scale,
        optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
        max_iterations=15,
        backend=backend,
    )
    qaoa.run()
    measured = sum(s.prob for s in qaoa.get_top_solutions(n=None, feasibility="filter"))
    print(
        f"  feasible before repair: {measured:.0%} of samples "
        f"({len(feasible) / len(subsets):.0%} of all {k}-asset portfolios)"
    )
    best = qaoa.get_top_solutions(n=1, include_decoded=True, feasibility="repair")[0]
    names = ", ".join(TICKERS[i] for i in best.decoded)
    _print_metrics("QAOA", names, problem.metrics(best.bitstring))

    x = "".join("1" if i in exact else "0" for i in range(len(MU)))
    exact_bits = problem.repair_infeasible_bitstring(x)
    _print_metrics(
        "Exhaustive", ", ".join(TICKERS[i] for i in exact), problem.metrics(exact_bits)
    )
    print(f"  objective gap: {best.energy - objective(exact):.1e}\n")


def _is_balanced(held) -> bool:
    return all(sum(i in block for i in held) == PER_SECTOR for block in BLOCKS)


def select_by_sector(backend) -> None:
    k, n = PER_SECTOR * len(SECTORS), len(INDUSTRIES)

    def objective(held):
        x = np.zeros(n)
        x[list(held)] = 1
        return x @ INDUSTRY_CORR @ x / k**2

    baskets = [h for h in itertools.combinations(range(n), k) if _is_balanced(h)]
    exact = min(baskets, key=objective)
    constraints = [
        LinearConstraint({i: 1 for i in block}, "==", PER_SECTOR / k)
        for block in BLOCKS
    ]
    print(f"Sector quotas: {k} of {n} industries, {PER_SECTOR} per sector")
    print(f"  exhaustive: {', '.join(INDUSTRIES[i] for i in exact)}")
    print(
        f"  uniform over {len(baskets)} balanced baskets: {1 / len(baskets):.1%} each"
    )

    for label, cls in (
        ("ring + penalty", PortfolioSelectionProblem),
        ("XY per sector", SectorMixerProblem),
    ):
        problem = cls(
            np.zeros(n),
            INDUSTRY_CORR,
            k,
            constraints=constraints,
            penalty_weight=0.1,
            use_constrained_mixer=True,
        )
        qaoa = QAOA(
            problem,
            n_layers=2,
            cost_scale_fn=compute_cost_scale,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=backend,
            seed=1,
        )
        # Linear-ramp start (Montanez-Barrera and Michielsen, arXiv:2405.09169).
        t = np.arange(1, qaoa.n_layers + 1) / qaoa.n_layers
        ramp = np.column_stack([t, -0.4 * (1 - t + 1 / qaoa.n_layers)])
        qaoa.run(initial_params=ramp.reshape(1, -1))
        samples = qaoa.get_top_solutions(n=None, include_decoded=True)
        balanced = sum(s.prob for s in samples if _is_balanced(s.decoded))
        hit = sum(s.prob for s in samples if tuple(s.decoded) == exact)
        best = min(
            objective(
                problem.decode_fn(problem.repair_infeasible_bitstring(s.bitstring))
            )
            for s in samples
        )
        print(
            f"  {label:<15} balanced {balanced:.0%}, best basket {hit:.1%}, "
            f"repaired gap {best - objective(exact):.1e}"
        )

    bits = "".join(map(str, np.random.default_rng(0).integers(0, 2, n)))
    repaired = problem.decode_fn(problem.repair_infeasible_bitstring(bits))
    print(
        f"  {'random + repair':<15} gap {objective(repaired) - objective(exact):.1e}\n"
    )


def allocate_weights(backend, sigma: np.ndarray) -> None:
    n, n_steps = 3, 7
    problem = PortfolioAllocationProblem(
        MU[:n], sigma[:n, :n], n_steps=n_steps, risk_tolerance=RISK_TOLERANCE
    )
    print(f"Allocation: weights of {TICKERS[:n]} in steps of 1/{n_steps}")
    pce = PCE(
        problem,
        encoding=PolyEncoding(),
        n_layers=2,
        optimizer=MonteCarloOptimizer(population_size=10),
        max_iterations=10,
        backend=backend,
        seed=7,
    )
    print(f"  {pce.n_vars} binary variables (3 per asset) on {pce.n_qubits} PCE qubits")
    pce.run()
    feasible = pce.get_top_solutions(n=None, feasibility="filter")
    print(f"  feasible before repair: {sum(s.prob for s in feasible):.0%} of samples")
    best = pce.get_top_solutions(n=1, include_decoded=True, feasibility="repair")[0]
    shown = ", ".join(f"{t} {w:.0%}" for t, w in zip(TICKERS, best.decoded))
    _print_metrics("PCE", shown, problem.metrics(best.bitstring))
    energy = best.energy

    grid = [
        np.array(k) / n_steps for k in itertools.product(range(n_steps + 1), repeat=n)
    ]
    grid = [w for w in grid if np.isclose(w.sum(), 1.0)]
    exact = min(grid, key=lambda w: w @ sigma[:n, :n] @ w - RISK_TOLERANCE * MU[:n] @ w)
    exact_energy = exact @ sigma[:n, :n] @ exact - RISK_TOLERANCE * MU[:n] @ exact
    print(
        "  Exhaustive "
        + ", ".join(f"{t} {w:.0%}" for t, w in zip(TICKERS, exact))
        + f"  objective gap: {energy - exact_energy:.1e}"
    )


if __name__ == "__main__":
    backend = get_backend(shots=5000)
    sigma = _covariance()
    select_assets(backend, sigma)
    select_by_sector(backend)
    allocate_weights(backend, sigma)
