# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Hashable, Mapping
from numbers import Integral
from typing import Any

import numpy as np

from divi.circuits import MetaCircuit
from divi.hamiltonians._term_ops import _split_identity_terms
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    QDrift,
    TrotterizationStrategy,
    TrotterSpec,
)
from divi.pipeline._chain import _Groups, _Operation, build_mean_affine
from divi.pipeline.abc import (
    ContractViolation,
    GroupResults,
    MetaCircuitBatch,
    PipelineEnv,
    SpecStage,
    StageOutput,
    StageToken,
    average_values,
)


class TrotterSpecStage(SpecStage[TrotterSpec]):
    """SpecStage that turns a Hamiltonian into a batch of MetaCircuits via a TrotterizationStrategy.

    Accepts a :class:`~divi.hamiltonians.trotterization.TrotterSpec`, runs the strategy on
    it to obtain one or more trotterization results, and invokes
    ``meta_circuit_factory(result, ham_id)`` for each.
    """

    preserves_adjoint = True

    @property
    def axis_name(self) -> str:
        return "ham"

    def cache_key_extras(self, env: PipelineEnv) -> tuple[Hashable, ...]:
        """Invalidate the forward-pass cache per evaluation for QDrift.

        QDrift re-samples a fresh batch each optimizer evaluation, seeded
        deterministically from ``env.evaluation_counter``; folding the counter
        into the cache key reuses one sample across the cost and gradient
        passes of a single evaluation, then resamples on the next. Deterministic
        strategies (e.g. ``ExactTrotterization``) declare no extras and stay
        cached for the pipeline's lifetime.
        """
        if isinstance(self._trotterization_strategy, QDrift):
            return (env.evaluation_counter,)
        return ()

    def __init__(
        self,
        trotterization_strategy: TrotterizationStrategy,
        meta_circuit_factory: Callable[..., MetaCircuit],
        *,
        n_steps: int = 1,
    ) -> None:
        """
        Args:
            trotterization_strategy: Strategy for term selection/sampling (e.g. ``ExactTrotterization``, ``QDrift``).
            meta_circuit_factory: Factory callable
                ``(TrotterizationResult, ham_id) -> MetaCircuit``.
            n_steps: Trotter steps each result is drawn for; sampling
                strategies draw independent terms per step.
        """
        super().__init__(name=type(self).__name__)

        if (
            not isinstance(n_steps, Integral)
            or isinstance(n_steps, bool)
            or n_steps < 1
        ):
            raise ValueError(f"n_steps must be a positive integer, got {n_steps}.")
        self._trotterization_strategy = trotterization_strategy
        self._meta_circuit_factory = meta_circuit_factory
        self._n_steps = int(n_steps)

    def _prepare(self, items: TrotterSpec) -> tuple[TrotterizationStrategy, int, dict]:
        """Validate input and compute the shared ``(strategy, n_samples, token)`` tuple.

        Shared between :meth:`expand` and :meth:`dry_expand`.
        """
        if not isinstance(items, TrotterSpec):
            raise TypeError(
                f"TrotterSpecStage expects a TrotterSpec, got {type(items).__name__}"
            )

        terms, _ = _split_identity_terms(items.hamiltonian.simplify(atol=0))

        strategy = self._trotterization_strategy
        n_samples = getattr(strategy, "n_hamiltonians_per_iteration", 1)

        token = {
            "strategy": type(strategy).__name__,
            "n_terms": terms.size,
            "n_qubits": items.hamiltonian.num_qubits,
            "n_samples": n_samples,
        }
        return strategy, n_samples, token

    def expand(
        self, batch: TrotterSpec, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Transform the spec into a keyed batch of MetaCircuits (one per strategy output)."""
        strategy, n_samples, token = self._prepare(batch)

        rng = self._rng_for_evaluation(strategy, env)
        results = strategy.process_hamiltonian_batch(
            batch, n_samples, n_steps=self._n_steps, rng=rng
        )
        metas: MetaCircuitBatch = {
            (("ham", ham_id),): self._meta_circuit_factory(result, ham_id)
            for ham_id, result in enumerate(results)
        }

        return StageOutput(batch=metas, token=token)

    def dry_expand(
        self, batch: TrotterSpec, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Analytic path: build one prototype MetaCircuit, fan it out ``n_samples`` times.

        For stochastic strategies (e.g. QDrift) each sample would in
        principle produce a slightly different DAG. Dry runs only count
        circuits, so a single prototype from ham_id=0 is reused — saving
        (n_samples - 1) expensive factory invocations. For the dominant
        deterministic case (``ExactTrotterization`` with ``n_samples=1``)
        this reduces to the same single factory call as :meth:`expand`.
        """
        strategy, n_samples, token = self._prepare(batch)

        prototype = self._meta_circuit_factory(
            strategy.process_hamiltonian(
                batch,
                n_steps=self._n_steps,
                rng=self._rng_for_evaluation(strategy, env),
            ),
            0,
        )
        metas: MetaCircuitBatch = {
            (("ham", ham_id),): prototype for ham_id in range(n_samples)
        }
        return StageOutput(batch=metas, token=token)

    @staticmethod
    def _rng_for_evaluation(
        strategy: TrotterizationStrategy,
        env: PipelineEnv,
    ):
        if not isinstance(strategy, QDrift):
            return None
        if strategy.seed is None:
            if env.base_seed is None:
                return None
            # Unseeded: derive from the fixed per-program base entropy keyed by
            # the evaluation counter, so the cost and metric pipelines draw the
            # same cohort within one evaluation (env.rng is shared/mutable and
            # would diverge between passes).
            return np.random.default_rng(
                np.random.SeedSequence([env.base_seed, env.evaluation_counter])
            )
        return np.random.default_rng(
            np.random.SeedSequence([strategy.seed, env.evaluation_counter])
        )

    def introspect(
        self, batch: MetaCircuitBatch, env: PipelineEnv, token: StageToken
    ) -> dict[str, Any]:
        info = dict(token)
        # ExactTrotterization is deterministic — its n_samples is structurally
        # always 1 and adds no information for the user. For stochastic
        # strategies (QDrift et al.) the count is a load-bearing knob.
        if info.get("strategy") == "ExactTrotterization":
            info.pop("n_samples", None)
        return info

    def reduce(
        self,
        results: GroupResults,
        env: PipelineEnv,
        token: StageToken,
        *,
        key: Mapping[str, Any],
    ) -> Any:
        """The mean over the sampled Hamiltonians."""
        return average_values(list(results.values()))

    def _build_operations(
        self, groups: _Groups, token: StageToken, env: PipelineEnv
    ) -> list[_Operation] | None:
        return [build_mean_affine(groups)]

    def reject_derivative(self, env: PipelineEnv) -> None:
        """Refuse a sampling Trotterization, whose sampled Hamiltonians differ from
        run to run."""
        if not isinstance(self._trotterization_strategy, ExactTrotterization):
            raise ContractViolation(
                "Pipeline derivatives cannot follow a sampling Trotterization: "
                "its sampled Hamiltonians differ from run to run."
            )
