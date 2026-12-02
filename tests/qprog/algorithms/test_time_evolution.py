# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import math
import warnings

import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from divi.backends import ExecutionResult, MaestroConfig
from divi.circuits import DEFAULT_PRECISION
from divi.circuits._payloads import flatten_bound_payloads
from divi.circuits.quepp import QuEPP
from divi.circuits.zne import ZNE, RichardsonExtrapolator
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    QDrift,
    TrotterizationResult,
    TrotterizationStrategy,
)
from divi.pipeline import PipelineCadence
from divi.pipeline.stages import MeasurementStage
from divi.qprog.algorithms import TimeEvolution
from divi.qprog.initial_states import (
    CustomPerQubitState,
    OnesState,
    SuperpositionState,
    ZerosState,
)
from divi.reporting._events import ProgressEvent, TerminalStatus
from tests._helpers import exact_match
from tests.qprog._program_contracts import ObservableMeasuringContractsBase


def _evolution_pipeline(te):
    """The program's single pipeline for the evolution measurement protocol."""
    return te._build_preprocessor_pipeline(te._evolution_preprocessor())


def _op(terms, n_qubits: int) -> SparsePauliOp:
    """``[(paulis, qubits, coeff), ...]`` over an explicit register.

    Observables are width-checked against the cost circuit, so the register a
    term sits in is part of its meaning, not an incidental detail.
    """
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n_qubits)


# Single-qubit
_H_X_PLUS_Z = _op([("X", [0], 1.0), ("Z", [0], 1.0)], 1)
_Z0_1Q = _op([("Z", [0], 1.0)], 1)

# Two-qubit
_H_Z0_Z1 = _op([("Z", [0], 0.5), ("Z", [1], 0.3)], 2)
_Z0_2Q = _op([("Z", [0], 1.0)], 2)
_Z1_2Q = _op([("Z", [1], 1.0)], 2)
_H_X0_PLUS_X1 = _op([("X", [0], 1.0), ("X", [1], 1.0)], 2)
_H_HEIS_XX = _op([("XX", [0, 1], 1.0), ("YY", [0, 1], 1.0)], 2)
_H_HEIS_XXX = _op([("XX", [0, 1], 1.0), ("YY", [0, 1], 1.0), ("ZZ", [0, 1], 1.0)], 2)

# Sampled probabilities at 5000 shots: σ ≈ 0.0061 at p = 0.25, so about 5σ.
_PROB_TOL = 0.03

# Tolerance for QDrift expval comparisons (sampling noise + shot noise)
_QDRIFT_EXPVAL_TOL = 0.15


def _tfim(n_qubits: int) -> SparsePauliOp:
    """Open-chain TFIM ``-Σ Z_q Z_{q+1} - Σ X_q``."""
    return _op(
        [("ZZ", [q, q + 1], -1.0) for q in range(n_qubits - 1)]
        + [("X", [q], -1.0) for q in range(n_qubits)],
        n_qubits,
    )


_TFIM_3Q = _tfim(3)
# TFIM plus odd-Y terms, so StateDRIFT sees non-zero rotation slopes.
_STATE_DRIFT_HAMILTONIAN = _TFIM_3Q + _op([("Y", [1], 0.4), ("YX", [0, 2], 0.3)], 3)
_Z0_3Q = _op([("Z", [0], 1.0)], 3)
_STATE_DRIFT_QDRIFT = dict(
    sampling_budget=4,
    seed=0,
    n_hamiltonians_per_iteration=20,
    sampling_strategy="state_drift",
)


class _PassThroughStrategy(TrotterizationStrategy):
    """Custom strategy on the plain protocol: the Hamiltonian, unchanged."""

    def process_hamiltonian(self, spec, *, n_steps=1, rng=None):
        return TrotterizationResult(spec.hamiltonian.simplify())


def _state_drift_program(backend, strategy, **overrides) -> TimeEvolution:
    """TimeEvolution of ``_STATE_DRIFT_HAMILTONIAN`` measuring Z₀ from ``|0+1⟩``."""
    return TimeEvolution(
        **{
            "hamiltonian": _STATE_DRIFT_HAMILTONIAN,
            "trotterization_strategy": strategy,
            "time": 0.05,
            "n_steps": 2,
            "initial_state": CustomPerQubitState("0+1"),
            "observable": _Z0_3Q,
            "backend": backend,
            **overrides,
        }
    )


# ⟨000|H|000⟩, conserved by exact evolution from the default |000⟩ state.
_TFIM_3Q_ENERGY = -2.0


def _qdrift_tfim_energy(n_steps: int, backend) -> float:
    """⟨H⟩ after seeded weighted QDrift evolution of ``_TFIM_3Q`` for t = 0.8."""
    te = TimeEvolution(
        hamiltonian=_TFIM_3Q,
        time=0.8,
        n_steps=n_steps,
        observable=_TFIM_3Q,
        trotterization_strategy=QDrift(
            sampling_budget=10,
            seed=0,
            n_hamiltonians_per_iteration=100,
            sampling_strategy="weighted",
        ),
        backend=backend,
    )
    return te.run().results


def _unit_expval_submit(payloads, **kwargs):
    """Return 1.0 for every requested ``ham_ops`` term on every circuit."""
    ham_ops = kwargs.get("ham_ops", "")
    payload = {op: 1.0 for op in (ham_ops.split(";") if ham_ops else [])}
    return ExecutionResult(
        results=[
            {"label": label, "results": payload.copy()}
            for label in flatten_bound_payloads(payloads)
        ]
    )


@pytest.fixture
def two_qubit_hamiltonian():
    return _H_Z0_Z1


class TestTimeEvolutionInitialization:
    def test_initialization_defaults(self, two_qubit_hamiltonian, dummy_simulator):
        te = TimeEvolution(hamiltonian=two_qubit_hamiltonian, backend=dummy_simulator)

        assert (te.time, te.n_steps, te.order) == (1.0, 1, 1)
        assert te.n_qubits == 2
        assert isinstance(te.initial_state, ZerosState)
        assert isinstance(te.trotterization_strategy, ExactTrotterization)
        assert te.observable is None

    def test_initialization_requires_backend(self, two_qubit_hamiltonian):
        with pytest.raises(ValueError, match="requires a backend"):
            TimeEvolution(hamiltonian=two_qubit_hamiltonian, backend=None)

    def test_a_constant_hamiltonian_leaves_the_state_unchanged(
        self, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=2.0 * SparsePauliOp("II"),
            observable=SparsePauliOp("ZI"),
            backend=default_test_simulator,
        ).run()

        assert te.results == pytest.approx(1.0)

    def test_initialization_invalid_initial_state(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        with pytest.raises(
            TypeError,
            match=exact_match(
                "initial_state must be an InitialState instance, got str"
            ),
        ):
            TimeEvolution(
                hamiltonian=two_qubit_hamiltonian,
                initial_state="Invalid",
                backend=default_test_simulator,
            )

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"n_steps": 0}, "n_steps must be a positive integer, got 0."),
            ({"n_steps": True}, "n_steps must be a positive integer, got True."),
            ({"n_steps": 1.5}, "n_steps must be a positive integer, got 1.5."),
            ({"order": 0}, "order must be 1 or an even integer >= 2, got 0."),
            ({"order": 3}, "order must be 1 or an even integer >= 2, got 3."),
            ({"order": True}, "order must be 1 or an even integer >= 2, got True."),
            ({"order": 2.0}, "order must be 1 or an even integer >= 2, got 2.0."),
        ],
        ids=[
            "zero-steps",
            "bool-steps",
            "float-steps",
            "zero-order",
            "odd-order",
            "bool-order",
            "float-order",
        ],
    )
    def test_initialization_rejects_bad_trotter_settings(
        self, two_qubit_hamiltonian, dummy_simulator, kwargs, message
    ):
        with pytest.raises(ValueError, match=exact_match(message)):
            TimeEvolution(
                hamiltonian=two_qubit_hamiltonian, backend=dummy_simulator, **kwargs
            )

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8])
    def test_trotter_settings_accept_numpy_integers_as_plain_ints(
        self, two_qubit_hamiltonian, dummy_simulator, dtype
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=dummy_simulator,
            n_steps=dtype(2),
            order=dtype(2),
        )

        assert (te.n_steps, te.order) == (2, 2)
        assert type(te.n_steps) is int and type(te.order) is int

    def test_observables_accept_a_numpy_array(
        self, two_qubit_hamiltonian, dummy_simulator
    ):
        observables = np.empty(2, dtype=object)
        observables[0], observables[1] = _Z0_2Q, _Z1_2Q

        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=dummy_simulator,
            observable=observables,
        )

        assert te.observable == (_Z0_2Q, _Z1_2Q)

    def test_template_requires_its_parameter(
        self, two_qubit_hamiltonian, dummy_simulator
    ):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "_template_meta and _template_param must be provided together; "
                "got _template_param=None."
            ),
        ):
            TimeEvolution(
                hamiltonian=two_qubit_hamiltonian,
                backend=dummy_simulator,
                _template_meta=object(),
            )


class TestTimeEvolutionGenerateCircuits:
    def test_evolution_routine_declares_a_one_time_cadence(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """``run()`` measures the evolved state once; no optimizer re-evaluates it."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=default_test_simulator,
        )
        (routine,) = te._preprocessors()
        assert routine.cadence is PipelineCadence.ONCE

    def test_pipeline_exact_trotterization_one_circuit(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            trotterization_strategy=ExactTrotterization(),
            backend=default_test_simulator,
        )
        env = te._build_pipeline_env()
        trace = _evolution_pipeline(te).run_forward_pass(te._initial_spec(), env)
        assert len(trace.final_batch) == 1

    def test_pipeline_qdrift_multiple_circuits(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            trotterization_strategy=QDrift(
                sampling_budget=2,
                seed=42,
                n_hamiltonians_per_iteration=3,
            ),
            backend=default_test_simulator,
        )
        env = te._build_pipeline_env()
        trace = _evolution_pipeline(te).run_forward_pass(te._initial_spec(), env)
        # QDrift with 3 samples → at least 3 circuits
        assert len(trace.final_batch) >= 3

    def test_pipeline_qdrift_draws_for_every_trotter_step(
        self, mocker, two_qubit_hamiltonian, default_test_simulator
    ):
        spy = mocker.spy(QDrift, "process_hamiltonian_batch")
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            trotterization_strategy=QDrift(sampling_budget=2, seed=42),
            n_steps=3,
            backend=default_test_simulator,
        )
        _evolution_pipeline(te).run_forward_pass(
            te._initial_spec(), te._build_pipeline_env()
        )
        assert spy.call_args.kwargs["n_steps"] == 3


class TestTimeEvolutionRun:
    def test_run_uses_one_direct_session_and_closes_it_on_failure(
        self, two_qubit_hamiltonian, default_test_simulator, mocker
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=default_test_simulator,
        )
        mocker.patch.object(
            te, "evaluate", side_effect=RuntimeError("evolution failed")
        )
        session = mocker.MagicMock()
        session.__enter__.return_value = session
        direct = mocker.patch(
            "divi.reporting._session.ProgressSession.direct",
            return_value=session,
        )

        with pytest.raises(RuntimeError, match="evolution failed"):
            te.run()

        direct.assert_called_once()
        session.__enter__.assert_called_once_with()
        assert session.__exit__.call_count == 1
        assert session.__exit__.call_args.args[0] is RuntimeError

    def test_run_emits_typed_completion(
        self, two_qubit_hamiltonian, mocker, recording_direct_sessions
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=mocker.MagicMock(),
        )
        mocker.patch.object(te, "evaluate", return_value={0: {"0": 1.0}})

        te.run()

        session = recording_direct_sessions[0]
        assert (
            ProgressEvent.finish(
                te._progress_key,
                TerminalStatus.SUCCESS,
                detail="Finished successfully!",
            )
            in session.emitted
        )
        assert session.state.get(te._progress_key).completed == 1

    def test_run_probs_mode(self, two_qubit_hamiltonian, default_test_simulator):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 1
        assert te.total_run_time >= 0
        probs = te.results
        assert isinstance(probs, dict)
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
        assert te.probabilities() is probs

    def test_probabilities_rejects_expectation_value_mode(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=_Z0_2Q,
            backend=default_test_simulator,
        )
        te.run()

        with pytest.raises(
            RuntimeError,
            match=exact_match(
                "TimeEvolution was run in expectation-value mode; use "
                ".expval() instead of .probabilities()."
            ),
        ):
            te.probabilities()

    def test_run_rejects_unknown_keywords(self, two_qubit_hamiltonian, dummy_simulator):
        te = TimeEvolution(hamiltonian=two_qubit_hamiltonian, backend=dummy_simulator)

        with pytest.raises(
            TypeError,
            match=exact_match(
                "TimeEvolution.run() got unexpected keyword argument(s): bogus."
            ),
        ):
            te.run(bogus=1)

    def test_run_initial_state_superposition(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            initial_state=SuperpositionState(),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count == 1
        for bitstring in ("00", "01", "10", "11"):
            assert te.results.get(bitstring, 0.0) == pytest.approx(0.25, abs=_PROB_TOL)

    def test_run_initial_state_ones(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """|11⟩ is an eigenstate of the Z-diagonal Hamiltonian, so it stays put."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            initial_state=OnesState(),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count == 1
        assert te.results == pytest.approx({"11": 1.0}, abs=1e-9)

    def test_single_term_hamiltonian_fallback(self, default_test_simulator):
        """ExactTrotterization with keep_top_n=1 keeps only 0.5·X, so |0⟩ rotates
        to P(1) = sin²(0.5·t); keeping the 0.3·Y term too would give ≈0.082."""
        h = _op([("X", [0], 0.5), ("Y", [0], 0.3)], 1)
        te = TimeEvolution(
            hamiltonian=h,
            trotterization_strategy=ExactTrotterization(keep_top_n=1),
            time=0.5,
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count == 1
        assert te.results.get("1", 0.0) == pytest.approx(
            math.sin(0.5 * 0.5) ** 2, abs=0.015
        )


class TestTimeEvolutionObservable:
    def test_run_with_observable_shot_backend(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """|00⟩ is an eigenstate of the Z-diagonal Hamiltonian, so ⟨Z₀⟩ stays 1."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=_Z0_2Q,
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 1
        assert te.results == pytest.approx(1.0, abs=1e-9)

    def test_pennylane_observable_is_lifted_onto_the_register(
        self, qp, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=qp.Z(0),
            backend=default_test_simulator,
        )

        te.run()

        assert te.results == pytest.approx(1.0, abs=1e-9)

    def test_run_with_observable_expval_backend_multi_term(
        self, two_qubit_hamiltonian, dummy_expval_backend, mocker
    ):
        mocker.patch.object(
            dummy_expval_backend,
            "submit_circuits",
            side_effect=_unit_expval_submit,
        )

        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=_Z0_2Q + _Z1_2Q,
            backend=dummy_expval_backend,
        )
        te.run()
        assert te.total_circuit_count >= 1
        assert te.results is not None
        assert te.results == pytest.approx(2.0)


class TestTimeEvolutionMultiObservable:
    """Multiple ``observable`` entries → results is a list[float] in input order."""

    def test_list_observables_normalised_to_tuple(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """``observable=[...]`` is normalised to a tuple so downstream
        ``isinstance(..., tuple)`` checks fire."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=[_Z0_2Q, _Z1_2Q],
            backend=default_test_simulator,
        )
        assert isinstance(te.observable, tuple)
        assert len(te.observable) == 2

    def test_tuple_observable_returns_list_of_floats(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=(_Z0_2Q, _Z1_2Q),
            backend=default_test_simulator,
        )
        te.run()
        assert isinstance(te.results, list)
        assert all(isinstance(v, float) for v in te.results)
        assert te.results == pytest.approx([1.0, 1.0], abs=1e-9)

    def test_single_observable_returns_float(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """Single (non-tuple) observable keeps the scalar result contract."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=_Z0_2Q,
            backend=default_test_simulator,
        )
        te.run()
        assert isinstance(te.results, float)

    def test_multi_observable_matches_per_observable_runs(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """For commuting observables on a noiseless backend, the multi
        run produces the same per-observable values as one TimeEvolution
        per observable."""
        common = dict(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
        )
        te_multi = TimeEvolution(
            **common,
            observable=(_Z0_2Q, _Z1_2Q),
            backend=default_test_simulator,
        )
        te_multi.run()

        te_solo_0 = TimeEvolution(
            **common, observable=_Z0_2Q, backend=default_test_simulator
        )
        te_solo_0.run()
        te_solo_1 = TimeEvolution(
            **common, observable=_Z1_2Q, backend=default_test_simulator
        )
        te_solo_1.run()

        assert te_multi.results[0] == pytest.approx(te_solo_0.results, abs=1e-9)
        assert te_multi.results[1] == pytest.approx(te_solo_1.results, abs=1e-9)


class TestTimeEvolutionExpvalAccessor:
    """``.expval()`` mirrors ``.results`` for both single- and multi-observable
    runs and rejects only the probability-mode case."""

    def test_expval_returns_scalar_for_single_observable(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=_Z0_2Q,
            backend=default_test_simulator,
        )
        te.run()
        out = te.expval()
        assert isinstance(out, float)
        assert out == te.results

    def test_expval_returns_list_for_multi_observable(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=[_Z0_2Q, _Z1_2Q],
            backend=default_test_simulator,
        )
        te.run()
        out = te.expval()
        assert isinstance(out, list)
        assert len(out) == 2
        assert all(isinstance(v, float) for v in out)
        assert out == te.results

    def test_expval_rejects_probability_mode(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            backend=default_test_simulator,
        )
        te.run()
        with pytest.raises(
            RuntimeError,
            match=exact_match(
                "TimeEvolution was run in probability mode; use "
                ".probabilities() instead of .expval()."
            ),
        ):
            te.expval()

    def test_expval_returns_list_via_expval_native_backend(
        self, two_qubit_hamiltonian, dummy_expval_backend, mocker
    ):
        """Multi-obs expval() works through an expval-native backend, not just
        shot-based simulators. Pins the contract for QoroService and Maestro
        analytical paths."""

        mocker.patch.object(
            dummy_expval_backend,
            "submit_circuits",
            side_effect=_unit_expval_submit,
        )
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=[_Z0_2Q, _Z1_2Q],
            backend=dummy_expval_backend,
        )
        te.run()
        out = te.expval()
        assert isinstance(out, list)
        assert len(out) == 2
        assert all(isinstance(v, float) for v in out)

    def test_expval_raises_before_run(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """``expval()`` before ``run()`` raises a clear runtime error."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=_Z0_2Q,
            backend=default_test_simulator,
        )
        with pytest.raises(RuntimeError, match=r"Call \.run\(\) first"):
            te.expval()


class TestTimeEvolutionSingleItemListPreserved:
    """``observable=[O]`` (an explicit single-item list) opts the user
    into the multi-observable API: results stay as a length-1 ``list``
    rather than being squeezed to a scalar."""

    def test_single_item_list_returns_length_one_list(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=[_Z0_2Q],
            backend=default_test_simulator,
        )
        te.run()
        assert isinstance(te.results, list)
        assert len(te.results) == 1
        assert isinstance(te.results[0], float)

    def test_single_item_tuple_returns_length_one_list(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            time=0.5,
            observable=(_Z0_2Q,),
            backend=default_test_simulator,
        )
        te.run()
        assert isinstance(te.results, list)
        assert len(te.results) == 1


class TestTimeEvolutionCompletedCheckpointing:
    @pytest.mark.parametrize(
        ("observable", "results"),
        [
            (None, {"00": 0.75, "11": 0.25}),
            (_Z0_2Q, 0.25),
            ((_Z0_2Q, _Z1_2Q), [0.25, -0.5]),
        ],
        ids=["probabilities", "scalar-expval", "multiple-expvals"],
    )
    def test_completed_state_round_trips_without_backend_work(
        self,
        two_qubit_hamiltonian,
        dummy_simulator,
        tmp_path,
        mocker,
        observable,
        results,
    ):
        source = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=observable,
            backend=dummy_simulator,
        )
        source._results["evolved_state_measurement"] = results
        checkpoint = source._make_checkpoint(tmp_path)

        target = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=observable,
            backend=dummy_simulator,
        )
        submit = mocker.spy(dummy_simulator, "submit_circuits")
        target._restore_checkpoint(checkpoint.model_dump_json(), tmp_path)

        assert "phase" not in checkpoint.model_dump()
        assert target.results == results
        submit.assert_not_called()

    def test_save_rejects_a_program_without_results(
        self, two_qubit_hamiltonian, dummy_simulator, tmp_path
    ):
        program = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=dummy_simulator,
        )

        with pytest.raises(
            RuntimeError,
            match=exact_match("TimeEvolution has no completed results to checkpoint."),
        ):
            program._make_checkpoint(tmp_path)


class TestTimeEvolutionQDrift:
    def test_expval_shot_backend_qdrift_aggregation(self, default_test_simulator):
        """QDrift with observable on shot backend averages expvals across samples."""
        te = TimeEvolution(
            hamiltonian=_op([("X", [0], 1.0)], 1),
            observable=_Z0_1Q,
            trotterization_strategy=QDrift(
                sampling_budget=1,
                seed=42,
                n_hamiltonians_per_iteration=2,
            ),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count == 2
        assert te.results is not None

    def test_multi_sample_qdrift_expval_vs_sampling(
        self, default_test_simulator, make_maestro_simulator
    ):
        """Multi-sample QDrift: expval backend and sampling backend agree."""
        hamiltonian = _op([("ZZ", [0, 1], -1.0), ("X", [0], -1.0), ("X", [1], -1.0)], 2)
        qdrift_kwargs = dict(
            sampling_budget=50,
            seed=42,
            n_hamiltonians_per_iteration=10,
            sampling_strategy="weighted",
        )
        common = dict(
            hamiltonian=hamiltonian,
            time=0.8,
            n_steps=1,
            observable=hamiltonian,
        )

        te_expval = TimeEvolution(
            **common,
            trotterization_strategy=QDrift(**qdrift_kwargs),
            backend=default_test_simulator,
        )
        te_expval.run()

        te_sampling = TimeEvolution(
            **common,
            trotterization_strategy=QDrift(**qdrift_kwargs),
            backend=make_maestro_simulator(
                force_sampling=True, maestro_config=MaestroConfig(seed=42)
            ),
        )
        te_sampling.run()

        assert abs(te_expval.results - te_sampling.results) < _QDRIFT_EXPVAL_TOL

    def test_programs_sharing_a_state_drift_strategy_keep_their_own_evolution(
        self, default_test_simulator
    ):
        """One strategy instance shared by programs of different time,
        observable or state gives each program what a strategy of its own
        would, so neither the densities cache nor the pipeline cache mixes
        them up."""
        variants = [
            {},
            {"time": 0.1},
            {"observable": _op([("Z", [2], 1.0)], 3)},
            {"initial_state": CustomPerQubitState("1+0")},
        ]
        shared = QDrift(**_STATE_DRIFT_QDRIFT)
        shared_results = [
            _state_drift_program(default_test_simulator, shared, **variant)
            .run()
            .results
            for variant in variants
        ]
        own_results = [
            _state_drift_program(
                default_test_simulator, QDrift(**_STATE_DRIFT_QDRIFT), **variant
            )
            .run()
            .results
            for variant in variants
        ]
        assert shared_results == own_results
        assert len(set(shared_results)) == len(variants)

    def test_custom_strategy_gets_the_evolution(self, default_test_simulator, mocker):
        """A custom strategy receives the program's initial state, observable
        and time with the Hamiltonian, and runs like the built-in one."""
        spy = mocker.spy(_PassThroughStrategy, "process_hamiltonian")
        custom = _state_drift_program(
            default_test_simulator, _PassThroughStrategy(), n_steps=20
        )
        exact = _state_drift_program(
            default_test_simulator, ExactTrotterization(), n_steps=20
        )
        assert custom.run().results == pytest.approx(exact.run().results, abs=1e-12)

        spec = spy.call_args.args[1]
        assert spec.initial_state is custom.initial_state
        assert spec.observable is custom.observable
        assert spec.time == custom.time

    def test_state_drift_runs_and_matches_exact_evolution(self, default_test_simulator):
        te = _state_drift_program(default_test_simulator, QDrift(**_STATE_DRIFT_QDRIFT))
        exact = _state_drift_program(
            default_test_simulator, ExactTrotterization(), n_steps=20
        )
        assert te.run().results == pytest.approx(exact.run().results, abs=0.02)

    @pytest.mark.parametrize(
        "observable, message",
        [
            (
                None,
                "sampling_strategy='state_drift' needs exactly one observable, got none.",
            ),
            (
                [_Z0_3Q, _Z0_3Q],
                "sampling_strategy='state_drift' needs exactly one observable, got 2.",
            ),
        ],
        ids=["none", "several"],
    )
    def test_state_drift_needs_one_observable(
        self, dummy_simulator, observable, message
    ):
        program = _state_drift_program(
            dummy_simulator, QDrift(**_STATE_DRIFT_QDRIFT), observable=observable
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            program.run()

    def test_state_drift_needs_numeric_time(self, dummy_simulator):
        program = _state_drift_program(
            dummy_simulator, QDrift(**_STATE_DRIFT_QDRIFT), time=Parameter("t")
        )
        with pytest.raises(
            TypeError,
            match=exact_match(
                "sampling_strategy='state_drift' needs a numeric time, got Parameter."
            ),
        ):
            program.run()


@pytest.mark.e2e
class TestTimeEvolutionE2E:
    """E2E tests with well-known Hamiltonians and quantitative checks against analytic results."""

    def test_h_x0_plus_x1_zeros_evolves_to_11(self, default_test_simulator):
        """H=X₀+X₁ (2-qubit, commuting): |00⟩ at t=π/2 → |11⟩, P(11)=1."""
        te = TimeEvolution(
            hamiltonian=_H_X0_PLUS_X1,
            time=math.pi / 2,
            backend=default_test_simulator,
        )
        te.run()
        assert te.results == pytest.approx({"11": 1.0}, abs=1e-9)

    def test_h_x_plus_z_full_rotation(self, default_test_simulator):
        """H=X+Z (1-qubit, non-commuting): |0⟩ at t=π/√2 → |0⟩ (full Bloch rotation)."""
        te = TimeEvolution(
            hamiltonian=_H_X_PLUS_Z,
            time=math.pi / math.sqrt(2),
            n_steps=10,
            backend=default_test_simulator,
        )
        te.run()
        # The 10-step Trotter error leaves P(1) = 8.7e-5, about 0.4 counts in
        # 5000 shots; 2e-3 is ten counts.
        assert te.results.get("1", 0.0) <= 2e-3
        assert sum(te.results.values()) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(
        "hamiltonian",
        [
            pytest.param(_H_HEIS_XX, id="xx"),
            pytest.param(_H_HEIS_XXX, id="xxx"),
        ],
    )
    def test_heisenberg_superposition_uniform(
        self, default_test_simulator, hamiltonian
    ):
        """Heisenberg XX (X₀X₁+Y₀Y₁, non-commuting) and XXX (+Z₀Z₁): |++⟩ stays
        uniform, P(·)=0.25."""
        te = TimeEvolution(
            hamiltonian=hamiltonian,
            time=math.pi / 4,
            initial_state=SuperpositionState(),
            backend=default_test_simulator,
        )
        te.run()
        probs = te.results
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)
        for key in ("00", "01", "10", "11"):
            assert 0.25 - _PROB_TOL <= probs.get(key, 0.0) <= 0.25 + _PROB_TOL

    def test_heisenberg_xxx_ones_stays_eigenstate(self, default_test_simulator):
        """Heisenberg XXX: |11⟩ is triplet eigenstate, P(11)=1."""
        te = TimeEvolution(
            hamiltonian=_H_HEIS_XXX,
            time=math.pi / 2,
            initial_state=OnesState(),
            backend=default_test_simulator,
        )
        te.run()
        assert te.results == pytest.approx({"11": 1.0}, abs=1e-9)

    def test_qdrift_commuting_stays_eigenstate(self, default_test_simulator):
        """QDrift H=Z₀+Z₁: |00⟩ is eigenstate, multi-sample average P(00)=1."""
        te = TimeEvolution(
            hamiltonian=_H_Z0_Z1,
            time=0.5,
            trotterization_strategy=QDrift(
                sampling_budget=2,
                seed=42,
                n_hamiltonians_per_iteration=3,
            ),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 3
        assert te.results == pytest.approx({"00": 1.0}, abs=1e-9)

    def test_qdrift_keep_top_n_evolves_correctly(self, default_test_simulator):
        """QDrift with keep_top_n=1: H=X₀+X₁, |00⟩ at t=π/2 → P(11)=1."""
        te = TimeEvolution(
            hamiltonian=_H_X0_PLUS_X1,
            time=math.pi / 2,
            trotterization_strategy=QDrift(
                keep_top_n=1,
                sampling_budget=1,
                seed=42,
                n_hamiltonians_per_iteration=3,
            ),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 3
        assert te.results == pytest.approx({"11": 1.0}, abs=1e-9)

    def test_qdrift_heisenberg_xx_superposition_uniform(self, default_test_simulator):
        """QDrift Heisenberg XX (product operators): |++⟩ stays uniform, P(·)=0.25."""
        te = TimeEvolution(
            hamiltonian=_H_HEIS_XX,
            time=math.pi / 4,
            initial_state=SuperpositionState(),
            trotterization_strategy=QDrift(
                sampling_budget=2,
                seed=42,
                n_hamiltonians_per_iteration=5,
            ),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 5
        probs = te.results
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)
        for key in ("00", "01", "10", "11"):
            assert 0.25 - _PROB_TOL <= probs.get(key, 0.0) <= 0.25 + _PROB_TOL

    def test_qdrift_heisenberg_xxx_ones_stays_eigenstate(self, default_test_simulator):
        """QDrift Heisenberg XXX: |11⟩ triplet eigenstate, P(11)=1."""
        te = TimeEvolution(
            hamiltonian=_H_HEIS_XXX,
            time=math.pi / 2,
            initial_state=OnesState(),
            trotterization_strategy=QDrift(
                sampling_budget=3,
                seed=42,
                n_hamiltonians_per_iteration=5,
            ),
            backend=default_test_simulator,
        )
        te.run()
        assert te.total_circuit_count >= 5
        assert te.results == pytest.approx({"11": 1.0}, abs=1e-9)

    def test_qdrift_tfim_non_commuting_expval(self, default_test_simulator):
        """QDrift TFIM 4q (non-commuting ZZ+X): Campbell's protocol matches exact."""
        hamiltonian = _tfim(4)

        te_exact = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.8,
            n_steps=10,
            observable=hamiltonian,
            trotterization_strategy=ExactTrotterization(),
            backend=default_test_simulator,
        )
        te_exact.run()

        te_qdrift = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.8,
            n_steps=1,
            observable=hamiltonian,
            trotterization_strategy=QDrift(
                sampling_budget=500,
                seed=42,
                n_hamiltonians_per_iteration=20,
                sampling_strategy="weighted",
            ),
            backend=default_test_simulator,
        )
        te_qdrift.run()

        assert abs(te_exact.results - te_qdrift.results) < _QDRIFT_EXPVAL_TOL

    def test_qdrift_x_plus_z_non_commuting_expval(self, default_test_simulator):
        """QDrift H=X+Z (non-commuting): Campbell's protocol matches exact."""
        hamiltonian = _H_X_PLUS_Z

        te_exact = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.8,
            n_steps=10,
            observable=hamiltonian,
            trotterization_strategy=ExactTrotterization(),
            backend=default_test_simulator,
        )
        te_exact.run()

        te_qdrift = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.8,
            n_steps=1,
            observable=hamiltonian,
            trotterization_strategy=QDrift(
                sampling_budget=50,
                seed=42,
                n_hamiltonians_per_iteration=20,
                sampling_strategy="weighted",
            ),
            backend=default_test_simulator,
        )
        te_qdrift.run()

        assert abs(te_exact.results - te_qdrift.results) < _QDRIFT_EXPVAL_TOL

    @pytest.mark.parametrize(
        "strategy",
        [ExactTrotterization(), QDrift(sampling_budget=3, seed=0)],
        ids=["single-term-exact", "qdrift"],
    )
    def test_mixed_xz_term_evolves_exactly(self, default_test_simulator, strategy):
        """``0.5·X₁Z₀`` from |00⟩ rotates qubit 1 about X: ⟨Z₁⟩(t) = cos(t)."""
        te = TimeEvolution(
            hamiltonian=_op([("XZ", [1, 0], 0.5)], 2),
            time=0.9,
            observable=_op([("Z", [1], 1.0)], 2),
            trotterization_strategy=strategy,
            backend=default_test_simulator,
        )
        te.run()
        assert te.results == pytest.approx(math.cos(0.9), abs=1e-9)

    def test_qdrift_energy_drift_shrinks_with_n_steps(self, default_test_simulator):
        """Fresh draws per step cut the drift from 0.40 to 0.16 between 5 and 20
        steps; replaying one draw every step stays at about 0.52."""
        drift = {
            n_steps: abs(
                _qdrift_tfim_energy(n_steps, default_test_simulator) - _TFIM_3Q_ENERGY
            )
            for n_steps in (5, 20)
        }
        assert drift[20] < 0.6 * drift[5]
        assert drift[20] < 0.33

    def test_qdrift_reduces_circuit_op_count(self, make_maestro_simulator):
        """QDrift with sampling_budget < n_terms produces shallower circuits than exact."""

        # 6-term, 3-qubit Heisenberg chain
        hamiltonian = _op(
            [
                (pauli * 2, [q, q + 1], 1.0)
                for q in range(2)
                for pauli in ("X", "Y", "Z")
            ],
            3,
        )

        # Exact: evolves with all 6 terms across 4 Trotter steps
        backend_exact = make_maestro_simulator(shots=1000, track_depth=True)
        te_exact = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.5,
            n_steps=4,
            trotterization_strategy=ExactTrotterization(),
            backend=backend_exact,
        )
        te_exact.run()
        exact_depth = backend_exact.average_depth()

        # QDrift: samples only 2 of the 6 terms
        backend_qdrift = make_maestro_simulator(shots=1000, track_depth=True)
        te_qdrift = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.5,
            n_steps=4,
            trotterization_strategy=QDrift(sampling_budget=2, seed=42),
            backend=backend_qdrift,
        )
        te_qdrift.run()
        qdrift_depth = backend_qdrift.average_depth()

        assert qdrift_depth < exact_depth, (
            f"QDrift circuit depth ({qdrift_depth}) should be less "
            f"than exact ({exact_depth}) when sampling_budget < n_terms"
        )


@pytest.mark.usefixtures("suppress_quepp_warnings")
class TestTimeEvolutionQEM:
    """Tests for QEM integration in TimeEvolution."""

    @pytest.mark.parametrize(
        "observable, qem_protocol, has_qem, has_twirl",
        [
            pytest.param(_Z0_1Q, None, False, False, id="no_qem_protocol"),
            pytest.param(
                _Z0_1Q,
                QuEPP(truncation_order=1, n_twirls=0),
                True,
                False,
                id="quepp_without_twirls",
            ),
            pytest.param(
                _Z0_1Q,
                QuEPP(truncation_order=1, n_twirls=5),
                True,
                True,
                id="quepp_with_twirls",
            ),
            pytest.param(
                _Z0_1Q,
                ZNE(
                    scale_factors=[1.0, 3.0, 5.0],
                    extrapolator=RichardsonExtrapolator(),
                ),
                True,
                False,
                id="zne",
            ),
            pytest.param(
                None,
                ZNE(scale_factors=[1.0, 3.0]),
                False,
                False,
                id="zne_excluded_in_sampling_mode",
            ),
        ],
    )
    def test_pipeline_stages(
        self, default_test_simulator, observable, qem_protocol, has_qem, has_twirl
    ):
        """QuEPP adds QEMStage, plus PauliTwirlStage when n_twirls>0; ZNE adds
        QEMStage alone, and not at all with no observable (sampling mode, which
        ZNE cannot ride). A plain (non-templated) TimeEvolution binds no
        parameters: the base assembler default is off for non-variational
        programs."""
        te = TimeEvolution(
            hamiltonian=_H_X_PLUS_Z,
            observable=observable,
            backend=default_test_simulator,
            qem_protocol=qem_protocol,
        )
        stage_names = [type(s).__name__ for s in _evolution_pipeline(te).stages]
        assert ("QEMStage" in stage_names) is has_qem
        assert ("PauliTwirlStage" in stage_names) is has_twirl
        assert "ParameterBindingStage" not in stage_names

    def test_quepp_run_produces_mitigated_result(self, default_test_simulator):
        """QuEPP on TimeEvolution produces a scalar result."""
        hamiltonian = _H_X_PLUS_Z

        te = TimeEvolution(
            hamiltonian=hamiltonian,
            time=0.5,
            observable=_Z0_1Q,
            backend=default_test_simulator,
            qem_protocol=QuEPP(truncation_order=1, n_twirls=0),
        )
        te.run()
        assert te.total_circuit_count >= 1
        assert te.total_run_time >= 0
        assert isinstance(te.results, float)
        assert -1.1 <= te.results <= 1.1

    def test_dry_run_with_qem(self, default_test_simulator):
        """TimeEvolution.dry_run works and reports QEM stages."""
        te = TimeEvolution(
            hamiltonian=_H_X_PLUS_Z,
            observable=_Z0_1Q,
            backend=default_test_simulator,
            qem_protocol=QuEPP(truncation_order=1, n_twirls=5),
        )
        reports = te.dry_run()
        assert "evolution" in reports
        report = reports["evolution"]
        stage_names = [s.name for s in report.stages]
        assert any("QEM" in name or "qem" in name.lower() for name in stage_names)

    def test_dry_run_without_qem(self, default_test_simulator):
        """TimeEvolution.dry_run works even without QEM."""
        te = TimeEvolution(
            hamiltonian=_H_X_PLUS_Z,
            observable=_Z0_1Q,
            backend=default_test_simulator,
        )
        reports = te.dry_run()
        assert "evolution" in reports


@pytest.mark.filterwarnings(
    "ignore:Backend supports analytic expectation values:UserWarning"
)
class TestTimeEvolutionMeasurementConfig:
    """``grouping_strategy`` and ``shot_distribution`` kwargs flow into
    the :class:`~divi.pipeline.stages.MeasurementStage` of the program's
    evolution pipeline."""

    @staticmethod
    def _measurement_stage(te: TimeEvolution):
        return next(
            stage
            for stage in _evolution_pipeline(te).stages
            if isinstance(stage, MeasurementStage)
        )

    def test_grouping_strategy_threaded_to_measurement_stage(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=_Z0_2Q,
            grouping_strategy="wires",
            backend=default_test_simulator,
        )
        assert self._measurement_stage(te)._grouping_strategy == "wires"

    def test_shot_distribution_threaded_to_measurement_stage(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=_Z0_2Q,
            shot_distribution="weighted",
            backend=default_test_simulator,
        )
        assert self._measurement_stage(te)._shot_distribution == "weighted"

    def test_explicit_backend_expval_rejected(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """``"_backend_expval"`` is not a valid user-facing strategy."""
        with pytest.raises(ValueError, match="Invalid grouping_strategy"):
            TimeEvolution(
                hamiltonian=two_qubit_hamiltonian,
                observable=_Z0_2Q,
                grouping_strategy="_backend_expval",
                backend=default_test_simulator,
            )

    def test_sampling_mode_accepts_grouping_kwargs(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        """Sampling mode (``observable=None``) stores the kwargs verbatim
        and runs; MeasurementStage's probs branch ignores them."""
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=None,
            grouping_strategy="wires",
            backend=default_test_simulator,
        )
        assert te._grouping_strategy == "wires"
        te.run()
        assert isinstance(te.results, dict)

    def test_multi_observable_with_expval_backend(
        self, two_qubit_hamiltonian, dummy_expval_backend, mocker
    ):
        """Multi-observable circuits stay on ``"qwc"`` and run end-to-end
        on an analytic-expval backend (no auto-flip to ``"_backend_expval"``,
        which only supports single-observable batches)."""

        mocker.patch.object(
            dummy_expval_backend,
            "submit_circuits",
            side_effect=_unit_expval_submit,
        )
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            observable=(_Z0_2Q, _Z1_2Q),
            backend=dummy_expval_backend,
        )
        te.run()
        assert isinstance(te.results, list)
        assert len(te.results) == 2

    def test_qwc_with_single_obs_auto_flips_at_runtime(
        self, two_qubit_hamiltonian, dummy_expval_backend, mocker
    ):
        """Regression guard for the runtime auto-flip: explicit
        ``grouping_strategy="qwc"`` + single observable + expval-capable
        backend must execute through the backend's analytic path
        (``ham_ops`` kwarg present on submit), not via shot-based
        measurement QASMs."""

        submit_mock = mocker.patch.object(
            dummy_expval_backend,
            "submit_circuits",
            side_effect=_unit_expval_submit,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            te = TimeEvolution(
                hamiltonian=two_qubit_hamiltonian,
                observable=_Z0_2Q,
                grouping_strategy="qwc",
                backend=dummy_expval_backend,
            )
            te.run()

        assert te._grouping_strategy == "qwc"
        assert any("ham_ops" in call.kwargs for call in submit_mock.call_args_list)


class TestTimeEvolutionPrecision:
    """``precision`` is read from :class:`~divi.qprog.QuantumProgram` and
    propagated into the produced ``MetaCircuit``."""

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            pytest.param({}, DEFAULT_PRECISION, id="module_default"),
            pytest.param({"precision": 4}, 4, id="explicit"),
        ],
    )
    def test_precision_stored(
        self, two_qubit_hamiltonian, default_test_simulator, kwargs, expected
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian, backend=default_test_simulator, **kwargs
        )
        assert te._precision == expected
        assert te.precision == expected

    def test_precision_propagates_to_meta_circuit(
        self, two_qubit_hamiltonian, default_test_simulator
    ):
        te = TimeEvolution(
            hamiltonian=two_qubit_hamiltonian,
            backend=default_test_simulator,
            precision=3,
        )
        result = te.trotterization_strategy.process_hamiltonian(te._initial_spec())
        meta = te._build_meta_circuit(result, ham_id=0)
        assert meta.precision == 3


class TestObservableMeasuringContracts(ObservableMeasuringContractsBase):
    @pytest.fixture
    def make_program(self, two_qubit_hamiltonian, dummy_simulator):
        def _make(**kwargs):
            return TimeEvolution(
                hamiltonian=two_qubit_hamiltonian,
                backend=dummy_simulator,
                **kwargs,
            )

        return _make
