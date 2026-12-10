# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import gc
import os
import re
import threading
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event, Thread

import maestro
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate, XXPlusYYGate
from qiskit.quantum_info import SparsePauliOp, random_unitary

import divi.backends.runners._maestro as maestro_module
from divi.backends import MaestroConfig, MaestroSimulator
from divi.backends.runners._maestro import _circuit_seed, _run_with_cancellation
from divi.exceptions import (
    ExecutionCancelledError,
    IncrementalEvolutionUnavailableError,
    VJPUnavailableError,
)
from divi.pipeline._compilation import _build_preamble
from tests._helpers import exact_match
from tests.backends._circuit_runner_contracts import (
    CONTRACT_TEST_SHOTS,
    QASM_DEPTH_2,
    QASM_DEPTH_3,
    QASM_MINIMAL,
    QASM_X_ON_FIRST_QUBIT,
    SyncRunnerContractsBase,
)
from tests.backends._helpers import (
    SHOT_GROUPS_WITH_HAM_OPS_MESSAGE,
    UNMEASURED_QASM,
    bind_row,
    build_unmeasured_message,
    padding_warning,
    parametric_payload,
    uncovered_circuits_message,
)

_BELL_QASM = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
    "h q[0];\ncx q[0], q[1];\n"
    "measure q[0] -> c[0];\nmeasure q[1] -> c[1];\n"
)


_OUT_OF_MEMORY = (
    "Maestro ran out of memory simulating 2 qubits with simulation type Statevector."
)


_ID_QASM = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
    "id q[0];\nmeasure q[0] -> c[0];\n"
)


def _depolarizing_model():
    noise_model = maestro.NoiseModel()
    noise_model.set_all_depolarizing(num_qubits=2, p=0.05)
    return noise_model


_NON_NATIVE_ESTIMATION = pytest.mark.parametrize(
    "force_sampling, make_config",
    [
        pytest.param(True, MaestroConfig, id="force_sampling"),
        pytest.param(
            False,
            lambda: MaestroConfig(noise_model=_depolarizing_model()),
            id="noise-model",
        ),
    ],
)


def _readout_error_model():
    noise_model = maestro.NoiseModel()
    noise_model.set_all_readout_error(2, 0.1)
    return noise_model


def _bell_counts(make_maestro_simulator, seed, *, noise_model=None, shots=400):
    """Sample the Bell circuit on real maestro under ``seed``."""
    sim = make_maestro_simulator(
        shots=shots,
        maestro_config=MaestroConfig(seed=seed, noise_model=noise_model),
    )
    return sim.submit_circuits({"c0": _BELL_QASM}).results[0]["results"]


def test_submission_reports_maestros_simulation_time(default_test_simulator):
    result = default_test_simulator.submit_circuits(
        {"c0": _BELL_QASM, "c1": _BELL_QASM}
    )

    times = [entry["metadata"]["time_taken"] for entry in result.results]
    assert result.run_time == pytest.approx(sum(times))
    assert result.run_time > 0


def _sampled(counts):
    """A ``simple_execute`` return value, as maestro shapes it."""
    return {"counts": counts, "time_taken": 0.01}


def _estimated(expvals):
    """A ``full_noise_estimate`` return value, as maestro shapes it."""
    return {"expectation_values": expvals, "time_taken": 0.01}


def _batch_estimated_by_qasm(per_qasm):
    """A ``batch_estimate`` side effect answering each circuit from ``per_qasm[qasm]``."""

    def _batch_estimate(circuits, observables, config, **options):
        return {
            "expectation_values": [
                list(per_qasm[qasm][: len(terms)])
                for qasm, terms in zip(circuits, observables)
            ],
            "time_taken": 0.01 * len(circuits),
            "batched_jobs": sum(len(terms) for terms in observables),
            "fallback_circuits": 0,
        }

    return _batch_estimate


def _observables_by_qasm(fake) -> dict[str, str]:
    """The observables each circuit was estimated against, keyed by its QASM."""
    circuits, observables, _config = fake.batch_estimate.call_args.args
    return {qasm: ";".join(terms) for qasm, terms in zip(circuits, observables)}


def _make_fake_maestro(mocker, counts=None, expvals=None):
    """Return a mock ``maestro`` module with its execute and estimate entry
    points and circuit API."""
    fake = mocker.MagicMock()
    fake.SimulatorType = maestro.SimulatorType
    fake.SimulationType = maestro.SimulationType

    # ``SimulatorConfig(**kwargs)`` echoes its kwargs; every built config is kept
    # in ``built_configs`` so tests can check which one reached maestro.
    fake.built_configs = []

    def _make_sim_config(**kwargs):
        cfg = mocker.MagicMock(name="SimulatorConfig")
        cfg.kwargs = kwargs
        cfg.seed = None
        for k, v in kwargs.items():
            setattr(cfg, k, v)
        fake.built_configs.append(cfg)
        return cfg

    fake.SimulatorConfig.side_effect = _make_sim_config

    # Sampling
    if counts is None:
        counts = {"00": 2500, "11": 2500}
    fake.simple_execute.return_value = _sampled(counts)
    fake.full_noise_execute.return_value = _sampled(counts)

    if expvals is None:
        expvals = [0.5, -0.3]
    fake.full_noise_estimate.return_value = _estimated(expvals)
    fake.batch_estimate.side_effect = _batch_estimated_by_qasm(
        defaultdict(lambda: expvals)
    )

    # ``QasmToCirc().parse_and_translate(qasm) -> "MaestroCircuit"`` —
    # tag the parser so we can assert it was used (instead of the raw qasm).
    parser = mocker.MagicMock(name="QasmToCirc")
    parser.parse_and_translate.side_effect = lambda qasm: ("maestro_circuit", qasm)
    fake.QasmToCirc.return_value = parser

    return fake


def _make_simulator(mocker, fake_maestro, **kwargs):
    """Instantiate MaestroSimulator with a pre-injected fake maestro module."""
    mocker.patch("divi.backends.runners._maestro.maestro", fake_maestro)
    return MaestroSimulator(**kwargs)


def _make_noisy_sim(
    mocker, fake_maestro, *, shots=None, noise_model=None, **config_kwargs
):
    """Build a simulator whose config carries a real ``NoiseModel``.

    ``config_kwargs`` are forwarded to ``MaestroConfig``.  Returns
    ``(sim, noise_model)`` so tests can assert the model identity.
    """
    nm = noise_model if noise_model is not None else _depolarizing_model()
    cfg = MaestroConfig(noise_model=nm, **config_kwargs)
    sim_kwargs: dict = {"maestro_config": cfg}
    if shots is not None:
        sim_kwargs["shots"] = shots
    return _make_simulator(mocker, fake_maestro, **sim_kwargs), nm


def _threads_started_by_submit(sim) -> set[threading.Thread]:
    before = set(threading.enumerate())
    sim.submit_circuits({"c0": QASM_DEPTH_2})
    return set(threading.enumerate()) - before


def _sim_config_call(fake_maestro):
    """Return kwargs passed to the most recent ``SimulatorConfig(**kwargs)`` call."""
    return fake_maestro.SimulatorConfig.call_args.kwargs


def _submit_config_arg(call):
    """Pull the ``config=`` kwarg from a ``simple_execute``/``full_noise_estimate`` call."""
    return call[1]["config"]


class TestProperties:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            pytest.param({}, True, id="default"),
            pytest.param({"force_sampling": True}, False, id="force_sampling"),
        ],
    )
    def test_supports_expval(self, mocker, kwargs, expected):
        sim = _make_simulator(mocker, _make_fake_maestro(mocker), **kwargs)
        assert sim.supports_expval is expected

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            pytest.param({}, 5000, id="default"),
            pytest.param({"shots": 1024}, 1024, id="custom"),
        ],
    )
    def test_shots(self, mocker, kwargs, expected):
        sim = _make_simulator(mocker, _make_fake_maestro(mocker), **kwargs)
        assert sim.shots == expected

    @pytest.mark.parametrize(
        "force_sampling, make_config",
        [
            *_NON_NATIVE_ESTIMATION.args[1],
            pytest.param(
                False,
                lambda: MaestroConfig(simulation_type="MatrixProductState"),
                id="mps",
            ),
            pytest.param(False, lambda: MaestroConfig(simulator_type="Gpu"), id="gpu"),
        ],
    )
    def test_vjp_needs_noiseless_estimation_on_an_adjoint_simulator(
        self, make_maestro_simulator, force_sampling, make_config
    ):
        sim = make_maestro_simulator(
            maestro_config=make_config(), force_sampling=force_sampling
        )

        assert sim.supports_vjp is False
        with pytest.raises(
            VJPUnavailableError,
            match=exact_match(
                "MaestroSimulator computes vector-Jacobian products only with "
                "native, noiseless estimation on a simulator Maestro offers "
                "adjoint differentiation on."
            ),
        ):
            sim.submit_vjp([], ham_ops="Z", cotangents={})

    @pytest.mark.parametrize(
        "simulation_type, expected",
        [
            pytest.param("Statevector", True, id="statevector"),
            pytest.param("MatrixProductState", False, id="mps"),
        ],
    )
    def test_vjp_follows_maestros_adjoint_capabilities(
        self, make_maestro_simulator, simulation_type, expected
    ):
        sim = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type=simulation_type)
        )

        assert sim.supports_vjp is expected

    @_NON_NATIVE_ESTIMATION
    def test_incremental_evolution_needs_native_noiseless_estimation(
        self, make_maestro_simulator, force_sampling, make_config
    ):
        sim = make_maestro_simulator(
            maestro_config=make_config(), force_sampling=force_sampling
        )

        assert sim.supports_incremental_evolution is False
        with pytest.raises(
            IncrementalEvolutionUnavailableError,
            match=exact_match(
                "MaestroSimulator evolves incrementally only with native, "
                "noiseless estimation."
            ),
        ):
            sim.submit_incremental_evolution(
                _build_preamble(2), _build_preamble(2), steps=[1], ham_ops="ZI"
            )

    def test_default_config(self, mocker):
        """No ``maestro_config=`` argument → backend uses a default MaestroConfig."""
        sim = _make_simulator(mocker, _make_fake_maestro(mocker))
        assert sim.maestro_config == MaestroConfig()

    def test_custom_config_stored(self, mocker):
        """The ``maestro_config`` attribute carries the user-provided MaestroConfig."""
        cfg = MaestroConfig(
            simulator_type="QCSim",
            simulation_type="MatrixProductState",
            max_bond_dimension=64,
            singular_value_threshold=1e-8,
            precision="double",
        )
        sim = _make_simulator(mocker, _make_fake_maestro(mocker), maestro_config=cfg)
        assert sim.maestro_config is cfg


# Minimal QASM templates for qubit-count tests (no real gates needed).
_QASM_SMALL = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[10];\ncreg c[10];\n'
    "h q[0];\nmeasure q[0] -> c[0];\n"
)
_QASM_LARGE = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[25];\ncreg c[25];\n'
    "h q[0];\nmeasure q[0] -> c[0];\n"
)


class TestMaestroOwnsDefaults:
    """Options reach maestro exactly as set, whatever the circuit width."""

    def test_bare_config_passes_no_options(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": _QASM_LARGE})

        assert _sim_config_call(fake) == {}

    def test_set_options_pass_unchanged_on_a_wide_circuit(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(
            mocker,
            fake,
            maestro_config=MaestroConfig(
                simulation_type="Statevector", max_bond_dimension=128
            ),
        )

        sim.submit_circuits({"c0": _QASM_LARGE})

        assert _sim_config_call(fake) == {
            "simulation_type": maestro.SimulationType.Statevector,
            "max_bond_dimension": 128,
        }


class TestSamplingSubmission:
    def test_basic_sampling(self, mocker):
        """submit_circuits in sampling mode returns correct ExecutionResult."""
        fake = _make_fake_maestro(mocker, counts={"00": 3000, "11": 2000})
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits({"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3})

        assert result.results is not None
        assert len(result.results) == 2
        assert result.results[0]["label"] == "c0"
        assert result.results[0]["results"] == {"00": 3000, "11": 2000}
        assert result.results[1]["label"] == "c1"

    def test_counts_keep_maestros_bit_order(self, mocker):
        """Bitstrings keep Maestro's order, c[0] leftmost."""
        fake = _make_fake_maestro(mocker, counts={"10": 70, "11": 30})
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits({"c0": QASM_DEPTH_2})

        assert result.results[0]["results"] == {"10": 70, "11": 30}

    def test_shots_and_config_passed_to_simple_execute(self, mocker):
        """shots is forwarded, and the SimulatorConfig built from MaestroConfig
        is passed via config=."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake, shots=1234)

        sim.submit_circuits({"c0": QASM_DEPTH_2})

        call = fake.simple_execute.call_args
        assert call[1]["shots"] == 1234
        passed_config = _submit_config_arg(call)
        assert passed_config is fake.built_configs[-1]
        assert passed_config.kwargs == {}

    def test_config_passthrough(self, mocker):
        """MaestroConfig fields are forwarded to maestro.SimulatorConfig."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(
            mocker,
            fake,
            maestro_config=MaestroConfig(
                simulator_type="QCSim",
                simulation_type="MatrixProductState",
                max_bond_dimension=32,
                singular_value_threshold=1e-6,
                precision="double",
                mps_sampling="apply_measure",
            ),
        )

        sim.submit_circuits({"c0": QASM_DEPTH_2})

        assert _sim_config_call(fake) == {
            "simulator_type": maestro.SimulatorType.QCSim,
            "simulation_type": maestro.SimulationType.MatrixProductState,
            "max_bond_dimension": 32,
            "singular_value_threshold": 1e-6,
            "precision": "double",
            "mps_sampling": "apply_measure",
        }

    def test_unmeasured_circuit_raises_before_dispatch(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        with pytest.raises(
            ValueError, match=exact_match(build_unmeasured_message(["c1"]))
        ):
            sim.submit_circuits({"c0": QASM_DEPTH_2, "c1": UNMEASURED_QASM})
        fake.simple_execute.assert_not_called()

    def test_out_of_memory_names_the_qubit_count(self, mocker, make_maestro_simulator):
        mocker.patch.object(
            maestro_module.maestro, "simple_execute", side_effect=MemoryError
        )
        sim = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type="Statevector")
        )

        with pytest.raises(MemoryError, match=exact_match(_OUT_OF_MEMORY)):
            sim.submit_circuits({"c0": QASM_DEPTH_2})


class TestParallelExecution:
    """Multi-circuit submissions fan out across a per-instance thread pool
    sized at ``max(1, cpu_count // 2)``, longest circuit first.  The pool is
    constructed lazily on the first :meth:`MaestroSimulator.submit_circuits`
    call and reused across subsequent submissions; these tests pin that
    lifecycle, the start order, and the result-label alignment that the
    parallel path must preserve."""

    @staticmethod
    def _spy_pool(mocker):
        return mocker.spy(maestro_module, "ThreadPoolExecutor")

    def test_pool_sized_at_half_cpu(self, mocker):
        """The persistent pool is sized at ``max(1, cpu_count // 2)`` regardless
        of how many circuits the first submission carries."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)
        spy = self._spy_pool(mocker)

        sim.submit_circuits({f"c{i}": QASM_DEPTH_2 for i in range(3)})

        spy.assert_called_once()
        expected_cap = max(1, (os.cpu_count() or 2) // 2)
        assert spy.call_args.kwargs["max_workers"] == expected_cap

    def test_pool_persists_across_submissions(self, mocker):
        """A second ``submit_circuits`` reuses the pool created on the first
        call instead of constructing a fresh one (the load-bearing perf win
        of moving from per-call pools to a persistent per-instance pool)."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)
        spy = self._spy_pool(mocker)

        sim.submit_circuits({"c0": QASM_DEPTH_2})
        first_pool = sim._executor
        sim.submit_circuits({"c1": QASM_DEPTH_3})

        spy.assert_called_once()
        assert sim._executor is first_pool

    def test_pool_floors_at_one_with_low_cpu_count(self, mocker):
        """If ``os.cpu_count()`` returns 0 or 1, the pool still has at least
        one worker — never zero."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)
        spy = self._spy_pool(mocker)
        mocker.patch.object(maestro_module.os, "cpu_count", return_value=1)

        sim.submit_circuits({"c0": QASM_DEPTH_2})

        spy.assert_called_once()
        assert spy.call_args.kwargs["max_workers"] == 1

    def test_submit_after_close_runs_on_a_fresh_pool(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)
        first_threads = _threads_started_by_submit(sim)
        sim.close()

        second_threads = _threads_started_by_submit(sim)

        assert second_threads
        assert second_threads.isdisjoint(first_threads)
        assert fake.simple_execute.call_count == 2

    def test_close_stops_the_pool_threads_and_can_be_repeated(self, mocker):
        sim = _make_simulator(mocker, _make_fake_maestro(mocker))
        threads = _threads_started_by_submit(sim)

        sim.close()
        sim.close()

        assert threads
        assert not any(thread.is_alive() for thread in threads)

    def test_pool_threads_stop_when_the_simulator_is_collected(self, mocker):
        sim = _make_simulator(mocker, _make_fake_maestro(mocker))
        threads = _threads_started_by_submit(sim)

        del sim
        gc.collect()
        for thread in threads:
            thread.join(timeout=5)

        assert threads
        assert not any(thread.is_alive() for thread in threads)

    def test_close_before_any_submission_is_a_no_op(self, mocker):
        _make_simulator(mocker, _make_fake_maestro(mocker)).close()

    def test_close_does_not_block_concurrent_submit(self, mocker):
        """``close()`` releases ``_executor_lock`` before draining the old
        pool, so a concurrent ``submit_circuits`` on another thread can
        acquire the lock and lazily create a fresh pool while the old one
        finishes shutting down."""
        fake = _make_fake_maestro(mocker)

        # The first submission's worker signals ``worker_started`` once
        # the task is actually executing inside the pool, then blocks on
        # ``drain_release`` until the test lets it finish.  This avoids a
        # ``time.sleep`` race for "is the worker mid-task yet?"
        worker_started = Event()
        drain_release = Event()
        fast_response = _sampled({"00": 1})

        def _slow_run(*_args, **_kwargs):
            worker_started.set()
            drain_release.wait(timeout=5)
            return fast_response

        fake.simple_execute.side_effect = _slow_run
        sim = _make_simulator(mocker, fake)

        first_thread = Thread(target=sim.submit_circuits, args=({"c0": QASM_DEPTH_2},))
        first_thread.start()
        assert worker_started.wait(timeout=5), (
            "first submission did not reach the worker"
        )
        first_pool = sim._executor

        # close() will block in shutdown(wait=True) waiting for the slow
        # task.  After the fix, _executor_lock is released *before*
        # draining, so a concurrent submit can grab it and re-init.
        close_thread = Thread(target=sim.close)
        close_thread.start()

        # New submit uses a non-blocking fake so it completes promptly.
        fake.simple_execute.side_effect = lambda *a, **kw: fast_response
        submit_done = Event()

        def _fast_submit():
            sim.submit_circuits({"c1": QASM_DEPTH_3})
            submit_done.set()

        new_submit_thread = Thread(target=_fast_submit)
        new_submit_thread.start()
        assert submit_done.wait(timeout=2), (
            "concurrent submit was blocked by close()'s drain"
        )

        drain_release.set()
        first_thread.join(timeout=5)
        close_thread.join(timeout=5)
        new_submit_thread.join(timeout=5)

        # A fresh pool was created during the concurrent submit; the old
        # one was discarded.
        assert sim._executor is not None
        assert sim._executor is not first_pool

    def test_label_alignment_under_parallel_dispatch_sampling(self, mocker):
        """Label binding must use the input index, not the completion order.

        ``pool.map`` returns results in submission order, but each worker's
        side-effect must be looked up by *input identity* (the QASM passed
        in) rather than call order — otherwise thread interleaving (which
        differs between Python versions) silently scrambles which result
        attaches to which label.
        """
        fake = _make_fake_maestro(mocker)
        # Three distinct QASMs → three distinct counts.  A side_effect
        # function keyed on the QASM avoids any dependence on call order.
        qasms = [
            QASM_DEPTH_2,
            QASM_DEPTH_3,
            QASM_DEPTH_2.replace("h q[0]", "x q[0]"),
        ]
        per_qasm_counts = {
            qasms[0]: {"00": 100, "11": 0},
            qasms[1]: {"00": 0, "11": 100},
            qasms[2]: {"01": 50, "10": 50},
        }
        fake.simple_execute.side_effect = lambda qasm, **_: _sampled(
            per_qasm_counts[qasm]
        )
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits({"c0": qasms[0], "c1": qasms[1], "c2": qasms[2]})

        labels = [r["label"] for r in result.results]
        assert labels == ["c0", "c1", "c2"]
        # Each label retains the counts produced for *its* QASM.
        assert result.results[0]["results"] == {"00": 100, "11": 0}
        assert result.results[1]["results"] == {"00": 0, "11": 100}
        assert result.results[2]["results"] == {"01": 50, "10": 50}

    def test_longest_circuit_starts_first(self, mocker):
        fake = _make_fake_maestro(mocker)
        started = []

        def record_start(qasm, **_):
            started.append(qasm)
            return _sampled({"00": 1})

        fake.simple_execute.side_effect = record_start
        mocker.patch.object(maestro_module.os, "cpu_count", return_value=1)
        sim = _make_simulator(mocker, fake)
        short = QASM_DEPTH_2
        long = QASM_DEPTH_2.replace("h q[0]", "x q[0];\nx q[0];\nh q[0]")

        result = sim.submit_circuits({"short": short, "long": long})

        assert started == [long, short]
        assert [entry["label"] for entry in result.results] == ["short", "long"]


_WORKER_ERROR = ValueError("worker failed")


def _run_until_item_zero_acts(act, event, expected):
    """Run items 0-3 on one worker; item 0 calls ``act``, item 1 blocks."""
    started, release = [], Event()

    def fn(item):
        started.append(item)
        if item == 0:
            act()
        elif item == 1:
            release.wait(timeout=5)
        return item

    executor = ThreadPoolExecutor(max_workers=1)
    try:
        with pytest.raises(expected) as exc_info:
            _run_with_cancellation(executor, fn, range(4), event)
    finally:
        release.set()
        executor.shutdown(wait=True)
    return started, exc_info.value


class TestRunWithCancellation:
    """Direct unit tests for the cancellation-aware executor consumer."""

    def test_event_none_returns_all_results(self):
        with ThreadPoolExecutor(max_workers=2) as executor:
            out = _run_with_cancellation(executor, lambda x: x * 2, [1, 2, 3], None)
        assert out == [2, 4, 6]

    def test_worker_error_propagates_unchanged_and_skips_unstarted_items(self):
        def fail():
            raise _WORKER_ERROR

        started, error = _run_until_item_zero_acts(fail, None, ValueError)

        assert error is _WORKER_ERROR
        assert set(started) <= {0, 1}

    def test_interrupt_in_a_worker_skips_unstarted_items(self):
        def interrupt():
            raise KeyboardInterrupt

        started, _error = _run_until_item_zero_acts(interrupt, None, KeyboardInterrupt)

        assert set(started) <= {0, 1}

    def test_event_set_mid_batch_skips_unstarted_items(self):
        event = Event()

        started, error = _run_until_item_zero_acts(
            event.set, event, ExecutionCancelledError
        )

        assert str(error) == "Maestro batch cancelled after partial completion"
        assert set(started) <= {0, 1}

    @pytest.mark.parametrize(
        "make_event, small_action, expected",
        [
            pytest.param(lambda: None, "fail", ValueError, id="worker-error"),
            pytest.param(Event, "cancel", ExecutionCancelledError, id="cancellation"),
        ],
    )
    def test_is_noticed_before_an_earlier_slow_item_finishes(
        self, make_event, small_action, expected
    ):
        event = make_event()
        release, big_done = Event(), Event()

        def fn(item):
            if item == "big":
                release.wait(timeout=5)
                big_done.set()
            elif small_action == "fail":
                raise _WORKER_ERROR
            else:
                event.set()
            return item

        executor = ThreadPoolExecutor(max_workers=2)
        try:
            with pytest.raises(expected):
                _run_with_cancellation(executor, fn, ["big", "small"], event)
            assert not big_done.is_set()
        finally:
            release.set()
            executor.shutdown(wait=True)

    def test_event_preset_raises_after_dispatch_with_no_results(self):
        event = Event()
        event.set()
        with ThreadPoolExecutor(max_workers=2) as executor:
            with pytest.raises(ExecutionCancelledError):
                _run_with_cancellation(executor, lambda x: x * 2, [1, 2, 3, 4], event)


def test_event_set_mid_batch_stops_consuming(mocker):
    """When the event flips between item completions, the consumer
    aborts and raises ExecutionCancelledError. Items the executor has
    already pre-dispatched may still complete in the worker pool —
    maestro itself has no mid-circuit cancel hook — but no more
    results are appended to the batch output."""
    fake = _make_fake_maestro(mocker, counts={"00": 1})
    sim = _make_simulator(mocker, fake)

    event = Event()
    call_count = {"n": 0}
    original_return = fake.simple_execute.return_value

    def flip_then_return(*args, **kwargs):
        # Set the event after the first item completes; the next
        # consumer iteration will see it set.
        call_count["n"] += 1
        if call_count["n"] == 1:
            event.set()
        return original_return

    fake.simple_execute.side_effect = flip_then_return

    with pytest.raises(ExecutionCancelledError, match="partial completion"):
        sim.submit_circuits(
            {
                "c0": QASM_DEPTH_2,
                "c1": QASM_DEPTH_3,
                "c2": QASM_DEPTH_3,
                "c3": QASM_DEPTH_3,
            },
            cancellation_event=event,
        )


def test_preset_event_aborts_before_dispatch(mocker):
    fake = _make_fake_maestro(mocker)
    sim = _make_simulator(mocker, fake)
    event = Event()
    event.set()

    with pytest.raises(ExecutionCancelledError, match="before any circuit"):
        sim.submit_circuits({"c0": QASM_DEPTH_2}, cancellation_event=event)

    fake.simple_execute.assert_not_called()


class TestExpvalSubmission:
    def test_basic_expval(self, mocker):
        """submit_circuits with ham_ops returns expectation values as {op: val} dict."""
        fake = _make_fake_maestro(mocker, expvals=[0.5, -0.3])
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits({"c0": QASM_DEPTH_2}, ham_ops="ZI;IZ")

        assert result.results is not None
        assert len(result.results) == 1
        assert result.results[0]["label"] == "c0"
        assert result.results[0]["results"] == {"ZI": 0.5, "IZ": -0.3}

    def test_out_of_memory_names_the_widest_circuit(
        self, mocker, make_maestro_simulator
    ):
        mocker.patch.object(
            maestro_module.maestro, "batch_estimate", side_effect=MemoryError
        )
        sim = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type="Statevector")
        )

        with pytest.raises(MemoryError, match=exact_match(_OUT_OF_MEMORY)):
            sim.submit_circuits(
                {"c0": QASM_MINIMAL, "c1": QASM_DEPTH_2},
                ham_ops="Z|ZI",
                circuit_ham_map=[[0, 1], [1, 2]],
            )

    def test_expval_makes_one_batch_estimate_call(self, mocker):
        """Noiseless expval mode estimates the whole batch in one batch_estimate call."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3}, ham_ops="ZI;IZ")

        fake.batch_estimate.assert_called_once()
        fake.simple_execute.assert_not_called()

    def test_expval_passes_observables(self, mocker):
        """Each circuit's terms are forwarded to batch_estimate as a list."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": QASM_DEPTH_2}, ham_ops="ZI;IZ")

        assert fake.batch_estimate.call_args.args[1] == [["ZI", "IZ"]]

    def test_expval_forwards_circuits_unchanged(self, mocker):
        """Maestro ignores terminal measurement on the estimate path, so each
        circuit reaches it intact, in submission order."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3}, ham_ops="ZI")

        assert fake.batch_estimate.call_args.args[0] == [QASM_DEPTH_2, QASM_DEPTH_3]

    def test_expval_metadata_shares_the_batch_time(self, mocker):
        """Each entry carries the batch's time per circuit; run_time is the batch's."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits(
            {"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3}, ham_ops="ZI"
        )

        assert result.run_time == pytest.approx(0.02)
        assert [r["metadata"]["time_taken"] for r in result.results] == pytest.approx(
            [0.01, 0.01]
        )
        assert result.results[0]["metadata"]["batched_jobs"] == 2

    def test_expval_config_passthrough(self, mocker):
        """MaestroConfig fields are passed through to batch_estimate's config."""
        fake = _make_fake_maestro(mocker, expvals=[0.5])
        sim = _make_simulator(
            mocker,
            fake,
            maestro_config=MaestroConfig(
                simulator_type="QCSim",
                simulation_type="MatrixProductState",
                max_bond_dimension=32,
            ),
        )

        sim.submit_circuits({"c0": QASM_DEPTH_2}, ham_ops="ZI")

        kwargs = _sim_config_call(fake)
        assert kwargs["simulator_type"] == maestro.SimulatorType.QCSim
        assert kwargs["simulation_type"] == maestro.SimulationType.MatrixProductState
        assert kwargs["max_bond_dimension"] == 32
        assert fake.batch_estimate.call_args.args[2] is fake.built_configs[-1]

    def test_sampling_retains_measurements(self, mocker):
        """Sampling mode must NOT strip measurements — they are needed."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": QASM_DEPTH_2})

        called_qasm = fake.simple_execute.call_args[0][0]
        assert "measure" in called_qasm

    def test_circuit_ham_map_routing(self, mocker):
        """circuit_ham_map routes correct observables to each circuit."""
        fake = _make_fake_maestro(mocker)
        fake.batch_estimate.side_effect = _batch_estimated_by_qasm(
            {QASM_DEPTH_2: [0.5], QASM_DEPTH_3: [0.8]}
        )
        sim = _make_simulator(mocker, fake)

        result = sim.submit_circuits(
            {"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3},
            ham_ops="ZI|XX",
            circuit_ham_map=[[0, 1], [1, 2]],
        )

        assert result.results[0]["results"] == {"ZI": 0.5}
        assert result.results[1]["results"] == {"XX": 0.8}
        assert _observables_by_qasm(fake) == {QASM_DEPTH_2: "ZI", QASM_DEPTH_3: "XX"}

    def test_groups_without_a_circuit_ham_map_are_all_measured(self, mocker):
        """Without a map every circuit is measured on all groups' terms, ``;``-joined."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits(
            {"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_3},
            ham_ops="ZI|XX",
        )

        assert _observables_by_qasm(fake) == {
            QASM_DEPTH_2: "ZI;XX",
            QASM_DEPTH_3: "ZI;XX",
        }

    def test_circuit_ham_map_missing_a_circuit_raises_at_submit(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "circuit_ham_map does not cover every circuit; missing indices [2]."
            ),
        ):
            sim.submit_circuits(
                {"c0": QASM_DEPTH_2, "c1": QASM_DEPTH_2, "c2": QASM_DEPTH_2},
                ham_ops="ZI|XX",
                circuit_ham_map=[[0, 1], [1, 2]],
            )

        fake.batch_estimate.assert_not_called()


class TestNoisySamplingSubmission:
    """Sampling-mode dispatch: ``simple_execute`` vs ``full_noise_execute``."""

    def test_no_noise_uses_simple_execute(self, mocker):
        """``noise_model=None`` keeps the sampling path on ``simple_execute``."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": _BELL_QASM})

        fake.simple_execute.assert_called_once()
        fake.full_noise_execute.assert_not_called()
        fake.QasmToCirc.assert_not_called()

    def test_noise_runs_the_parsed_circuit_through_full_noise_execute(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, nm = _make_noisy_sim(mocker, fake, shots=321)

        sim.submit_circuits({"c0": _BELL_QASM})

        fake.simple_execute.assert_not_called()
        call = fake.full_noise_execute.call_args
        assert call.args == (("maestro_circuit", _BELL_QASM), nm)
        assert call.kwargs["shots"] == 321
        assert call.kwargs["config"] is fake.built_configs[-1]

    def test_unset_seeds_and_realizations_are_not_passed(self, mocker):
        """Maestro then seeds from entropy and uses its own realisation count."""
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake)

        sim.submit_circuits({"c0": _BELL_QASM})

        kwargs = fake.full_noise_execute.call_args.kwargs
        assert {"noise_seed", "noise_realizations"}.isdisjoint(kwargs)

    def test_forwards_explicit_noise_seed_and_realizations(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, noise_seed=11, noise_realizations=8)

        sim.submit_circuits({"c0": _BELL_QASM})

        call = fake.full_noise_execute.call_args
        assert call.kwargs["noise_seed"] == _circuit_seed(11, "c0", _BELL_QASM)
        assert call.kwargs["noise_realizations"] == 8

    def test_id_gates_become_noise_sites(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake)

        sim.submit_circuits({"c0": _BELL_QASM.replace("h q[0];", "h q[0];\nid q[1];")})

        parsed = fake.QasmToCirc.return_value.parse_and_translate.call_args.args[0]
        assert "u3(0,0,0) q[1];" in parsed
        assert "id q[1]" not in parsed

    def test_noisy_sampling_keeps_maestros_bit_order(self, mocker):
        fake = _make_fake_maestro(mocker, counts={"10": 70, "11": 30})
        sim, _ = _make_noisy_sim(mocker, fake)

        result = sim.submit_circuits({"c0": _BELL_QASM})

        assert result.results[0]["results"] == {"10": 70, "11": 30}

    def test_noisy_sampling_honors_shot_groups(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, shots=999)

        sim.submit_circuits(
            {"c0": _QASM_SMALL, "c1": _QASM_SMALL, "c2": _QASM_SMALL},
            shot_groups=[[0, 1, 50], [1, 3, 200]],
        )

        calls = fake.full_noise_execute.call_args_list
        assert len(calls) == 3
        # ``ThreadPoolExecutor.map`` may reorder per-call kwargs; verify the
        # shot multiset rather than positional ordering.
        seen_shots = sorted(call.kwargs["shots"] for call in calls)
        assert seen_shots == [50, 200, 200]

    def test_readout_errors_do_not_warn_in_sampling_mode(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, noise_model=_readout_error_model())

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sim.submit_circuits({"c0": _BELL_QASM})


class TestNoisyExpvalSubmission:
    """Expval-mode dispatch: ``batch_estimate`` vs ``full_noise_estimate``."""

    def test_no_noise_uses_batch_estimate(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)

        sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZI;IZ")

        fake.batch_estimate.assert_called_once()
        fake.full_noise_estimate.assert_not_called()
        fake.QasmToCirc.assert_not_called()

    def test_noise_routes_to_full_noise_estimate(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, nm = _make_noisy_sim(mocker, fake)

        sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZI;IZ")

        fake.batch_estimate.assert_not_called()
        call = fake.full_noise_estimate.call_args
        assert call.args == (("maestro_circuit", _BELL_QASM),)
        assert call.kwargs["noise_model"] is nm
        assert call.kwargs["observables"] == "ZI;IZ"
        assert {"noise_seed", "noise_realizations"}.isdisjoint(call.kwargs)
        assert call.kwargs["config"] is fake.built_configs[-1]

    def test_forwards_explicit_realizations(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, noise_realizations=5)

        sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZI")

        assert fake.full_noise_estimate.call_args.kwargs["noise_realizations"] == 5

    def test_readout_errors_warn_in_expectation_mode(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, noise_model=_readout_error_model())

        message = (
            "Readout errors do not affect expectation values; use "
            "force_sampling=True to include them."
        )
        with pytest.warns(UserWarning, match=exact_match(message)):
            sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZI")

    def test_noisy_estimate_zips_results(self, mocker):
        fake = _make_fake_maestro(mocker, expvals=[0.1, 0.2, 0.3])
        sim, _ = _make_noisy_sim(mocker, fake)

        result = sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZI;IX;YY")

        assert result.results[0]["results"] == {"ZI": 0.1, "IX": 0.2, "YY": 0.3}

    def test_labels_keep_their_own_results(self, mocker):
        fake = _make_fake_maestro(mocker)
        fake.full_noise_estimate.side_effect = lambda circuit, *_, **__: _estimated(
            [-0.4 if "\nx q[0];" in circuit[1] else 0.9]
        )
        sim, _ = _make_noisy_sim(mocker, fake)
        flipped = _BELL_QASM.replace("h q[0];", "x q[0];")

        result = sim.submit_circuits({"b": _BELL_QASM, "a": flipped}, ham_ops="ZI")

        assert [(r["label"], r["results"]) for r in result.results] == [
            ("b", {"ZI": 0.9}),
            ("a", {"ZI": -0.4}),
        ]


class TestPerCircuitSeeds:
    """Seeds are derived per circuit from its label and QASM, never shared."""

    def test_expval_seeds_follow_labels_across_batch_reordering(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake, maestro_config=MaestroConfig(seed=5))
        circuits = {"a": _BELL_QASM, "b": _BELL_QASM}

        sim.submit_circuits(circuits, ham_ops="ZZ")
        first = dict(
            zip(circuits, fake.batch_estimate.call_args.kwargs["seeds"], strict=True)
        )
        sim.submit_circuits({"b": _BELL_QASM}, ham_ops="ZZ")

        assert first == {
            label: _circuit_seed(5, label, qasm) for label, qasm in circuits.items()
        }
        assert first["a"] != first["b"]
        assert fake.batch_estimate.call_args.kwargs["seeds"] == [first["b"]]

    @staticmethod
    def _noise_seeds_by_qasm(entry_point):
        """``{qasm: seed}`` from calls to a fake noisy entry point."""
        return {
            call.args[0][1]: call.kwargs["noise_seed"]
            for call in entry_point.call_args_list
        }

    def test_noise_seed_differs_per_circuit_and_ignores_batch_position(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, noise_seed=10)
        x_qasm = _BELL_QASM.replace("h q[0]", "x q[0]")

        sim.submit_circuits({"a": _BELL_QASM, "b": x_qasm})
        first = self._noise_seeds_by_qasm(fake.full_noise_execute)
        fake.full_noise_execute.reset_mock()
        sim.submit_circuits({"b": x_qasm})
        second = self._noise_seeds_by_qasm(fake.full_noise_execute)

        assert first[_BELL_QASM] != first[x_qasm]
        assert second[x_qasm] == first[x_qasm]

    def test_simulation_seed_is_derived_per_circuit(self, mocker):
        """Identical circuits in one batch get independent measurement streams."""
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake, maestro_config=MaestroConfig(seed=5))

        sim.submit_circuits({"a": _BELL_QASM, "b": _BELL_QASM})

        seeds = {
            call.kwargs["config"].seed for call in fake.simple_execute.call_args_list
        }
        assert seeds == {
            _circuit_seed(5, "a", _BELL_QASM),
            _circuit_seed(5, "b", _BELL_QASM),
        }

    def test_new_parameters_under_the_same_label_draw_a_new_stream(self, mocker):
        """Optimiser iterations resubmit one label with new angles."""
        fake = _make_fake_maestro(mocker)
        sim, _ = _make_noisy_sim(mocker, fake, seed=5, noise_seed=10)
        calls = fake.full_noise_execute.call_args_list

        for angle in ("0.1", "0.2", "0.1"):
            sim.submit_circuits(
                {"a": _BELL_QASM.replace("h q[0]", f"ry({angle}) q[0]")}
            )

        seeds = [
            (call.kwargs["config"].seed, call.kwargs["noise_seed"]) for call in calls
        ]
        assert seeds[0] != seeds[1]
        assert seeds[0] == seeds[2]


def _contract_maestro_runner(mocker, fake_maestro, **kwargs):
    return _make_simulator(mocker, fake_maestro, shots=CONTRACT_TEST_SHOTS, **kwargs)


class TestContracts(SyncRunnerContractsBase):
    """Shared :class:`~divi.backends.CircuitRunner` behavioural contracts."""

    @pytest.fixture()
    def _fake_maestro(self, mocker):
        return _make_fake_maestro(mocker)

    @pytest.fixture()
    def contract_runner_disabled(self, mocker, _fake_maestro):
        return _contract_maestro_runner(mocker, _fake_maestro, track_depth=False)

    @pytest.fixture()
    def contract_runner_enabled(self, mocker, _fake_maestro):
        return _contract_maestro_runner(mocker, _fake_maestro, track_depth=True)

    @pytest.fixture()
    def contract_runner_default(self, mocker, _fake_maestro):
        return _contract_maestro_runner(mocker, _fake_maestro)


class TestShotGroupsSampling:
    """Spec: in sampling mode, MaestroSimulator runs each circuit with the
    shot count assigned by ``shot_groups``."""

    def test_per_circuit_shots_passed_to_simple_execute(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake, shots=999)
        circuits = {"c0": _QASM_SMALL, "c1": _QASM_SMALL, "c2": _QASM_SMALL}
        sim.submit_circuits(circuits, shot_groups=[[0, 1, 50], [1, 3, 200]])

        # One call per circuit; each call's shots= matches the range.
        call_args_list = fake.simple_execute.call_args_list
        assert len(call_args_list) == 3
        assert call_args_list[0].kwargs["shots"] == 50
        assert call_args_list[1].kwargs["shots"] == 200
        assert call_args_list[2].kwargs["shots"] == 200

    def test_no_shot_groups_uses_instance_shots(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake, shots=999)
        sim.submit_circuits({"c0": _QASM_SMALL, "c1": _QASM_SMALL})

        for call in fake.simple_execute.call_args_list:
            assert call.kwargs["shots"] == 999

    def test_shot_groups_with_ham_ops_raises(self, mocker):
        """maestro's estimate is analytical -> shots are irrelevant.
        Passing both ham_ops and shot_groups is a programming error and
        must be caught at the backend boundary."""
        fake = _make_fake_maestro(mocker, expvals=[0.5])
        sim = _make_simulator(mocker, fake)
        with pytest.raises(
            ValueError, match=exact_match(SHOT_GROUPS_WITH_HAM_OPS_MESSAGE)
        ):
            sim.submit_circuits(
                {"c0": _QASM_SMALL, "c1": _QASM_SMALL},
                ham_ops="Z" + "I" * 9,
                shot_groups=[[0, 2, 7]],
            )

    def test_partial_coverage_raises_at_submit(self, mocker):
        fake = _make_fake_maestro(mocker)
        sim = _make_simulator(mocker, fake)
        with pytest.raises(
            ValueError, match=exact_match(uncovered_circuits_message([2]))
        ):
            sim.submit_circuits(
                {"c0": _QASM_SMALL, "c1": _QASM_SMALL, "c2": _QASM_SMALL},
                shot_groups=[[0, 2, 100]],
            )


#
# The mocked tests above rubber-stamp any kwargs MaestroSimulator hands off,
# so a breaking change in ``maestro.SimulatorConfig`` slips through them.
# These tests exercise the *real* module: any renamed, removed, or newly
# added knob will fail one of the assertions below and force a review.


class TestMaestroIntegration:
    def test_every_option_reaches_maestro(self, make_maestro_simulator):
        """A config setting options of every kind runs on real maestro.

        ``gpu_device`` is left out: it selects a CUDA device, so setting it
        makes the run depend on the host having one.
        """
        cfg = MaestroConfig(
            simulator_type="QCSim",
            simulation_type="MatrixProductState",
            max_bond_dimension=16,
            singular_value_threshold=1e-7,
            precision="double",
            disable_optimized_swapping=True,
            lookahead_depth=2,
            mps_sampling="apply_measure",
            truncation_mode="relative_max",
            seed=99,
            mpo_kraus_completeness_check="warn",
            mpo_restore_trace_after_truncation=True,
            mpo_hermitize_after_truncation=True,
            mps_svd_solver="gesvdj",
            mpo_svd_solver="gesvdp",
            tensor_network_svd_solver="gesvdr",
        )
        sim = make_maestro_simulator(shots=100, maestro_config=cfg)

        result = sim.submit_circuits({"c0": _BELL_QASM})

        assert sum(result.results[0]["results"].values()) == 100

    def test_config_from_a_simulator_config_runs_as_given(self, make_maestro_simulator):
        simulator_config = maestro.SimulatorConfig(
            simulation_type=maestro.SimulationType.MatrixProductState,
            max_bond_dimension=8,
            seed=7,
        )
        sim = make_maestro_simulator(
            shots=100,
            maestro_config=MaestroConfig.from_simulator_config(simulator_config),
        )

        entry = sim.submit_circuits({"c0": _BELL_QASM}).results[0]

        assert set(entry["results"]) <= {"00", "11"}
        assert sum(entry["results"].values()) == 100

    def test_seed_pins_and_varies_the_sampling_stream(self, make_maestro_simulator):
        """The same seed repeats a stream; different seeds produce different ones."""
        make = make_maestro_simulator
        assert _bell_counts(make, 1234) == _bell_counts(make, 1234)
        draws = {tuple(sorted(_bell_counts(make, seed).items())) for seed in range(5)}
        assert len(draws) > 1

    def test_unseeded_sampling_is_not_pinned(self, make_maestro_simulator):
        """Without a seed maestro draws from system entropy.

        Five draws, not two: at 400 shots the Bell counts have a standard
        deviation near 10, so a single pair collides about 3% of the time.
        """
        draws = {
            tuple(sorted(_bell_counts(make_maestro_simulator, None).items()))
            for _ in range(5)
        }
        assert len(draws) > 1

    def test_seeded_noisy_sampling_is_reproducible(self, make_maestro_simulator):
        """``seed`` pins the noisy sampling path too, not just the noiseless one."""
        noise_model = _depolarizing_model()

        assert _bell_counts(
            make_maestro_simulator, 21, noise_model=noise_model
        ) == _bell_counts(make_maestro_simulator, 21, noise_model=noise_model)

    def test_unseeded_noisy_sampling_is_not_pinned(self, make_maestro_simulator):
        """Without any seed, noisy runs draw fresh noise and shots each time."""
        noise_model = _depolarizing_model()
        draws = {
            tuple(
                sorted(
                    _bell_counts(
                        make_maestro_simulator, None, noise_model=noise_model
                    ).items()
                )
            )
            for _ in range(5)
        }
        assert len(draws) > 1

    def test_id_gates_carry_noise(self, make_maestro_simulator):
        """An ``id`` gate is a noise site, as an idle slot is on hardware."""
        noise_model = maestro.NoiseModel()
        noise_model.set_bit_flip(0, 0.5)
        sim = make_maestro_simulator(
            shots=400,
            maestro_config=MaestroConfig(
                seed=3, noise_model=noise_model, noise_realizations=50
            ),
        )

        counts = sim.submit_circuits({"c0": _ID_QASM}).results[0]["results"]

        assert counts.get("1", 0) > 100

    def test_id_gates_run_noiseless(self, make_maestro_simulator):
        sim = make_maestro_simulator(shots=100)

        sampled = sim.submit_circuits({"c0": _ID_QASM}).results[0]["results"]
        estimated = sim.submit_circuits({"c0": _ID_QASM}, ham_ops="Z").results[0]

        assert sampled == {"0": 100}
        assert estimated["results"]["Z"] == pytest.approx(1.0)

    def test_noisy_estimate_reports_ideal_values_as_metadata(
        self, make_maestro_simulator
    ):
        sim = make_maestro_simulator(
            maestro_config=MaestroConfig(seed=4, noise_model=_depolarizing_model())
        )

        entry = sim.submit_circuits({"c0": _BELL_QASM}, ham_ops="ZZ").results[0]

        assert "expectation_values" not in entry["metadata"]
        assert entry["metadata"]["ideal_expectation_values"] == pytest.approx([1.0])

    def test_sampling_metadata_excludes_the_counts(self, make_maestro_simulator):
        entry = (
            make_maestro_simulator(shots=50)
            .submit_circuits({"c0": _BELL_QASM})
            .results[0]
        )

        assert "counts" not in entry["metadata"]
        assert "time_taken" in entry["metadata"]

    def test_expval_path_on_maestro(self, make_maestro_simulator):
        """The batched estimate agrees with maestro's per-circuit estimate."""
        sim = make_maestro_simulator(shots=100)
        circuits = {
            "c0": _BELL_QASM,
            "c1": _BELL_QASM.replace("h q[0]", "ry(0.7) q[0]"),
        }

        result = sim.submit_circuits(circuits, ham_ops="ZI;IZ;XX")

        for entry, qasm in zip(result.results, circuits.values(), strict=True):
            expected = maestro.simple_estimate(qasm, observables="ZI;IZ;XX")
            assert list(entry["results"].values()) == pytest.approx(
                expected["expectation_values"]
            )

    def test_seeded_stochastic_estimate_matches_each_circuits_seed(
        self, make_maestro_simulator
    ):
        source = _BELL_QASM.replace(
            "cx q[0], q[1];\nmeasure q[0] -> c[0];",
            "measure q[0] -> c[0];\ncx q[0], q[1];",
        )
        options = dict(
            fixed_backend=True,
            auto_reduce=False,
            enable_causal_cone_reduction=False,
            terminal_channel_policy="trajectories",
        )
        sim = make_maestro_simulator(maestro_config=MaestroConfig(seed=5, **options))
        entries = sim.submit_circuits(
            {"a": source, "b": source}, ham_ops="II;IZ"
        ).results
        for entry in entries:
            row_config = MaestroConfig(
                seed=_circuit_seed(5, entry["label"], source), **options
            )
            expected = maestro.simple_estimate(
                source, observables="II;IZ", config=row_config._simulator_config()
            )
            assert list(entry["results"].values()) == expected["expectation_values"]

    def test_short_observables_act_on_first_qubits(self, default_test_simulator):
        with pytest.warns(
            UserWarning, match=exact_match(padding_warning("Z", "ZI"))
        ) as caught:
            result = default_test_simulator.submit_circuits(
                {"c0": QASM_X_ON_FIRST_QUBIT}, ham_ops="Z"
            )

        assert caught[0].filename == __file__
        assert result.results[0]["results"] == {"ZI": pytest.approx(-1.0)}


def _bell_with_phase(phase):
    circuit = QuantumCircuit(2, global_phase=phase)
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def test_statevector_puts_qubit_0_in_the_lowest_bit(default_test_simulator):
    circuit = QuantumCircuit(2)
    circuit.x(0)

    np.testing.assert_allclose(
        default_test_simulator.statevector(circuit), [0, 1, 0, 0], atol=1e-12
    )


@pytest.mark.parametrize(
    "include_idle_qubits, expected",
    [
        pytest.param(True, np.eye(16)[0b0100], id="whole-register"),
        pytest.param(False, [0, 1], id="active-qubits-only"),
    ],
)
def test_statevector_spans_idle_qubits_unless_told_not_to(
    default_test_simulator, include_idle_qubits, expected
):
    """A barrier is not a gate, so it leaves qubits 0, 1 and 3 idle."""
    circuit = QuantumCircuit(4)
    circuit.barrier()
    circuit.x(2)

    np.testing.assert_allclose(
        default_test_simulator.statevector(
            circuit, include_idle_qubits=include_idle_qubits
        ),
        expected,
        atol=1e-12,
    )


def test_statevector_keeps_the_global_phase_qasm_drops(default_test_simulator):
    np.testing.assert_allclose(
        default_test_simulator.statevector(_bell_with_phase(0.3)),
        np.exp(0.3j) * np.array([1, 0, 0, 1]) / np.sqrt(2),
        atol=1e-12,
    )


def _swap_by_xx_plus_yy():
    """``XXPlusYYGate`` at angle pi swaps |01> into |10> up to a phase."""
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.append(XXPlusYYGate(np.pi), [0, 1])
    return circuit, np.array([0, 0, 1, 0])


def _three_qubit_unitary():
    unitary = random_unitary(8, seed=4)
    circuit = QuantumCircuit(3)
    circuit.append(UnitaryGate(unitary), [0, 1, 2])
    return circuit, unitary.data[:, 0]


@pytest.mark.parametrize(
    "make_case",
    [_swap_by_xx_plus_yy, _three_qubit_unitary],
    ids=["XXPlusYYGate", "UnitaryGate"],
)
def test_statevector_lowers_gates_outside_qasm2(default_test_simulator, make_case):
    circuit, expected = make_case()

    overlap = np.vdot(expected, default_test_simulator.statevector(circuit))

    assert abs(overlap) == pytest.approx(1.0, abs=1e-10)


def test_statevector_takes_qasm_and_ignores_final_measurements(default_test_simulator):
    np.testing.assert_allclose(
        default_test_simulator.statevector(_BELL_QASM),
        np.array([1, 0, 0, 1]) / np.sqrt(2),
        atol=1e-12,
    )


def test_statevector_refuses_a_noise_model(make_maestro_simulator):
    simulator = make_maestro_simulator(
        maestro_config=MaestroConfig(noise_model=_depolarizing_model())
    )
    message = (
        "statevector cannot apply the configured noise model; use "
        "expectation_value, or a maestro_config without noise_model."
    )

    with pytest.raises(ValueError, match=exact_match(message)):
        simulator.statevector(_bell_with_phase(0.0))


def test_expectation_value_weights_each_term_in_qiskit_order(default_test_simulator):
    circuit = QuantumCircuit(2)
    circuit.x(0)
    # Qiskit labels read right to left: "IZ" acts on qubit 0, "ZI" on qubit 1.
    observable = SparsePauliOp(["IZ", "ZI", "II"], [1.0, 2.0, 0.5])

    assert default_test_simulator.expectation_value(
        circuit, observable
    ) == pytest.approx(-1.0 + 2.0 + 0.5)


def test_expectation_value_rejects_a_non_hermitian_observable(default_test_simulator):
    observable = SparsePauliOp(["Z", "X"], [1.0, 1j])
    message = (
        "SparsePauliOp observables must be Hermitian; Pauli coefficients must be real."
    )

    with pytest.raises(ValueError, match=exact_match(message)):
        default_test_simulator.expectation_value(QuantumCircuit(1), observable)


def test_expectation_value_accepts_an_unsimplified_hermitian_product(
    default_test_simulator,
):
    """``H @ H`` is Hermitian, but its unsimplified terms carry +-i parts that
    only cancel once equal Paulis are merged."""
    hamiltonian = SparsePauliOp(["XI", "YZ", "ZX"], [0.7, -1.3, 0.4])
    square = hamiltonian @ hamiltonian
    circuit = QuantumCircuit(2)
    circuit.h(0)

    assert default_test_simulator.expectation_value(circuit, square) == pytest.approx(
        default_test_simulator.expectation_value(circuit, square.simplify())
    )


def test_expectation_value_accepts_real_coefficients_stored_as_complex(
    default_test_simulator,
):
    circuit = QuantumCircuit(1)
    circuit.x(0)
    observable = SparsePauliOp(["Z"], np.array([2.0 + 0.0j], dtype=np.complex64))

    assert default_test_simulator.expectation_value(
        circuit, observable
    ) == pytest.approx(-2.0)


_VJP_PARAMETERS = ("w_0", "w_1", "w_2")
_VJP_HAM_OPS = "ZII;XXI;IIY"
_VJP_ROWS = ((0.3, -0.7, 1.1), (-1.2, 0.4, -0.25))
_VJP_COTANGENTS = {
    "row_0": np.array([1.0, 0.5, -0.2]),
    "row_1": np.array([-0.3, 2.0, 0.7]),
}
_AFFINE_BODY = (
    "ry(w_0) q[0];\nrz(2*w_1 + 0.5) q[1];\ncrx(-w_2) q[0],q[1];\n"
    "rzz(w_0) q[1],q[2];\nu(w_1,w_2,w_0) q[2];\ncx q[2],q[0];\n"
)
_TRANSLATED_BODY = (
    "h q[0];\np(w_0) q[0];\nu2(w_1,w_2) q[1];\ncx q[0],q[1];\nry(w_0) q[2];\n"
)


_parametric_payload = partial(
    parametric_payload, rows=_VJP_ROWS, parameters=_VJP_PARAMETERS, n_qubits=3
)


def _estimate(payload, values):
    """Maestro's expectation values of ``_VJP_HAM_OPS`` with ``values`` bound."""
    qasm = bind_row(payload, values)
    return np.array(
        maestro.simple_estimate(qasm, observables=_VJP_HAM_OPS)["expectation_values"]
    )


def _central_difference_vjp(payload, values, cotangent, step=1e-6):
    values = np.asarray(values)
    return np.array(
        [
            cotangent
            @ (_estimate(payload, values + shift) - _estimate(payload, values - shift))
            / (2 * step)
            for shift in step * np.eye(len(values))
        ]
    )


def _distinct_vjp_payloads(n, *, offset):
    """``n`` payloads whose circuits differ in one constant angle."""
    tail = "rx(w_1) q[1];\nrz(w_2) q[2];\n"
    return [
        _parametric_payload(f"ry(w_0 + {offset + i / 1000}) q[0];\n{tail}")
        for i in range(n)
    ]


class TestVectorJacobianProducts:
    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(_AFFINE_BODY, id="affine-expressions"),
            pytest.param(_TRANSLATED_BODY, id="gates-maestro-translates"),
            pytest.param(
                "ry(w_0 + w_1) q[0];\nrz(2*w_2 - w_0) q[1];\ncx q[0],q[1];\n"
                "rx(w_1) q[2];\n",
                id="angles-of-several-parameters",
            ),
        ],
    )
    def test_vjp_matches_central_differences(self, default_test_simulator, body):
        payload = _parametric_payload(body)

        result = default_test_simulator.submit_vjp(
            [payload], ham_ops=_VJP_HAM_OPS, cotangents=_VJP_COTANGENTS
        )

        assert [entry["label"] for entry in result.results] == ["row_0", "row_1"]
        for entry, (label, values) in zip(result.results, payload.parameter_sets):
            np.testing.assert_allclose(
                [entry["results"][term] for term in _VJP_HAM_OPS.split(";")],
                _estimate(payload, values),
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                entry["metadata"]["vjp"],
                _central_difference_vjp(payload, values, _VJP_COTANGENTS[label]),
                rtol=0,
                atol=1e-7,
            )

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(_parametric_payload("ry(sin(w_0)) q[0];\n"), id="non-affine"),
            pytest.param(
                _parametric_payload(
                    "ry(w_0) q[0];\nmeasure q[0] -> c[0];\nrx(w_1) q[1];\n"
                ),
                id="mid-circuit-measurement",
            ),
            pytest.param(
                _parametric_payload("ry(w_0) q[0];\nreset q[0];\n"), id="reset"
            ),
            pytest.param(
                _parametric_payload("ry(w_0) q[63];\n", n_qubits=64),
                id="wide-register",
            ),
        ],
    )
    def test_unsupported_circuits_are_unavailable_and_compiled_once(
        self, mocker, default_test_simulator, payload
    ):
        sim = default_test_simulator
        cotangents = {label: np.zeros(3) for label, _values in payload.parameter_sets}
        maestro_module._ADJOINT_PROGRAMS.clear()
        parser = mocker.spy(maestro_module.maestro, "QasmToCirc")
        with pytest.raises(VJPUnavailableError):
            sim.submit_vjp([payload], ham_ops=_VJP_HAM_OPS, cotangents=cotangents)
        parses = parser.call_count

        with pytest.raises(VJPUnavailableError):
            sim.submit_vjp([payload], ham_ops=_VJP_HAM_OPS, cotangents=cotangents)

        assert parses > 0
        assert parser.call_count == parses

    def test_angles_of_one_parameter_each_compile_logarithmically_often(
        self, mocker, default_test_simulator
    ):
        names = tuple(f"w_{k}" for k in range(16))
        body = "".join(
            f"ry(2*w_{k} + 0.5) q[{k % 3}];\ncx q[0],q[1];\n" for k in range(16)
        )
        row = tuple(np.random.default_rng(4).uniform(-1.0, 1.0, 16))
        payload = _parametric_payload(body, rows=(row,), parameters=names)
        cotangents = {"row_0": _VJP_COTANGENTS["row_0"]}
        maestro_module._ADJOINT_PROGRAMS.clear()
        parser = mocker.spy(maestro_module.maestro, "QasmToCirc")

        result = default_test_simulator.submit_vjp(
            [payload], ham_ops=_VJP_HAM_OPS, cotangents=cotangents
        )

        assert parser.call_count == (16).bit_length() + 3
        np.testing.assert_allclose(
            result.results[0]["metadata"]["vjp"],
            _central_difference_vjp(payload, row, cotangents["row_0"]),
            rtol=0,
            atol=1e-7,
        )

    def test_a_request_of_many_circuits_is_compiled_once(
        self, mocker, default_test_simulator
    ):
        large = _distinct_vjp_payloads(300, offset=0.0)
        mocker.patch.dict(maestro_module._ADJOINT_PROGRAMS, clear=True)
        default_test_simulator.submit_vjp(
            large, ham_ops=_VJP_HAM_OPS, cotangents=_VJP_COTANGENTS
        )
        parser = mocker.spy(maestro_module.maestro, "QasmToCirc")

        default_test_simulator.submit_vjp(
            large, ham_ops=_VJP_HAM_OPS, cotangents=_VJP_COTANGENTS
        )
        assert parser.call_count == 0

        default_test_simulator.submit_vjp(
            _distinct_vjp_payloads(10, offset=1.0),
            ham_ops=_VJP_HAM_OPS,
            cotangents=_VJP_COTANGENTS,
        )
        assert len(maestro_module._ADJOINT_PROGRAMS) == 256

    def test_tracked_depths_have_one_entry_per_row(self, make_maestro_simulator):
        sim = make_maestro_simulator(track_depth=True)

        sim.submit_vjp(
            [_parametric_payload(_AFFINE_BODY)],
            ham_ops=_VJP_HAM_OPS,
            cotangents=_VJP_COTANGENTS,
        )

        assert [len(batch) for batch in sim.depth_history] == [len(_VJP_ROWS)]

    def test_a_circuit_too_large_to_differentiate_is_unavailable(
        self, default_test_simulator
    ):
        """Maestro refuses an entangled 45-qubit state before allocating it."""
        n_qubits = 45
        body = "ry(w_0) q[0];\nrz(w_1) q[1];\nry(w_2) q[2];\n" + "".join(
            f"cx q[{qubit}],q[{qubit + 1}];\n" for qubit in range(n_qubits - 1)
        )
        payload = parametric_payload(
            body, rows=_VJP_ROWS, parameters=_VJP_PARAMETERS, n_qubits=n_qubits
        )

        with pytest.raises(
            VJPUnavailableError,
            match=re.escape(
                "Maestro cannot differentiate the circuit: Adjoint differentiation "
                "needs about"
            ),
        ):
            default_test_simulator.submit_vjp(
                [payload],
                ham_ops="I" * (n_qubits - 1) + "Z",
                cotangents={label: np.ones(1) for label in _VJP_COTANGENTS},
            )

    def test_cancelled_vjp_raises_before_dispatch(self, default_test_simulator):
        event = Event()
        event.set()

        with pytest.raises(ExecutionCancelledError):
            default_test_simulator.submit_vjp(
                [_parametric_payload(_AFFINE_BODY)],
                ham_ops=_VJP_HAM_OPS,
                cotangents=_VJP_COTANGENTS,
                cancellation_event=event,
            )


class TestIncrementalEvolution:
    def test_measures_every_step_along_one_evolution(
        self, make_maestro_simulator, mocker
    ):
        evolve = mocker.spy(maestro_module.maestro, "incremental_evolve")
        dt = 0.1
        steps = (0, 1, 5)

        result = make_maestro_simulator().submit_incremental_evolution(
            _build_preamble(2),
            _build_preamble(2) + f"rx({2 * dt}) q[0];\n",
            steps=steps,
            ham_ops="ZI;IZ",
        )

        evolve.assert_called_once()
        assert result.run_time >= 0.0
        assert [entry["label"] for entry in result.results] == ["0", "1", "5"]
        for entry, k in zip(result.results, steps, strict=True):
            assert entry["results"]["ZI"] == pytest.approx(np.cos(2 * k * dt))
            assert entry["results"]["IZ"] == pytest.approx(1.0)
            assert set(entry) == {"label", "results"}

    def test_evolves_a_wide_mps_register(self, make_maestro_simulator):
        sim = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type="MatrixProductState")
        )
        z1 = "IZ" + "I" * 68
        z0_z69 = "Z" + "I" * 68 + "Z"
        steps = (1, 3)

        result = sim.submit_incremental_evolution(
            _build_preamble(70) + "h q[0];\ncx q[0], q[69];\n",
            _build_preamble(70) + "rx(0.1) q[1];\n",
            steps=steps,
            ham_ops=f"{z1};{z0_z69}",
        )

        for entry, k in zip(result.results, steps, strict=True):
            assert entry["results"][z1] == pytest.approx(np.cos(0.1 * k))
            assert entry["results"][z0_z69] == pytest.approx(1.0)

    def test_short_terms_are_padded_onto_the_first_qubits(self, make_maestro_simulator):
        with pytest.warns(UserWarning, match=exact_match(padding_warning("Z", "ZI"))):
            result = make_maestro_simulator().submit_incremental_evolution(
                _build_preamble(2),
                _build_preamble(2),
                steps=[0],
                ham_ops="Z",
            )

        assert result.results[0]["results"] == {"ZI": pytest.approx(1.0)}

    def test_records_both_circuit_depths(self, make_maestro_simulator):
        sim = make_maestro_simulator(track_depth=True)

        sim.submit_incremental_evolution(
            _build_preamble(2) + "h q[0];\n",
            _build_preamble(2) + "cx q[0], q[1];\nrz(0.1) q[1];\n",
            steps=[1],
            ham_ops="ZZ",
        )

        assert sim.depth_history == [[1, 2]]

    @pytest.mark.parametrize(
        "steps",
        [
            pytest.param([], id="empty"),
            pytest.param([-1, 2], id="negative"),
            pytest.param([2, 2], id="repeated"),
            pytest.param([3, 1], id="descending"),
            pytest.param([0.9, 2.7], id="fractional"),
            pytest.param([True, 2], id="bool"),
        ],
    )
    def test_steps_must_be_increasing_non_negative_integers(
        self, make_maestro_simulator, steps
    ):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "steps must be non-empty, non-negative and strictly increasing "
                f"integers; got {steps}."
            ),
        ):
            make_maestro_simulator().submit_incremental_evolution(
                _build_preamble(2),
                _build_preamble(2),
                steps=steps,
                ham_ops="ZI",
            )

    def test_a_set_cancellation_event_stops_it_before_dispatch(
        self, make_maestro_simulator, mocker
    ):
        evolve = mocker.patch.object(maestro_module.maestro, "incremental_evolve")
        event = Event()
        event.set()

        with pytest.raises(ExecutionCancelledError):
            make_maestro_simulator().submit_incremental_evolution(
                _build_preamble(2),
                _build_preamble(2),
                steps=[1],
                ham_ops="ZI",
                cancellation_event=event,
            )
        evolve.assert_not_called()
