# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import tomllib
from pathlib import Path

import maestro
import pytest
import requests
from rich.console import Console
from textual.widgets import DataTable, Input, Static

from divi.backends import (
    QPU,
    DeviceConfig,
    JobConfig,
    MaestroConfig,
    QoroService,
    QPUSystem,
    SimulatorCluster,
)
from divi.backends._config_cli import (
    ConfigHelper,
    _accepts,
    _ConfirmScreen,
    _device_options,
    _maestro_specs,
    _maestro_value,
    _merge,
    _OptionsScreen,
    _parse_value,
    _python,
    _review,
    _target_details,
    _TargetScreen,
    _TextEditor,
    main,
)
from divi.backends._saved_defaults import load_defaults, save_defaults

_TOGGLE = {"kind": "toggle", "choices": ["true", "false"]}

_BLUEPRINTS = {
    "ibm": {
        "label": "IBM",
        "credentials": {},
        "device": {
            "IBM_DEVICE": {"kind": "text", "ui_editable": True},
            "TRANSPILE_OPTIMIZATION_LEVEL": {
                "kind": "number",
                "ui_editable": True,
                "default": 2,
                "min": 0,
                "max": 3,
                "description": "How hard the transpiler optimises.",
            },
            "AGGRESSIVE_COMPILING": {**_TOGGLE, "ui_editable": True, "default": "true"},
            "TWIRLING_STRATEGY": {
                "kind": "choice",
                "choices": ["active", "all"],
                "ui_editable": False,
            },
            "TRANSPILE_INITIAL_LAYOUT": {"kind": "list", "item_kind": "number"},
        },
    },
    "iqm": {
        "label": "IQM",
        "credentials": {},
        "device": {
            "IQM_DEVICE_URL": {"kind": "text", "ui_editable": True},
            "AGGRESSIVE_COMPILING": {
                **_TOGGLE,
                "ui_editable": True,
                "default": "false",
            },
        },
    },
    "braket": {"label": "BRAKET", "credentials": {}, "device": {}},
}

_NOTHING = (None, None, None)
_HW_AT_LEVEL_1 = (
    JobConfig(qpu_system="hw"),
    None,
    DeviceConfig(transpile_optimization_level=1),
)
_KEY_NAMES = {",": "comma", "-": "minus", ".": "full_stop"}
_SAVE = ("s", "enter")
_LEVEL = "TRANSPILE_OPTIMIZATION_LEVEL"


def _qpu(
    nickname, *, status="ONLINE", kind="SUPERCONDUCTING_QPU", q_bits=5, vendor="ibm"
):
    return QPU(
        nickname=nickname,
        q_bits=q_bits,
        status=status,
        system_kind=kind,
        vendor_type=vendor,
    )


def _system(*vendor_types):
    return QPUSystem(
        name="hw",
        qpus=[
            _qpu(f"qpu{i}", vendor=vendor_type)
            for i, vendor_type in enumerate(vendor_types)
        ],
    )


def _render(renderable):
    console = Console(width=120, record=True)
    console.print(renderable)
    return console.export_text()


class _Row(str):
    """A step that moves the table cursor to the row with this key."""


def _row(key):
    return _Row(key)


def _type(text):
    return [_KEY_NAMES.get(char, char) for char in text]


def _edit(key, text):
    return [_row(key), "enter", *_type(text), "enter"]


def _pick(target, *, edit_only=False):
    return [_row(target), "e" if edit_only else "enter"]


#: Pauses a row step waits for the screen holding its row before failing.
_MOUNT_PAUSES = 50


async def _table_holding(pilot, key):
    """The showing screen's table once it holds a row ``key``; the key press
    before a row step can leave a pushed screen still mounting."""
    for _ in range(_MOUNT_PAUSES):
        tables = pilot.app.screen.query(DataTable)
        if tables and key in tables.first().rows:
            return tables.first()
        await pilot.pause()
    raise AssertionError(f"No table row {key!r} on {pilot.app.screen!r}.")


def _press(app, *steps, read=lambda screen: screen):
    """Run ``steps`` against ``app`` and return ``read`` of the screen showing at the end.

    ``read`` runs while the app is still up, so it can query the screen's widgets.
    """

    async def drive():
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            for step in steps:
                if isinstance(step, _Row):
                    table = await _table_holding(pilot, step)
                    table.move_cursor(row=table.get_row_index(step))
                else:
                    await pilot.press(step)
            await pilot.pause()
            return read(app.screen)

    return asyncio.run(drive())


def _error(screen):
    return str(screen.query_one(".error", Static).content)


def _pane(screen):
    return str(screen.query_one(".describe", Static).content)


def _row_count(screen):
    return screen.query_one(DataTable).row_count


@pytest.fixture
def helper(defaults_file):
    """Build the app on targets ``hw`` (given vendors, IBM by default) and ``eon_cpu``."""

    def build(
        *vendors,
        saved=_NOTHING,
        advanced=False,
        load_error=None,
        blueprints=_BLUEPRINTS,
    ):
        targets = [_system(*(vendors or ("ibm",))), SimulatorCluster(name="eon_cpu")]
        return ConfigHelper(
            defaults_file,
            targets,
            blueprints,
            saved,
            show_advanced=advanced,
            load_error=load_error,
        )

    return build


def test_a_mixed_system_merges_a_shared_key_and_names_each_vendors_default():
    spec = _device_options([_system("ibm", "iqm")], _BLUEPRINTS)["AGGRESSIVE_COMPILING"]

    assert spec["kind"] == "toggle"
    assert spec["defaults"] == "IBM on · IQM off"


def test_each_vendors_rules_are_shown_when_they_differ():
    blueprints = {
        "ibm": {"device": {"LEVEL": {"kind": "number", "min": 0, "max": 3}}},
        "iqm": {"device": {"LEVEL": {"kind": "number", "min": 1, "max": 5}}},
    }

    assert (
        _device_options([_system("ibm", "iqm")], blueprints)["LEVEL"]["allowed"]
        == "IBM 0–3 · IQM 1–5"
    )


@pytest.mark.parametrize(
    "rules, value, refused",
    [
        ({"kind": "number", "min": 1, "max": 3}, 9, True),
        ({"kind": "number", "min": 1, "max": 3}, 2, False),
        ({"kind": "number", "choices": ["auto"]}, "auto", False),
        ({"kind": "choice", "choices": ["a", "b"]}, "c", True),
        ({"kind": "text", "pattern": r"^\d+[smh]$"}, "10 minutes", True),
        ({"kind": "text", "pattern": r"^\d+[smh]$"}, "10m", False),
        ({"kind": "text", "pattern": r"^\d+[smh]$"}, 3600, False),
        ({"kind": "text", "max_length": 3}, "abcd", True),
        ({"kind": "list", "item_kind": "number", "max_length": 2}, [0, 1, 2], True),
        ({"kind": "list", "item_kind": "number", "max_length": 2}, [0, 1], False),
    ],
    ids=[
        "above-max",
        "in-range",
        "number-literal",
        "unknown-choice",
        "breaks-pattern",
        "matches-pattern",
        "seconds-where-a-duration-pattern-applies",
        "too-long",
        "too-many-items",
        "items-within-limit",
    ],
)
def test_a_vendor_refuses_what_its_rules_rule_out(rules, value, refused):
    assert _accepts(_merge({"ibm": rules})["vendors"]["ibm"], value) is not refused


def test_device_options_are_those_of_the_systems_vendors_minus_selection_keys():
    assert list(_device_options([_system("iqm")], _BLUEPRINTS)) == [
        "AGGRESSIVE_COMPILING"
    ]
    assert _device_options([_system("braket")], _BLUEPRINTS) == {}
    assert (
        _device_options([_system("ibm", "iqm")], _BLUEPRINTS)
        .keys()
        .isdisjoint({"IBM_DEVICE", "IQM_DEVICE_URL"})
    )


def test_device_options_cover_the_vendors_of_every_qpu_system():
    options = _device_options([_system("ibm"), _system("iqm")], _BLUEPRINTS)

    assert options["AGGRESSIVE_COMPILING"]["vendors"].keys() == {"ibm", "iqm"}
    assert options[_LEVEL]["vendors"].keys() == {"ibm"}


def test_the_options_screen_names_the_targets_its_options_apply_to(helper):
    def brand(screen):
        return str(screen.query_one(".brand", Static).content)

    assert "used by every QPU system" in _press(helper(), *_pick("hw"), read=brand)
    assert "used by every simulator cluster" in _press(
        helper(), *_pick("eon_cpu"), read=brand
    )


def test_a_vendors_column_appears_when_several_vendors_are_listed(helper):
    def vendors(screen):
        table = screen.query_one(DataTable)
        return [str(table.get_row(key)[-1]) for key in ("AGGRESSIVE_COMPILING", _LEVEL)]

    assert _press(helper("ibm", "iqm"), *_pick("hw"), read=vendors) == [
        "IBM, IQM",
        "IBM",
    ]
    assert (
        _press(
            helper(), *_pick("hw"), read=lambda s: len(s.query_one(DataTable).columns)
        )
        == 3
    )


def test_advanced_device_options_are_grouped_by_the_services_category(helper):
    blueprints = {
        "ibm": {
            "device": {
                "LEVEL": {"kind": "number", "ui_editable": True},
                "DD_ON": {**_TOGGLE, "category": "dynamical_decoupling"},
                "TWIRL": {**_TOGGLE, "category": "twirling"},
                "DD_SEQUENCE": {"kind": "text", "category": "dynamical_decoupling"},
            }
        }
    }

    rows = _press(
        helper(advanced=True, blueprints=blueprints),
        *_pick("hw"),
        read=lambda screen: list(screen.query_one(DataTable).rows),
    )

    assert rows == [
        "LEVEL",
        "advanced",
        "dynamical_decoupling",
        "DD_ON",
        "DD_SEQUENCE",
        "twirling",
        "TWIRL",
    ]


@pytest.mark.parametrize(
    "qpus, details",
    [
        (
            [_qpu("fez", q_bits=156)],
            "1 QPU (fez) · up to 156 qubits · IBM · online: fez",
        ),
        (
            [_qpu("fez"), _qpu("sim", kind="SIMULATOR"), _qpu("kin", status="OFF")],
            "2 QPUs, 1 simulator (fez, sim, kin) · up to 5 qubits · IBM · online: fez",
        ),
        (
            [_qpu(name, status="OFF") for name in "abcde"],
            "5 QPUs (a, b, c +2 more) · up to 5 qubits · IBM · online: none",
        ),
    ],
    ids=["one", "simulator-counted-apart", "shortened"],
)
def test_qpu_system_details_count_and_name_the_devices(qpus, details):
    assert _target_details(QPUSystem(name="hw", qpus=qpus)) == details


def test_the_fallback_cluster_is_marked():
    assert _target_details(SimulatorCluster(name="qoro_maestro")).endswith(
        "· used when no target is set"
    )
    assert "used when" not in _target_details(SimulatorCluster(name="eon_cpu"))


def _first_run(defaults_file):
    targets = [SimulatorCluster(name="qoro_maestro"), SimulatorCluster(name="eon_cpu")]
    return ConfigHelper(defaults_file, targets, _BLUEPRINTS, _NOTHING)


def test_a_first_run_marks_the_fallback_cluster_as_the_default(defaults_file):
    markers = _press(
        _first_run(defaults_file),
        read=lambda screen: [
            str(screen.query_one(DataTable).get_row(name)[0])
            for name in ("qoro_maestro", "eon_cpu")
        ],
    )

    assert markers == ["●", " "]


def test_enter_on_the_fallback_then_quit_does_not_ask(defaults_file):
    app = _first_run(defaults_file)

    screen = _press(app, *_pick("qoro_maestro"), "q")

    assert not isinstance(screen, _ConfirmScreen)
    assert app.return_value is None


def test_a_system_without_vendor_types_is_refused():
    with pytest.raises(ValueError, match="too old"):
        _device_options([_system(None)], _BLUEPRINTS)


def test_the_first_pass_is_the_ui_editable_keys():
    options = _device_options([_system("ibm")], _BLUEPRINTS)

    assert [key for key, spec in options.items() if spec["common"]] == [
        _LEVEL,
        "AGGRESSIVE_COMPILING",
    ]


@pytest.mark.parametrize(
    "text, spec, expected",
    [
        ("NO", _TOGGLE, False),
        ("on", _TOGGLE, True),
        ("auto", {"kind": "number", "choices": ["auto"]}, "auto"),
        ("0.5", {"kind": "float"}, 0.5),
        ("0, 1", {"kind": "list", "item_kind": "number"}, [0, 1]),
        ("3600", {"kind": "text"}, 3600),
        ("30m", {"kind": "text"}, "30m"),
    ],
)
def test_text_is_parsed_to_its_kind(text, spec, expected):
    assert _parse_value(text, spec) == expected


@pytest.mark.parametrize(
    "text, spec", [("high", {"kind": "number"}), ("maybe", _TOGGLE)]
)
def test_unparseable_text_raises(text, spec):
    with pytest.raises(ValueError):
        _parse_value(text, spec)


@pytest.mark.parametrize(
    "spec, allowed",
    [
        ({"kind": "number", "min": 1, "max": 9}, "1–9"),
        ({"kind": "number", "min": 1, "choices": ["auto"]}, "auto or ≥ 1"),
        ({"kind": "choice", "choices": ["a", "b"]}, "a | b"),
        ({"kind": "choice", "choices": list("abcde")}, "a | b | c | d | e"),
        ({"kind": "list", "item_kind": "number"}, "list of number, comma-separated"),
        (
            {"kind": "list", "item_kind": "number", "max_length": 4},
            "list of number, comma-separated, ≤ 4 items",
        ),
        ({"kind": "text", "pattern": r"^\d+s$"}, r"text matching ^\d+s$"),
    ],
)
def test_what_an_option_takes_is_spelled_out(spec, allowed):
    assert _merge({"vendor": spec})["allowed"] == allowed


@pytest.mark.parametrize(
    "name, kind",
    [
        ("simulation_type", "choice"),
        ("max_bond_dimension", "number"),
        ("pp_workers", "number"),
        ("observable_error_tolerance", "float"),
        ("gate_fusion", "toggle"),
        ("lookahead_depth", "number"),
        ("mps_svd_solver", "text"),
        ("counts_policy", "text"),
    ],
)
def test_maestro_specs_have_the_kind_maestro_binds(name, kind):
    assert _maestro_specs()[name]["kind"] == kind


def test_mapping_valued_maestro_options_are_not_offered():
    assert "distributed_options" not in _maestro_specs()


def test_an_unset_maestro_option_reads_as_maestros_default():
    assert _maestro_specs()["truncation_mode"]["defaults"] == "maestro's default"
    assert (
        _device_options([_system("ibm")], _BLUEPRINTS)["TWIRLING_STRATEGY"]["defaults"]
        == "not set by default"
    )


def test_maestro_accepts_what_every_options_spec_offers():
    # Tensor and GPU tuning options apply only to their own methods.
    methods = [
        {},
        {"simulation_type": "MatrixProductState"},
        {"simulation_type": "MatrixProductOperator"},
        {"simulator_type": "Gpu", "simulation_type": "Statevector"},
        {"simulator_type": "Gpu", "simulation_type": "MatrixProductState"},
    ]
    for name, spec in _maestro_specs().items():
        offered = {
            "toggle": [True, False],
            "number": [1],
            "float": [0.5],
            "choice": spec["choices"],
            "text": [],
        }[spec["kind"]]
        for value in offered:
            refusals = []
            for method in methods:
                try:
                    _maestro_value(method, name, value)
                    break
                except ValueError as exc:
                    refusals.append(str(exc))
            else:
                pytest.fail(
                    f"maestro refuses {name}={value!r} on every method: {refusals}"
                )


def test_every_maestro_option_is_described_by_maestros_own_docstring():
    for name, spec in _maestro_specs().items():
        docstring = getattr(maestro.SimulatorConfig, name).__doc__

        assert spec["description"] == " ".join(docstring.split())


def test_a_blueprint_description_is_kept_and_the_first_vendors_wins():
    blueprints = {
        "ibm": {"device": {"X": {"kind": "text", "description": "Explains X."}}},
        "iqm": {"device": {"X": {"kind": "text", "description": "Other."}}},
    }

    spec = _device_options([_system("ibm", "iqm")], blueprints)["X"]

    assert spec["description"] == "Explains X."


def test_the_python_form_shows_every_saved_defaults():
    python = _python(
        {"qpu_system": "hw", "shots": 500},
        {"simulation_type": maestro.SimulationType.MatrixProductState},
        {"transpile_optimization_level": 2},
    )

    assert python == (
        "QoroService(job_config=JobConfig(qpu_system='hw', shots=500), "
        "maestro_config=MaestroConfig(simulation_type='MatrixProductState'), "
        "device_config=DeviceConfig(transpile_optimization_level=2))"
    )


def test_the_python_form_summarises_a_saved_noise_model():
    noise_model = maestro.NoiseModel()
    noise_model.set_all_depolarizing(2, 0.01)
    noise_model.set_readout_error(0, 0.02, 0.05)

    python = _python({}, MaestroConfig(noise_model=noise_model)._set_fields(), {})

    assert python == (
        "QoroService(maestro_config=MaestroConfig("
        "noise_model=<noise model: 2 set_* calls>))"
    )


def test_the_review_lists_each_kind_of_change_the_refusals_and_the_python_form():
    out = _render(
        _review(
            _system("ibm"),
            "eon",
            True,
            {_LEVEL: 1, "AGGRESSIVE_COMPILING": True, "SEED": 3},
            {_LEVEL: 9, "SEED": 3, "TWIRLING_STRATEGY": "all"},
            ["shots=500"],
            ["transpile_optimization_level = 9  (IQM takes 0–3)"],
            "QoroService(device_config=DeviceConfig(transpile_optimization_level=9))",
            None,
        )
    )

    assert "QPU device options · used by every QPU system" in out
    assert "+ added · ~ changed · − cleared" in out
    assert "1 → 9" in out
    assert "aggressive_compiling" in out and "cleared" in out
    assert "3  kept" in out
    assert "twirling_strategy" in out
    assert "(was eon)" in out
    assert "shots=500" in out
    assert "Some QPUs will refuse jobs with" in out and "IQM takes 0–3" in out
    assert (
        "QoroService(device_config=DeviceConfig(transpile_optimization_level=9))" in out
    )


def test_editing_options_only_leaves_the_default_target_out_of_the_review():
    out = _render(
        _review(_system("ibm"), "eon", False, {}, {"SEED": 1}, [], [], "x", None)
    )

    assert out.startswith("Default target  eon  (unchanged)\n")


def test_a_qpu_target_and_a_typed_option_are_saved(helper, defaults_file):
    app = helper()

    _press(app, *_pick("hw"), *_edit(_LEVEL, "2"), *_SAVE)

    job_config, _, device_config = load_defaults(defaults_file)
    assert job_config.qpu_system == "hw"
    assert device_config == DeviceConfig(transpile_optimization_level=2)
    assert app.return_value == defaults_file


@pytest.mark.parametrize("choices_down, expected", [(0, True), (1, False)])
def test_a_toggle_is_picked_from_an_on_off_list(
    helper, defaults_file, choices_down, expected
):
    _press(
        helper(),
        *_pick("hw"),
        _row("AGGRESSIVE_COMPILING"),
        "enter",
        *["down"] * choices_down,
        "enter",
        *_SAVE,
    )

    assert load_defaults(defaults_file)[2] == DeviceConfig(
        aggressive_compiling=expected
    )


def test_a_target_alone_can_be_saved(helper, defaults_file):
    _press(helper(), *_pick("eon_cpu"), *_SAVE)

    job_config, maestro_config, device_config = load_defaults(defaults_file)
    assert job_config == JobConfig(simulator_cluster="eon_cpu")
    assert maestro_config is None and device_config is None


def test_the_advanced_options_start_collapsed_and_open_with_a_or_the_heading(helper):
    collapsed = _press(helper(), *_pick("hw"), read=_row_count)

    assert _press(helper(), *_pick("hw"), "a", read=_row_count) > collapsed
    assert (
        _press(helper(), *_pick("hw"), _row("advanced"), "enter", read=_row_count)
        > collapsed
    )
    assert _press(helper(advanced=True), *_pick("hw"), read=_row_count) > collapsed


def test_a_list_option_is_typed_as_comma_separated_values(helper, defaults_file):
    _press(
        helper(advanced=True),
        *_pick("hw"),
        *_edit("TRANSPILE_INITIAL_LAYOUT", "0,1"),
        *_SAVE,
    )

    assert load_defaults(defaults_file)[2] == DeviceConfig(
        transpile_initial_layout=[0, 1]
    )


def test_text_that_is_not_a_number_is_reported_in_the_editor(helper):
    screen, error = _press(
        helper(),
        *_pick("eon_cpu"),
        *_edit("max_bond_dimension", "abc"),
        read=lambda screen: (screen, _error(screen)),
    )

    assert isinstance(screen, _TextEditor)
    assert error == "max_bond_dimension: 'abc' is not accepted; allowed: integer."


def test_a_value_maestro_refuses_is_reported_in_the_editor(helper):
    error = _press(
        helper(advanced=True),
        *_pick("eon_cpu"),
        *_edit("gpu_device", "-1"),
        read=_error,
    )

    assert error == "gpu_device must be nonnegative"


def test_maestro_checks_a_value_together_with_the_other_options(helper):
    error = _press(
        helper(advanced=True),
        *_pick("eon_cpu"),
        *_edit("max_cluster_qubits", "2"),
        *_edit("min_cluster_qubits", "5"),
        read=_error,
    )

    assert "min_cluster_qubits" in error and "max_cluster_qubits" in error


def test_a_simulator_cluster_with_enum_and_number_options_is_saved(
    helper, defaults_file
):
    members = _maestro_specs()["simulation_type"]["choices"]

    _press(
        helper(),
        *_pick("eon_cpu"),
        _row("simulation_type"),
        "enter",
        "down",
        "enter",
        *_edit("max_bond_dimension", "64"),
        *_SAVE,
    )

    job_config, maestro_config, _ = load_defaults(defaults_file)
    assert job_config.simulator_cluster == "eon_cpu"
    assert maestro_config == MaestroConfig(
        simulation_type=members[1], max_bond_dimension=64
    )


def test_float_and_optional_toggle_options_are_set_in_the_advanced_view(
    helper, defaults_file
):
    _press(
        helper(advanced=True),
        *_pick("eon_cpu"),
        *_edit("singular_value_threshold", "0.5"),
        _row("gate_fusion"),
        "enter",
        "enter",
        *_SAVE,
    )

    assert load_defaults(defaults_file)[1] == MaestroConfig(
        singular_value_threshold=0.5, gate_fusion=True
    )


def test_editing_a_simulator_keeps_the_settings_maestro_options_do_not_cover(
    helper, defaults_file
):
    saved = MaestroConfig(
        noise_seed=7, max_bond_dimension=8, distributed_options={"distributed_x": "1"}
    )

    _press(
        helper(saved=(JobConfig(simulator_cluster="eon_cpu"), saved, None)),
        *_pick("eon_cpu"),
        _row("max_bond_dimension"),
        "enter",
        "backspace",
        *_type("64"),
        "enter",
        *_SAVE,
    )

    assert load_defaults(defaults_file)[1] == MaestroConfig(
        noise_seed=7, max_bond_dimension=64, distributed_options={"distributed_x": "1"}
    )


def test_choosing_another_kind_keeps_the_rest_of_the_file(helper, defaults_file):
    saved = (
        JobConfig(qpu_system="hw", shots=500),
        None,
        DeviceConfig(use_mitigation=True),
    )

    _press(
        helper(saved=saved),
        *_pick("eon_cpu"),
        *_edit("max_bond_dimension", "64"),
        *_SAVE,
    )

    job_config, maestro_config, device_config = load_defaults(defaults_file)
    assert job_config.simulator_cluster == "eon_cpu"
    assert job_config.qpu_system is None
    assert job_config.shots == 500
    assert device_config == DeviceConfig(use_mitigation=True)
    assert maestro_config == MaestroConfig(max_bond_dimension=64)


def test_options_can_be_edited_without_changing_the_default_target(
    helper, defaults_file
):
    saved = (JobConfig(simulator_cluster="eon_cpu"), None, None)

    _press(
        helper(saved=saved),
        *_pick("hw", edit_only=True),
        *_edit(_LEVEL, "1"),
        *_SAVE,
    )

    job_config, _, device_config = load_defaults(defaults_file)
    assert job_config.simulator_cluster == "eon_cpu"
    assert job_config.qpu_system is None
    assert device_config == DeviceConfig(transpile_optimization_level=1)


def test_delete_clears_the_highlighted_option(helper, defaults_file):
    _press(helper(saved=_HW_AT_LEVEL_1), *_pick("hw"), _row(_LEVEL), "delete", *_SAVE)

    assert load_defaults(defaults_file)[2] is None


def test_an_empty_text_box_clears_the_option(helper, defaults_file):
    _press(
        helper(saved=_HW_AT_LEVEL_1),
        *_pick("hw"),
        _row(_LEVEL),
        "enter",
        "backspace",
        "enter",
        *_SAVE,
    )

    assert load_defaults(defaults_file)[2] is None


def test_clearing_the_last_maestro_option_drops_the_section(helper, defaults_file):
    saved = (
        JobConfig(simulator_cluster="eon_cpu"),
        MaestroConfig(max_bond_dimension=8),
        None,
    )

    _press(
        helper(saved=saved),
        *_pick("eon_cpu"),
        _row("max_bond_dimension"),
        "delete",
        *_SAVE,
    )

    assert load_defaults(defaults_file)[1] is None


def test_a_device_value_no_vendor_accepts_is_refused_in_the_editor(helper):
    screen, error = _press(
        helper(),
        *_pick("hw"),
        *_edit(_LEVEL, "9"),
        read=lambda screen: (screen, _error(screen)),
    )

    assert isinstance(screen, _TextEditor)
    assert error == "transpile_optimization_level: '9' is not accepted; allowed: 0–3."


def test_a_value_one_vendor_refuses_is_named_in_the_review(helper):
    blueprints = {
        **_BLUEPRINTS,
        "iqm": {
            "device": {
                _LEVEL: {"kind": "number", "min": 0, "max": 1, "ui_editable": True}
            }
        },
    }

    screen = _press(
        helper("ibm", "iqm", blueprints=blueprints),
        *_pick("hw"),
        *_edit(_LEVEL, "3"),
        "s",
    )

    out = _render(screen.review)
    assert "Some QPUs will refuse jobs with" in out
    assert "transpile_optimization_level = 3  (IQM takes 0–1)" in out


def test_a_saved_value_the_service_refuses_is_marked_and_blocks_saving(
    helper, mocker, defaults_file
):
    saved = (
        JobConfig(qpu_system="hw"),
        None,
        DeviceConfig(transpile_optimization_level=9),
    )
    app = helper(saved=saved)
    notify = mocker.spy(app, "notify")

    screen, cell = _press(
        app,
        *_pick("hw"),
        _row("AGGRESSIVE_COMPILING"),
        "enter",
        "enter",
        "s",
        read=lambda screen: (
            screen,
            str(screen.query_one(DataTable).get_row(_LEVEL)[1]),
        ),
    )

    assert isinstance(screen, _OptionsScreen)
    assert cell == "! 9"
    assert notify.call_args.args[0] == (
        "Fix or clear the values in red to save; the service would refuse jobs "
        "with them: transpile_optimization_level."
    )
    assert not defaults_file.exists()


def test_a_saved_advanced_value_is_shown_while_collapsed(helper):
    saved = (
        JobConfig(qpu_system="hw"),
        None,
        DeviceConfig(twirling_strategy="all"),
    )

    rows = _press(
        helper(saved=saved),
        *_pick("hw"),
        read=lambda screen: list(screen.query_one(DataTable).rows),
    )

    assert "TWIRLING_STRATEGY" in rows
    assert "TRANSPILE_INITIAL_LAYOUT" not in rows


def test_the_review_lists_what_else_stays_in_the_file(helper):
    saved = (
        JobConfig(qpu_system="hw", shots=500),
        MaestroConfig(max_bond_dimension=8),
        None,
    )

    screen = _press(helper(saved=saved), *_pick("hw"), *_edit(_LEVEL, "2"), "s")

    out = _render(screen.review)
    assert "shots=500" in out
    assert "Maestro settings for simulator targets" in out


def test_saving_without_changes_says_so_and_writes_nothing(
    helper, mocker, defaults_file
):
    save_defaults(defaults_file, job_config=JobConfig(qpu_system="hw"))
    before = defaults_file.read_bytes()
    app = helper(saved=(JobConfig(qpu_system="hw"), None, None))
    notify = mocker.spy(app, "notify")

    screen = _press(app, *_pick("hw"), "s")

    assert isinstance(screen, _OptionsScreen)
    notify.assert_called_once_with("No changes to save.")
    assert defaults_file.read_bytes() == before


def test_backing_out_of_the_review_saves_nothing(helper, defaults_file):
    screen = _press(helper(), *_pick("hw"), *_edit(_LEVEL, "2"), "s", "escape")

    assert isinstance(screen, _OptionsScreen)
    assert not defaults_file.exists()


def test_a_failed_save_keeps_the_edits_on_screen(helper, mocker, defaults_file):
    defaults_file.parent.write_text("a file where the folder should be")
    app = helper()
    notify = mocker.spy(app, "notify")

    screen = _press(app, *_pick("hw"), *_edit(_LEVEL, "2"), *_SAVE)

    assert isinstance(screen, _OptionsScreen)
    assert screen.values == {_LEVEL: 2}
    assert app.return_value is None
    assert notify.call_args.args[0].startswith("Could not save: ")


def test_escape_on_the_options_returns_to_the_targets(helper):
    assert isinstance(_press(helper(), *_pick("hw"), "escape"), _TargetScreen)


def test_leaving_with_unsaved_edits_asks_first(helper):
    screen = _press(helper(), *_pick("hw"), *_edit(_LEVEL, "2"), "escape")

    assert isinstance(screen, _ConfirmScreen)
    assert screen.question == "Discard 1 unsaved change?"


@pytest.mark.parametrize(
    "answer, destination", [("y", _TargetScreen), ("n", _OptionsScreen)]
)
def test_the_discard_question_is_answered_with_keys(
    helper, defaults_file, answer, destination
):
    screen = _press(helper(), *_pick("hw"), *_edit(_LEVEL, "2"), "escape", answer)

    assert isinstance(screen, destination)
    assert not defaults_file.exists()


@pytest.mark.parametrize(
    "steps, question",
    [
        ([], "Discard the new default target?"),
        (
            _edit(_LEVEL, "2"),
            "Discard the new default target and 1 unsaved change?",
        ),
    ],
    ids=["target-only", "target-and-option"],
)
def test_quitting_after_choosing_a_new_default_asks_first(helper, steps, question):
    screen = _press(helper(), *_pick("hw"), *steps, "q")

    assert isinstance(screen, _ConfirmScreen)
    assert screen.question == question


def test_quitting_on_the_saved_default_target_does_not_ask(helper):
    app = helper(saved=(JobConfig(qpu_system="hw"), None, None))

    screen = _press(app, *_pick("hw"), "q")

    assert not isinstance(screen, _ConfirmScreen)
    assert app.return_value is None


def test_the_review_says_enter_saves_and_quits(helper):
    label, subtitle = _press(
        helper(),
        *_pick("eon_cpu"),
        "s",
        read=lambda screen: (
            screen.active_bindings["enter"].binding.description,
            screen.query_one(".review", Static).content.subtitle,
        ),
    )

    assert label == "Save and quit"
    assert subtitle.endswith("and quits")


def test_quitting_after_a_failed_save_exits_with_an_error(served, capsys):
    served.app.return_value.save_error = "qoro.json: Permission denied"

    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 1
    assert "Nothing saved: qoro.json: Permission denied" in capsys.readouterr().err


def test_a_failed_save_is_kept_for_the_exit_status(helper, defaults_file):
    defaults_file.parent.write_text("a file where the folder should be")
    app = helper()

    _press(app, *_pick("hw"), *_edit(_LEVEL, "2"), *_SAVE)

    assert app.save_error is not None and str(defaults_file) in app.save_error


def test_quitting_with_unsaved_edits_asks_and_then_saves_nothing(helper, defaults_file):
    app = helper()

    _press(app, *_pick("hw"), *_edit(_LEVEL, "2"), "q", "y")

    assert app.return_value is None
    assert not defaults_file.exists()


def test_the_saved_target_is_highlighted_first(helper):
    saved = (JobConfig(simulator_cluster="eon_cpu"), None, None)

    screen = _press(helper(saved=saved), "enter")

    assert screen.target.name == "eon_cpu"


def test_a_target_with_no_options_says_so(helper):
    screen = _press(helper("braket"), *_pick("hw"))

    assert screen.notes == [
        "BRAKET QPUs take no device options; they keep their own settings.",
        "No options to set.",
    ]


def test_a_system_without_vendor_types_returns_to_the_targets(helper):
    assert isinstance(_press(helper(None), *_pick("hw")), _TargetScreen)


def test_the_text_box_starts_with_the_saved_value(helper):
    screen, value = _press(
        helper(saved=_HW_AT_LEVEL_1),
        *_pick("hw"),
        _row(_LEVEL),
        "enter",
        read=lambda screen: (screen, screen.query_one(Input).value),
    )

    assert isinstance(screen, _TextEditor)
    assert value == "1"


def test_escape_cancels_an_editor_without_changing_anything(helper):
    screen = _press(helper(), *_pick("hw"), _row(_LEVEL), "enter", "escape")

    assert isinstance(screen, _OptionsScreen)
    assert screen.values == {}


def test_the_pane_describes_the_highlighted_option_and_follows_the_cursor(helper):
    specs = _maestro_specs()

    on_bond = _press(
        helper(), *_pick("eon_cpu"), _row("max_bond_dimension"), read=_pane
    )
    on_type = _press(helper(), *_pick("eon_cpu"), _row("simulation_type"), read=_pane)

    assert on_bond == specs["max_bond_dimension"]["description"]
    assert on_type == specs["simulation_type"]["description"]


def test_the_pane_shows_a_service_description_and_is_empty_without_one(helper):
    described = _press(helper(), *_pick("hw"), _row(_LEVEL), read=_pane)
    undescribed = _press(
        helper(), *_pick("hw"), _row("AGGRESSIVE_COMPILING"), read=_pane
    )
    heading = _press(helper(), *_pick("hw"), _row("advanced"), read=_pane)

    assert described == "How hard the transpiler optimises."
    assert undescribed == heading == ""


def test_the_editor_repeats_the_description(helper):
    labels = _press(
        helper(),
        *_pick("eon_cpu"),
        _row("simulation_type"),
        "enter",
        read=lambda screen: [
            str(each.content) for each in screen.query(".description")
        ],
    )

    assert labels == [_maestro_specs()["simulation_type"]["description"]]


@pytest.fixture
def served(mocker):
    service = mocker.create_autospec(QoroService, instance=True)
    service.fetch_vendor_blueprints.return_value = _BLUEPRINTS
    patched = "divi.backends._config_cli."
    mocker.patch("sys.__stdin__.isatty", return_value=True)
    mocker.patch("sys.__stderr__.isatty", return_value=True)
    app = mocker.patch(patched + "ConfigHelper")
    app.return_value.run.return_value = None
    app.return_value.save_error = None
    mocker.patch(patched + "get_available_qpu_systems", return_value=[_system("ibm")])
    mocker.patch(
        patched + "get_available_simulator_clusters",
        return_value=[SimulatorCluster(name="eon_cpu")],
    )
    return mocker.Mock(
        service=mocker.patch(patched + "QoroService", return_value=service),
        app=app,
    )


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Refused: {{}}", response=response)


@pytest.mark.parametrize("stream", ["__stdin__", "__stderr__"])
def test_main_without_a_terminal_fails_at_once(served, mocker, capsys, stream):
    mocker.patch(f"sys.{stream}.isatty", return_value=False)

    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 1
    assert "needs an interactive terminal" in capsys.readouterr().err
    served.service.assert_not_called()


def test_help_works_without_a_terminal(served, mocker, capsys):
    mocker.patch("sys.__stdin__.isatty", return_value=False)

    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "divi-config-helper" in capsys.readouterr().out


@pytest.mark.parametrize(
    "in_environment, status", [(True, 401), (True, 403), (False, 401)]
)
def test_a_refused_api_key_is_reported_with_its_source(
    served, monkeypatch, tmp_path, capsys, in_environment, status
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("QORO_API_KEY=bad\n")
    if in_environment:
        monkeypatch.setenv("QORO_API_KEY", "bad")
        source = "the QORO_API_KEY environment variable"
    else:
        monkeypatch.delenv("QORO_API_KEY", raising=False)
        source = str(tmp_path / ".env")
    served.service.side_effect = _http_error(status)

    with pytest.raises(SystemExit):
        main([])

    assert capsys.readouterr().err == (
        f"The Qoro Service refused the API key from {source} ({status}).\n"
    )


def test_main_fetches_the_targets_without_the_saved_defaults(served):
    main([])

    served.service.assert_called_once_with(use_saved_defaults=False)


def test_main_opens_the_app_on_the_saved_file_and_passes_the_advanced_flag(
    served, defaults_file
):
    save_defaults(defaults_file, job_config=JobConfig(qpu_system="hw"))

    main(["--advanced"])

    path, targets, blueprints, saved = served.app.call_args.args
    assert path == defaults_file
    assert [target.name for target in targets] == ["hw", "eon_cpu"]
    assert blueprints == _BLUEPRINTS
    assert saved == load_defaults(defaults_file)
    assert served.app.call_args.kwargs == {"show_advanced": True, "load_error": None}


def test_a_broken_existing_file_is_handed_to_the_app_to_report(served, defaults_file):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{not json")

    main([])

    load_error = served.app.call_args.kwargs["load_error"]
    assert load_error.startswith(str(defaults_file))
    assert "Expecting property name" in load_error
    assert served.app.call_args.args[3] == _NOTHING


def test_a_saved_target_the_key_cannot_use_is_flagged_and_not_saved_back(
    helper, mocker, defaults_file
):
    saved = (JobConfig(simulator_cluster="gone"), None, None)
    warnings = _press(
        helper(saved=saved),
        read=lambda s: [str(each.content) for each in s.query(".warning")],
    )
    app = helper(saved=saved)
    notify = mocker.spy(app, "notify")

    _press(
        app, *_pick("eon_cpu", edit_only=True), *_edit("max_bond_dimension", "8"), "s"
    )

    assert warnings == [
        "Your saved default target 'gone' is not available to this API key; "
        "press Enter on a target to choose a new one."
    ]
    assert notify.call_args.args[0].startswith("Choose a new default target first")
    assert not defaults_file.exists()


def test_the_first_screen_says_an_unreadable_file_will_be_replaced(helper):
    notes = _press(
        helper(load_error="qoro.json: Expecting property name"),
        read=lambda screen: [str(each.content) for each in screen.query(".warning")],
    )

    assert notes == [
        "qoro.json: Expecting property name\n"
        "Saving replaces it with what you choose here."
    ]


def test_the_review_names_the_unreadable_file_it_replaces(helper):
    screen = _press(
        helper(load_error="qoro.json: Expecting property name"),
        *_pick("hw"),
        *_edit(_LEVEL, "2"),
        "s",
    )

    out = _render(screen.review)

    assert "Replaces the unreadable file: qoro.json: Expecting property name" in out


def test_quitting_with_an_unreadable_file_says_it_is_still_unreadable(
    served, defaults_file, capsys
):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{not json")

    main([])

    out = capsys.readouterr().out
    assert "Nothing saved." in out
    assert "still unreadable" in out and "Expecting property name" in out


def test_a_directory_in_place_of_the_file_stops_the_helper_at_once(
    served, defaults_file, capsys
):
    defaults_file.mkdir(parents=True)

    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 1
    assert "is a directory" in capsys.readouterr().err
    served.service.assert_not_called()


@pytest.mark.parametrize(
    "failure, message",
    [
        (requests.ConnectionError("down"), "Could not reach the Qoro Service: down"),
        (_http_error(500), "The Qoro Service answered 500 Refused: {}"),
        (ValueError("no key"), "no key"),
    ],
    ids=["network", "http-status", "service"],
)
def test_a_failure_to_load_the_targets_is_one_line_not_a_traceback(
    served, capsys, failure, message
):
    served.service.side_effect = failure

    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 1
    assert message in capsys.readouterr().err


def test_a_key_with_no_targets_is_told_so(served, mocker, capsys):
    mocker.patch("divi.backends._config_cli.get_available_qpu_systems", return_value=[])
    mocker.patch(
        "divi.backends._config_cli.get_available_simulator_clusters", return_value=[]
    )

    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 1
    assert "no QPU systems or simulator clusters" in capsys.readouterr().err


def test_the_console_script_is_registered():
    pyproject = tomllib.loads(
        (Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert (
        pyproject["project"]["scripts"]["divi-config-helper"]
        == "divi.backends._config_cli:main"
    )
