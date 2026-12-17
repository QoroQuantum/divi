# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest

from divi.backends import DeviceConfig, JobConfig, MaestroConfig, SimulatorCluster
from divi.backends._saved_defaults import (
    defaults_path,
    load_defaults,
    save_defaults,
)


def test_round_trip_keeps_each_config(defaults_file):
    maestro_config = MaestroConfig(
        max_bond_dimension=64, simulation_type="MatrixProductState"
    )
    device_config = DeviceConfig(
        twirling_enable_gates=True, transpile_optimization_level=1
    )

    save_defaults(
        defaults_file,
        job_config=JobConfig(qpu_system="hw", shots=500),
        maestro_config=maestro_config,
        device_config=device_config,
    )
    job_config, loaded_maestro, loaded_device = load_defaults(defaults_file)

    assert loaded_maestro == maestro_config
    assert loaded_device == device_config
    assert job_config.model_fields_set == {"qpu_system", "shots"}
    assert job_config.qpu_system == "hw"
    assert job_config.shots == 500


def test_target_objects_are_saved_as_names_and_unset_fields_are_left_out(
    defaults_file,
):
    save_defaults(
        defaults_file,
        job_config=JobConfig(
            simulator_cluster=SimulatorCluster(name="eon_cpu"), tag=None
        ),
    )

    saved = json.loads(defaults_file.read_text())

    assert saved == {"job_config": {"simulator_cluster": "eon_cpu"}}


def test_the_default_path_is_qoro_json_in_the_user_config_folder(defaults_file):
    assert defaults_path() == defaults_file

    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert load_defaults() == (None, None, DeviceConfig(use_mitigation=True))


def test_saving_leaves_no_temporary_file_behind(defaults_file):
    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert [entry.name for entry in defaults_file.parent.iterdir()] == ["qoro.json"]


def test_a_failed_replace_keeps_the_old_file_and_leaves_nothing_behind(
    mocker, defaults_file
):
    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))
    before = defaults_file.read_bytes()
    mocker.patch(
        "divi.backends._saved_defaults.os.replace", side_effect=OSError("disk full")
    )

    with pytest.raises(ValueError, match="disk full") as exc_info:
        save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=False))

    assert str(exc_info.value).startswith(str(defaults_file))
    assert defaults_file.read_bytes() == before
    assert [entry.name for entry in defaults_file.parent.iterdir()] == ["qoro.json"]


def test_saving_over_a_directory_names_the_file_not_a_temporary_one(defaults_file):
    defaults_file.mkdir(parents=True)

    with pytest.raises(ValueError, match="is a directory") as exc_info:
        save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert str(exc_info.value).startswith(str(defaults_file))
    assert [entry.name for entry in defaults_file.parent.iterdir()] == ["qoro.json"]


def test_saving_through_a_relative_symlink_writes_its_target(defaults_file, tmp_path):
    dotfiles = tmp_path / "dotfiles" / "qoro.json"
    dotfiles.parent.mkdir()
    dotfiles.write_text("{}")
    defaults_file.parent.mkdir(parents=True)
    defaults_file.symlink_to(Path("..") / "dotfiles" / "qoro.json")

    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert defaults_file.is_symlink()
    assert load_defaults(dotfiles) == (None, None, DeviceConfig(use_mitigation=True))
    assert [entry.name for entry in dotfiles.parent.iterdir()] == ["qoro.json"]


def test_a_failure_outside_the_file_names_the_path_that_failed(defaults_file):
    defaults_file.parent.write_text("not a folder")

    with pytest.raises(ValueError) as exc_info:
        save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert str(exc_info.value).startswith(str(defaults_file))
    assert repr(str(defaults_file.parent)) in str(exc_info.value)


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX file modes")
def test_saving_keeps_the_files_mode(defaults_file):
    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))
    defaults_file.chmod(0o644)

    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=False))

    assert defaults_file.stat().st_mode & 0o777 == 0o644


def test_saved_keys_are_sorted_and_end_with_a_newline(defaults_file):
    save_defaults(
        defaults_file,
        job_config=JobConfig(shots=500, qpu_system="hw"),
        maestro_config=MaestroConfig(seed=7, max_bond_dimension=64),
    )

    text = defaults_file.read_text()
    saved = json.loads(text)

    assert text.endswith("}\n")
    assert list(saved) == ["job_config", "maestro_config"]
    assert list(saved["job_config"]) == ["qpu_system", "shots"]
    assert list(saved["maestro_config"]) == ["max_bond_dimension", "seed"]


def test_enum_options_are_saved_as_names_and_read_by_name_or_code(defaults_file):
    maestro_config = MaestroConfig(simulation_type="MatrixProductState")
    save_defaults(defaults_file, maestro_config=maestro_config)
    saved = json.loads(defaults_file.read_text())["maestro_config"]["simulation_type"]
    by_name = load_defaults(defaults_file)

    defaults_file.write_text(
        json.dumps(
            {
                "maestro_config": {
                    "simulation_type": maestro_config.simulation_type.value
                }
            }
        )
    )

    assert saved == "MatrixProductState"
    assert by_name == load_defaults(defaults_file) == (None, maestro_config, None)


def test_a_missing_file_loads_nothing(defaults_file):
    assert load_defaults(defaults_file) == (None, None, None)


def test_a_path_that_cannot_be_read_names_itself(defaults_file):
    defaults_file.mkdir(parents=True)

    with pytest.raises(ValueError, match="directory") as exc_info:
        load_defaults(defaults_file)

    assert str(exc_info.value).startswith(str(defaults_file))


def test_absent_sections_are_left_out(defaults_file):
    save_defaults(defaults_file, device_config=DeviceConfig(use_mitigation=True))

    assert load_defaults(defaults_file) == (
        None,
        None,
        DeviceConfig(use_mitigation=True),
    )


@pytest.mark.parametrize(
    "content, problem",
    [
        ("{not json", "Expecting property name"),
        (json.dumps({"simulator": {}}), "simulator"),
        (json.dumps({"job_config": {"shotz": 1}}), "shotz"),
        (json.dumps({"job_config": {"shots": "many"}}), "shots"),
        (json.dumps({"maestro_config": {"bogus_option": 1}}), "bogus_option"),
        (json.dumps({"maestro_config": {"max_bond_dimension": "wide"}}), "maestro"),
        (json.dumps({"maestro_config": {"simulation_type": "Bogus"}}), "Bogus"),
        ("[]", "JSON object"),
        (json.dumps({"job_config": []}), "job_config"),
        (json.dumps({"maestro_config": {"noise_model": [{"x": 1}]}}), "method"),
    ],
    ids=[
        "invalid_json",
        "unknown_section",
        "unknown_job_field",
        "wrong_typed_shots",
        "unknown_maestro",
        "wrong_typed_maestro_value",
        "unknown_enum_name",
        "not_an_object",
        "section_not_an_object",
        "noise_call_without_method",
    ],
)
def test_a_bad_file_names_itself_and_the_problem(defaults_file, content, problem):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text(content)

    with pytest.raises(ValueError, match=problem) as exc_info:
        load_defaults(defaults_file)

    assert str(exc_info.value).startswith(str(defaults_file))
