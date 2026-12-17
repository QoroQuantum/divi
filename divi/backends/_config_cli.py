# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""``divi-config-helper``: choose a default Qoro Service target and its options."""

import argparse
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, NoReturn

import maestro
import requests
from dotenv import find_dotenv
from pydantic import TypeAdapter, ValidationError
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Input, Label, OptionList, Static

from ._config import (
    _DEVICE_SELECTION_KEYS,
    _TARGET_FIELDS,
    _TOGGLES_BY_WIRE_VALUE,
    DeviceConfig,
    JobConfig,
)
from ._saved_defaults import (
    SECTIONS,
    SavedDefaults,
    defaults_path,
    load_defaults,
    save_defaults,
)
from ._systems import (
    QPUSystem,
    SimulatorCluster,
    get_available_qpu_systems,
    get_available_simulator_clusters,
)
from .runners._maestro import _SIMULATOR_OPTIONS, MaestroConfig
from .runners._qoro import _DEFAULT_SIMULATOR_CLUSTER, QoroService

_console = Console()

_MAESTRO_FIRST_PASS = ("simulator_type", "simulation_type", "max_bond_dimension")

_BOOL = TypeAdapter(bool)
_SCALAR_KINDS = {"number": int, "float": float}
_KINDS_BY_TYPE = {"bool": "toggle", "int": "number", "float": "float"}
_ADVANCED_ROW = "advanced"
_CLEAR = object()

_PINK, _BLUE, _TEXT, _MUTED = "#FF93FA", "#2967A2", "#E9EEF6", "#94A0AA"
_GREEN, _AMBER, _RED = "#50fa7b", "#FFB86C", "#ff5555"
_THEME = Theme(
    name="divi",
    primary=_PINK,
    secondary=_BLUE,
    accent=_PINK,
    success=_GREEN,
    warning=_AMBER,
    error=_RED,
    foreground=_TEXT,
    background="#151616",
    surface="#1E1F20",
    panel="#1E1F20",
    variables={"muted": _MUTED},
)

Spec = dict[str, Any]
Normalise = Callable[[Mapping[str, Any], str, Any], Any]
Target = QPUSystem | SimulatorCluster
Plan = tuple[dict[str, Any], dict[str, Any], dict[str, Any]]


def _value_text(value: Any) -> str:
    if value is None:
        return "not set"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def _allowed_text(rules: Spec) -> str:
    """What one vendor's ``rules`` for an option accept, in words."""
    kind, choices = rules.get("kind"), rules["choices"]
    if kind == "toggle":
        return "on/off"
    if kind == "choice" and choices:
        return " | ".join(choices)
    length = _bounds_text(rules.get("min_length"), rules.get("max_length"))
    if kind == "list":
        text = f"list of {rules.get('item_kind') or 'text'}, comma-separated"
        return f"{text}, {length} items" if length else text
    if kind in _SCALAR_KINDS:
        text = _bounds_text(rules.get("min"), rules.get("max")) or (
            "integer" if kind == "number" else "number"
        )
    else:
        text = "text"
        if pattern := rules.get("pattern"):
            text += f" matching {pattern}"
        if length:
            text += f", {length} characters"
    return " or ".join([*choices, text])


def _bounds_text(low: Any, high: Any) -> str | None:
    if low is not None and high is not None:
        return f"{low}–{high}"
    if low is not None:
        return f"≥ {low}"
    if high is not None:
        return f"≤ {high}"
    return None


def _accepts(rules: Spec, value: Any) -> bool:
    """Whether a vendor whose option follows ``rules`` takes ``value``."""
    kind = rules.get("kind")
    if kind == "toggle" or _value_text(value) in rules["choices"]:
        return True
    if kind == "choice":
        return not rules["choices"]
    if isinstance(value, int | float):
        low, high = rules.get("min"), rules.get("max")
        return (low is None or value >= low) and (high is None or value <= high)
    if kind in _SCALAR_KINDS:
        return False
    if isinstance(value, str) and (pattern := rules.get("pattern")):
        if not re.search(pattern, value):
            return False
    low, high = rules.get("min_length"), rules.get("max_length")
    return (low is None or len(value) >= low) and (high is None or len(value) <= high)


def _refused_by_all(spec: Spec, value: Any) -> bool:
    return not any(_accepts(rules, value) for rules in spec["vendors"].values())


def _merge(by_vendor: Mapping[str, Mapping[str, Any]]) -> Spec:
    """One spec for an option several vendors accept, keeping each vendor's rules."""
    specs = list(by_vendor.values())
    vendors = {}
    for vendor, one in by_vendor.items():
        rules = dict(one) | {"choices": [str(c) for c in one.get("choices") or ()]}
        vendors[vendor] = rules | {"allowed": _allowed_text(rules)}
    spec = dict(specs[0]) | {
        "choices": list(
            dict.fromkeys(
                choice for rules in vendors.values() for choice in rules["choices"]
            )
        ),
        "vendors": vendors,
        "common": any(one.get("ui_editable") for one in specs),
        "description": next(
            (text for one in specs if (text := one.get("description"))), None
        ),
    }
    defaults = {
        vendor: _value_text(
            _TOGGLES_BY_WIRE_VALUE.get(str(one.get("default")), one.get("default"))
        )
        for vendor, one in by_vendor.items()
    }
    if len(set(defaults.values())) == 1:
        default = next(iter(defaults.values()))
        spec["defaults"] = (
            "not set by default" if default == "not set" else f"default {default}"
        )
    else:
        spec["defaults"] = " · ".join(f"{v.upper()} {d}" for v, d in defaults.items())
    allowed = {rules["allowed"] for rules in vendors.values()}
    spec["allowed"] = (
        allowed.pop()
        if len(allowed) == 1
        else " · ".join(
            f"{v.upper()} {rules['allowed']}" for v, rules in vendors.items()
        )
    )
    return spec


def _device_options(
    systems: Sequence[QPUSystem], blueprints: Mapping[str, Mapping]
) -> dict[str, Spec]:
    """Each device key the vendors of ``systems`` accept, with its spec merged across them.

    Raises:
        ValueError: If the service does not report a system's vendors.
    """
    by_key: dict[str, dict[str, Mapping[str, Any]]] = {}
    for system in systems:
        for vendor in dict.fromkeys(qpu.vendor_type for qpu in system.qpus):
            if vendor is None:
                raise ValueError(
                    f"The Qoro Service does not report which vendor the QPUs of "
                    f"'{system.name}' use, so it is too old for divi-config-helper."
                )
            for key, spec in blueprints.get(vendor, {}).get("device", {}).items():
                if key not in _DEVICE_SELECTION_KEYS:
                    by_key.setdefault(key, {})[vendor] = spec
    return {key: _merge(specs) for key, specs in by_key.items()}


def _maestro_specs() -> dict[str, Spec]:
    """Maestro's options as specs, typed as maestro binds them; mapping- and
    list-valued ones are left out."""
    defaults = maestro.SimulatorConfig()
    specs: dict[str, Spec] = {}
    for name in maestro.SimulatorConfig._fields:
        default = getattr(defaults, name)
        if isinstance(default, Mapping | list):
            continue
        field = getattr(maestro.SimulatorConfig, name)
        if isinstance(default, Enum):
            spec = {"kind": "choice", "choices": list(type(default).__members__)}
        else:
            signature = field.fget.__nb_signature__[0][0]
            returned = signature.rpartition("-> ")[2].removesuffix(" | None")
            spec = {"kind": _KINDS_BY_TYPE.get(returned, "text")}
        spec |= {
            "default": default,
            "ui_editable": name in _MAESTRO_FIRST_PASS,
            "description": " ".join(field.__doc__.split()),
        }
        specs[name] = _merge({"maestro": spec})
        if default is None:
            specs[name]["defaults"] = "maestro's default"
    return specs


def _parse_value(text: str, spec: Mapping[str, Any]) -> Any:
    """``text`` as a value of the spec's kind; ranges and choices are the service's to check."""
    text = text.strip()
    kind = spec.get("kind")
    if kind == "toggle":
        return _BOOL.validate_python(text)
    if kind == "choice" or text in spec.get("choices", ()):
        return text
    if kind == "list":
        return [
            _parse_value(part, {"kind": spec.get("item_kind")})
            for part in text.split(",")
        ]
    if kind in _SCALAR_KINDS:
        return _SCALAR_KINDS[kind](text)
    with suppress(ValueError):
        return int(text)
    with suppress(ValueError):
        return float(text)
    return text


def _job_kwargs(
    job_config: JobConfig | None, target: Target | None = None
) -> dict[str, Any]:
    """The fields ``job_config`` sets, with ``target`` replacing its target if given."""
    fields = job_config._set_fields() if job_config is not None else {}
    if target is not None:
        fields = {
            name: value for name, value in fields.items() if name not in _TARGET_FIELDS
        }
        fields[
            "qpu_system" if isinstance(target, QPUSystem) else "simulator_cluster"
        ] = target.name
    return fields


def _identity(values: Mapping[str, Any], key: str, value: Any) -> Any:
    return value


def _maestro_value(values: Mapping[str, Any], key: str, value: Any) -> Any:
    """``value`` as maestro takes it, checked by maestro together with ``values``.

    Raises:
        ValueError: With maestro's reason, if it refuses the options.
    """
    try:
        config = MaestroConfig(**{**values, key: value})
    except ValidationError as exc:
        raise ValueError(exc.errors()[0]["msg"].removeprefix("Value error, ")) from None
    return config._simulator_options()[key]


def _python_value(value: Any) -> str:
    if isinstance(value, Enum):
        return repr(value.name)
    if isinstance(value, maestro.NoiseModel):
        return f"<noise model: {len(value._call_log)} set_* calls>"
    return repr(value)


def _python(*plan: Mapping[str, Any]) -> str:
    """``QoroService(...)`` with the configs a plan saves."""
    arguments = []
    for (name, config_type), fields in zip(SECTIONS.items(), plan):
        if fields:
            call = ", ".join(
                f"{key.lower()}={_python_value(value)}" for key, value in fields.items()
            )
            arguments.append(f"{name}={config_type.__name__}({call})")
    return f"QoroService({', '.join(arguments)})"


def _change_rows(before: Mapping[str, Any], after: Mapping[str, Any]) -> Table:
    rows = Table.grid(padding=(0, 2))
    for key in dict.fromkeys([*before, *after]):
        if key not in before:
            mark, text = Text("+", style=_GREEN), _value_text(after[key])
        elif key not in after:
            mark, text = Text("−", style=_RED), f"{_value_text(before[key])}  cleared"
        elif before[key] != after[key]:
            mark = Text("~", style=_AMBER)
            text = f"{_value_text(before[key])} → {_value_text(after[key])}"
        else:
            mark, text = Text(" "), f"{_value_text(after[key])}  kept"
        rows.add_row(mark, Text(key.lower(), style="bold"), text)
    return rows


def _scope(target: Target) -> str:
    """Which configuration the options of ``target``'s kind are, and what uses them."""
    if isinstance(target, QPUSystem):
        return "QPU device options · used by every QPU system"
    return "Maestro options · used by every simulator cluster"


def _review(
    target: Target,
    previous: str,
    make_default: bool,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    kept: Sequence[str],
    refusals: Sequence[str],
    python: str,
    load_error: str | None,
) -> Group:
    """What saving writes: the default target, each option's change and the
    equivalent Python.

    ``refusals`` are the values some vendors refuse, and ``load_error`` is why
    the existing file could not be read, which saving replaces.
    """
    if make_default:
        kind = "QPU system" if isinstance(target, QPUSystem) else "simulator cluster"
        was = f"  (was {previous})" if previous != target.name else ""
        heading = Text.assemble(
            ("Default target  ", "bold"), target.name, (f"  {kind}{was}", _MUTED)
        )
    else:
        heading = Text.assemble(
            ("Default target  ", "bold"), f"{previous}  (unchanged)"
        )
    parts: list[Any] = [heading, Text(), Text(_scope(target), style="bold")]
    if before or after:
        parts += [
            Text("+ added · ~ changed · − cleared", style=_MUTED),
            _change_rows(before, after),
        ]
    else:
        parts.append(Text("No options set; the defaults apply.", style=_MUTED))
    if refusals:
        parts += [
            Text(),
            Text("Some QPUs will refuse jobs with:", style=f"bold {_AMBER}"),
        ]
        parts += [Text(f"  {refusal}", style=_AMBER) for refusal in refusals]
    if kept:
        parts += [
            Text(),
            Text.assemble(("Also kept in the file  ", "bold"), " · ".join(kept)),
        ]
    if load_error:
        parts += [
            Text(),
            Text(f"Replaces the unreadable file: {load_error}", style=_AMBER),
        ]
    parts += [
        Text(),
        Text("Equivalent in Python", style="bold"),
        Syntax(
            python,
            "python",
            theme="ansi_dark",
            background_color="default",
            word_wrap=True,
        ),
    ]
    return Group(*parts)


def _target_details(target: Target) -> str:
    if isinstance(target, SimulatorCluster):
        tier = f"{target.minimum_tier.replace('_', ' ').capitalize()} tier"
        if target.name == _DEFAULT_SIMULATOR_CLUSTER.name:
            return f"{tier} · used when no target is set"
        return tier

    def listed(names: list[str]) -> str:
        return ", ".join(names[:3]) + (
            f" +{len(names) - 3} more" if len(names) > 3 else ""
        )

    qpus = [qpu for qpu in target.qpus if not qpu.system_kind.startswith("SIMULATOR")]
    simulators = len(target.qpus) - len(qpus)
    counts = f"{len(qpus)} QPU{'' if len(qpus) == 1 else 's'}"
    if simulators:
        counts += f", {simulators} simulator{'' if simulators == 1 else 's'}"
    largest = max((qpu.q_bits for qpu in target.qpus), default=0)
    vendors = sorted(
        {qpu.vendor_type.upper() for qpu in target.qpus if qpu.vendor_type}
    )
    online = [qpu.nickname for qpu in qpus if qpu.status == "ONLINE"]
    return (
        f"{counts} ({listed([qpu.nickname for qpu in target.qpus])}) · "
        f"up to {largest} qubits · {', '.join(vendors)} · "
        f"online: {listed(online) or 'none'}"
    )


def _brand(context: str) -> Static:
    dot = f"  [{_MUTED}]·[/]  "
    title = f"[bold {_PINK}]Qoro[/]{dot}[bold {_TEXT}]divi-config-helper[/]{dot}[{_MUTED}]{escape(context)}[/]"
    return Static(title, classes="brand")


class _Table(DataTable):
    """A row table whose Enter shows in the footer."""

    BINDINGS = [Binding("enter", "select_cursor", "Select")]

    def __init__(self) -> None:
        super().__init__(cursor_type="row", cell_padding=2)


class _ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("y,enter", "dismiss(True)", "Yes"),
        Binding("n,escape", "dismiss(False)", "No"),
    ]

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(classes="editor"):
            yield Label(Text(self.question, style="bold"))
        yield Footer()


class _TargetScreen(Screen[tuple[Target, bool] | None]):
    """Pick the target with the arrow keys; the result says whether it becomes the default."""

    BINDINGS = [
        Binding("e", "choose(False)", "Edit options only"),
        Binding("escape,q", "dismiss", "Quit"),
    ]

    def __init__(
        self, targets: list[Target], current: str, warning: str | None
    ) -> None:
        super().__init__()
        self.targets = targets
        self.current = current
        self.warning = warning

    def compose(self) -> ComposeResult:
        yield _brand("Default target")
        if self.warning:
            yield Label(self.warning, classes="warning", markup=False)
        yield Label(
            "Enter makes the highlighted target your default · e edits the options for every target of its kind.",
            classes="note",
        )
        yield _Table()
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("", "Target", "Type")
        table.add_column("Details", width=72)
        for target in self.targets:
            kind = (
                "QPU system" if isinstance(target, QPUSystem) else "Simulator cluster"
            )
            marker = Text("●", style=_GREEN) if target.name == self.current else " "
            table.add_row(
                marker,
                Text(target.name, style="bold"),
                Text(kind, style=_MUTED),
                Text(_target_details(target), style=_MUTED),
                key=target.name,
                height=None,
            )
        names = [target.name for target in self.targets]
        if self.current in names:
            table.move_cursor(row=names.index(self.current))
        table.focus()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_choose(True)

    def action_choose(self, make_default: bool) -> None:
        if self.targets:
            row = self.query_one(DataTable).cursor_row
            self.dismiss((self.targets[row], make_default))


class _ChoiceEditor(ModalScreen[Any]):
    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def __init__(
        self,
        title: Text,
        hint: str,
        description: str | None,
        choices: list[str],
        current: str,
        convert: Callable[[str], Any],
    ) -> None:
        super().__init__()
        self.title_text, self.hint, self.description = title, hint, description
        self.choices, self.current, self.convert = choices, current, convert

    def compose(self) -> ComposeResult:
        with Vertical(classes="editor"):
            yield Label(self.title_text)
            yield Label(self.hint, classes="hint", markup=False)
            if self.description:
                yield Static(self.description, classes="description", markup=False)
            yield OptionList(*self.choices)
        yield Footer()

    def on_mount(self) -> None:
        options = self.query_one(OptionList)
        options.highlighted = (
            self.choices.index(self.current) if self.current in self.choices else 0
        )
        options.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        try:
            self.dismiss(self.convert(self.choices[event.option_index]))
        except ValueError as exc:
            self.notify(str(exc), severity="error", markup=False)


class _TextEditor(ModalScreen[Any]):
    BINDINGS = [Binding("escape", "dismiss", "Cancel")]

    def __init__(
        self,
        title: Text,
        hint: str,
        description: str | None,
        current: str,
        convert: Callable[[str], Any],
    ) -> None:
        super().__init__()
        self.title_text, self.hint, self.description = title, hint, description
        self.current, self.convert = current, convert

    def compose(self) -> ComposeResult:
        with Vertical(classes="editor"):
            yield Label(self.title_text)
            yield Label(f"{self.hint} · empty clears", classes="hint", markup=False)
            if self.description:
                yield Static(self.description, classes="description", markup=False)
            yield Input(value=self.current)
            yield Static("", classes="error", markup=False)
        yield Footer()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if not event.value.strip():
            self.dismiss(_CLEAR)
            return
        try:
            self.dismiss(self.convert(event.value))
        except ValueError as exc:
            self.query_one(".error", Static).update(str(exc))


class _ReviewScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("enter,y", "dismiss(True)", "Save and quit"),
        Binding("escape", "dismiss", "Keep editing"),
    ]

    def __init__(self, review: Group, path: Path) -> None:
        super().__init__()
        self.review, self.path = review, path

    def compose(self) -> ComposeResult:
        panel = Panel(
            self.review,
            title="Review",
            subtitle=f"Enter writes {self.path} and quits",
            border_style=_BLUE,
        )
        yield Static(panel, classes="review")
        yield Footer()


class _OptionsScreen(Screen[None]):
    """The target's options in one table; Enter edits the highlighted one."""

    BINDINGS = [
        Binding("delete,backspace", "clear", "Clear"),
        Binding("a", "toggle_advanced", "Advanced"),
        Binding("s", "review", "Review & save"),
        Binding("escape", "leave(False)", "Back"),
        Binding("q", "leave(True)", "Quit"),
    ]

    def __init__(
        self,
        target: Target,
        options: dict[str, Spec],
        before: Mapping[str, Any],
        normalise: Normalise,
        notes: list[str],
        save: Callable[[dict[str, Any]], None],
        show_advanced: bool,
        new_default: bool,
    ) -> None:
        super().__init__()
        self.target, self.options = target, options
        self.before, self.values = dict(before), dict(before)
        self.normalise, self.notes, self.save = normalise, notes, save
        self.new_default = new_default
        self.common = [key for key, spec in options.items() if spec["common"]]
        self.advanced: dict[str | None, list[str]] = {}
        for key, spec in options.items():
            if key not in self.common:
                self.advanced.setdefault(spec.get("category"), []).append(key)
        self.show_advanced = show_advanced or not self.common
        self.show_vendors = len({v for s in options.values() for v in s["vendors"]}) > 1

    def compose(self) -> ComposeResult:
        yield _brand(_scope(self.target))
        yield Label(
            f"Enter edits · Delete clears · [{_GREEN}]green[/] saved · "
            f"[bold {_AMBER}]*[/] changed · [bold {_RED}]![/] refused by the service · "
            f"[italic {_MUTED}]dim[/] default",
            classes="note",
        )
        for note in self.notes:
            yield Label(note, classes="note", markup=False)
        yield _Table()
        yield Static("", classes="describe", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("Option", "Value")
        table.add_column("Allowed", width=36)
        if self.show_vendors:
            table.add_column("Vendors")
        self._fill()
        table.focus()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._describe(None if event.row_key is None else event.row_key.value)

    def _describe(self, key: str | None) -> None:
        description = (
            self.options[key].get("description") if key in self.options else None
        )
        self.query_one(".describe", Static).update(description or "")

    def check_action(self, action: str, parameters: Sequence[object]) -> bool | None:
        if action == "toggle_advanced":
            return bool(self.common and self.advanced)
        return True

    def _value_cell(self, key: str) -> Text:
        if key not in self.values:
            if key in self.before:
                return Text(
                    f"* cleared  {self.options[key]['defaults']}",
                    style=f"bold {_AMBER}",
                )
            return Text(self.options[key]["defaults"], style=f"italic {_MUTED}")
        text = _value_text(self.values[key])
        if _refused_by_all(self.options[key], self.values[key]):
            return Text(f"! {text}", style=f"bold {_RED}")
        if self.before.get(key) == self.values[key]:
            return Text(text, style=_GREEN)
        return Text(f"* {text}", style=f"bold {_AMBER}")

    def _fill(self) -> None:
        table = self.query_one(DataTable)
        row = table.cursor_row
        table.clear()

        def heading(key: str, text: str) -> None:
            blanks = [""] * (len(table.columns) - 1)
            table.add_row(Text(text, style=f"bold {_PINK}"), *blanks, key=key)

        def option(key: str) -> None:
            spec = self.options[key]
            cells = [
                Text(key.lower(), style="bold"),
                self._value_cell(key),
                Text(spec["allowed"], style=_MUTED),
            ]
            if self.show_vendors:
                vendors = ", ".join(vendor.upper() for vendor in spec["vendors"])
                cells.append(Text(vendors, style=_MUTED))
            table.add_row(*cells, key=key, height=None)

        for key in self.common:
            option(key)
        if self.advanced and self.common:
            count = sum(map(len, self.advanced.values()))
            arrow = "▾" if self.show_advanced else "▸"
            heading(_ADVANCED_ROW, f"{arrow} {count} advanced options")
        for category, keys in self.advanced.items():
            listed = [
                key
                for key in keys
                if self.show_advanced or key in self.values or key in self.before
            ]
            if listed and category:
                heading(category, category.replace("_", " ").capitalize())
            for key in listed:
                option(key)
        table.move_cursor(row=min(row, table.row_count - 1))
        self._describe(self._highlighted())

    def _highlighted(self) -> str | None:
        table = self.query_one(DataTable)
        if not table.row_count:
            return None
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value

    def _set(self, key: str, value: Any) -> None:
        if value is None:
            return
        if value is _CLEAR:
            self.values.pop(key, None)
        else:
            self.values[key] = value
        self._fill()

    def _edit_row(self, key: str) -> None:
        spec, current = self.options[key], self.values.get(key)
        title = Text(key.lower(), style="bold")
        hint = f"{spec['allowed']} · {spec['defaults']}"
        description = spec.get("description")

        def convert(typed: str) -> Any:
            rejected = (
                f"{key.lower()}: {typed!r} is not accepted; allowed: {spec['allowed']}."
            )
            try:
                value = _parse_value(typed, spec)
            except ValueError:
                raise ValueError(rejected) from None
            if _refused_by_all(spec, value):
                raise ValueError(rejected)
            return self.normalise(self.values, key, value)

        callback = partial(self._set, key)
        if spec["kind"] == "toggle" or (spec["kind"] == "choice" and spec["choices"]):
            choices = ["on", "off"] if spec["kind"] == "toggle" else spec["choices"]
            editor = _ChoiceEditor(
                title, hint, description, choices, _value_text(current), convert
            )
        else:
            text = "" if current is None else _value_text(current)
            editor = _TextEditor(title, hint, description, text, convert)
        self.app.push_screen(editor, callback)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        key = event.row_key.value
        if key == _ADVANCED_ROW:
            self.action_toggle_advanced()
        elif key in self.options:
            self._edit_row(key)

    def action_clear(self) -> None:
        key = self._highlighted()
        if key in self.options:
            self._set(key, _CLEAR)

    def action_toggle_advanced(self) -> None:
        self.show_advanced = not self.show_advanced
        self._fill()

    def action_leave(self, exit_app: bool) -> None:
        def depart(discard: bool | None = True) -> None:
            if not discard:
                return
            if exit_app:
                self.app.exit(None)
            else:
                self.dismiss(None)

        changed = sum(
            self.before.get(key) != self.values.get(key)
            for key in {*self.before, *self.values}
        )
        unsaved = ["the new default target"] if exit_app and self.new_default else []
        if changed:
            unsaved.append(f"{changed} unsaved change{'s' if changed != 1 else ''}")
        if not unsaved:
            depart()
            return
        self.app.push_screen(
            _ConfirmScreen(f"Discard {' and '.join(unsaved)}?"), depart
        )

    def action_review(self) -> None:
        self.save(dict(self.values))


class ConfigHelper(App[Path | None]):
    """``divi-config-helper``'s screens: the target, then its options; returns the path saved to."""

    TITLE = "divi-config-helper"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    .note { color: $muted; padding: 1 2 0 2; }
    .warning { color: $warning; padding: 1 2 0 2; }
    .hint { color: $muted; }
    .describe { padding: 1 2; height: auto; min-height: 4; max-height: 8; background: $surface; }
    .description { margin-top: 1; width: 100%; }
    .brand { dock: top; height: 3; background: $surface; color: $foreground; padding: 1 2; }
    DataTable { height: 1fr; margin: 1 2; background: $background; }
    DataTable > .datatable--header { background: $surface; color: $primary; text-style: bold; }
    DataTable > .datatable--cursor { background: $secondary 60%; color: $foreground; text-style: bold; }
    DataTable > .datatable--hover { background: $surface; }
    OptionList > .option-list--option-highlighted { background: $secondary 60%; color: $foreground; text-style: bold; }
    OptionList > .option-list--option-hover { background: $surface; }
    ModalScreen { align: center middle; background: $background 70%; }
    .editor { width: 72; height: auto; max-height: 90%; padding: 1 2; border: round $secondary; background: $surface; }
    .editor OptionList { height: auto; max-height: 20; margin-top: 1; border: none; background: $surface; }
    Input { background: $background; border: round $secondary; margin-top: 1; }
    Input:focus { border: round $primary; }
    .error { color: $error; height: auto; }
    .review { width: 100; height: auto; max-height: 90%; }
    """

    def __init__(
        self,
        path: Path,
        targets: list[Target],
        blueprints: Mapping[str, Mapping],
        saved: SavedDefaults,
        *,
        show_advanced: bool = False,
        load_error: str | None = None,
    ) -> None:
        super().__init__()
        self.register_theme(_THEME)
        self.theme = _THEME.name
        self.path, self.targets, self.blueprints = path, targets, blueprints
        self.job_config, self.maestro_config, self.device_config = saved
        target = (
            None
            if self.job_config is None
            else self.job_config.qpu_system or self.job_config.simulator_cluster
        )
        saved_target = target if isinstance(target, str) else None
        self.unavailable = saved_target not in {None, *(t.name for t in targets)}
        self.previous = saved_target or _DEFAULT_SIMULATOR_CLUSTER.name
        self.show_advanced = show_advanced
        self.load_error = load_error
        self.save_error: str | None = None
        if load_error:
            self.warning = (
                f"{load_error}\nSaving replaces it with what you choose here."
            )
        elif self.unavailable:
            self.warning = (
                f"Your saved default target '{self.previous}' is not available to "
                "this API key; press Enter on a target to choose a new one."
            )
        else:
            self.warning = None

    def on_mount(self) -> None:
        self._choose()

    def _choose(self, _: None = None) -> None:
        self.push_screen(
            _TargetScreen(self.targets, self.previous, self.warning), self._open
        )

    def _plan(
        self, target: Target, make_default: bool, values: Mapping[str, Any]
    ) -> Plan:
        """The keyword arguments of the job, Maestro and device configs saving would write."""
        job = _job_kwargs(self.job_config, target if make_default else None)
        saved_maestro = self.maestro_config._set_fields() if self.maestro_config else {}
        saved_device = self.device_config.to_payload() if self.device_config else {}
        if isinstance(target, QPUSystem):
            return job, saved_maestro, dict(values)
        rest = {
            name: value
            for name, value in saved_maestro.items()
            if name not in _SIMULATOR_OPTIONS
        }
        return job, rest | dict(values), saved_device

    def _confirm(
        self,
        target: Target,
        make_default: bool,
        options: Mapping[str, Spec],
        before: Mapping[str, Any],
        kept: Sequence[str],
        values: Mapping[str, Any],
    ) -> None:
        if values == before and (not make_default or target.name == self.previous):
            self.notify("No changes to save.")
            return
        if self.unavailable and not make_default:
            self.notify(
                f"Choose a new default target first: '{self.previous}' is not "
                "available to this API key.",
                severity="error",
                markup=False,
            )
            return
        refused = {
            key: [
                vendor
                for vendor, rules in options[key]["vendors"].items()
                if not _accepts(rules, value)
            ]
            for key, value in values.items()
            if key in options
        }
        if blocked := [
            key.lower()
            for key, vendors in refused.items()
            if len(vendors) == len(options[key]["vendors"])
        ]:
            self.notify(
                "Fix or clear the values in red to save; the service would refuse "
                f"jobs with them: {', '.join(blocked)}.",
                severity="error",
                markup=False,
            )
            return
        refusals = [
            f"{key.lower()} = {_value_text(values[key])}  ("
            + "; ".join(
                f"{vendor.upper()} takes {options[key]['vendors'][vendor]['allowed']}"
                for vendor in vendors
            )
            + ")"
            for key, vendors in refused.items()
            if vendors
        ]
        plan = self._plan(target, make_default, values)
        review = _review(
            target,
            self.previous,
            make_default,
            before,
            values,
            kept,
            refusals,
            _python(*plan),
            self.load_error,
        )

        def saved(confirmed: bool | None) -> None:
            if not confirmed:
                return
            job, maestro_kwargs, device_kwargs = plan
            try:
                save_defaults(
                    self.path,
                    JobConfig(**job) if job else None,
                    MaestroConfig(**maestro_kwargs) if maestro_kwargs else None,
                    DeviceConfig(**device_kwargs) if device_kwargs else None,
                )
            except (OSError, ValueError) as exc:
                self.save_error = str(exc)
                self.notify(f"Could not save: {exc}", severity="error", markup=False)
            else:
                self.exit(self.path)

        self.push_screen(_ReviewScreen(review, self.path), saved)

    def _open(self, choice: tuple[Target, bool] | None) -> None:
        if choice is None:
            self.exit(None)
            return
        target, make_default = choice
        kept = [
            f"{name}={value!r}"
            for name, value in _job_kwargs(self.job_config).items()
            if name not in _TARGET_FIELDS
        ]
        notes: list[str] = []
        if isinstance(target, QPUSystem):
            systems = [each for each in self.targets if isinstance(each, QPUSystem)]
            try:
                options = _device_options(systems, self.blueprints)
            except ValueError as exc:
                self.notify(str(exc), severity="error", markup=False)
                self._choose()
                return
            vendors = {qpu.vendor_type for system in systems for qpu in system.qpus}
            for vendor in sorted(filter(None, vendors)):
                if not self.blueprints.get(vendor, {}).get("device"):
                    notes.append(
                        f"{vendor.upper()} QPUs take no device options; they keep their own settings."
                    )
            before = self.device_config.to_payload() if self.device_config else {}
            normalise: Normalise = _identity
            if self.maestro_config is not None:
                kept.append("Maestro settings for simulator targets")
        else:
            options = _maestro_specs()
            before = (
                self.maestro_config._simulator_options() if self.maestro_config else {}
            )
            normalise = _maestro_value
            if self.device_config is not None:
                kept.append("device options for QPU targets")
        if not options:
            notes.append("No options to set.")

        save = partial(self._confirm, target, make_default, options, before, kept)
        screen = _OptionsScreen(
            target,
            options,
            before,
            normalise,
            notes,
            save,
            self.show_advanced,
            new_default=make_default and target.name != self.previous,
        )
        self.push_screen(screen, self._choose)


def _fail(message: str) -> NoReturn:
    Console(stderr=True, soft_wrap=True).print(
        message, style="red", markup=False, highlight=False
    )
    raise SystemExit(1)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``divi-config-helper`` console script."""
    parser = argparse.ArgumentParser(
        prog="divi-config-helper",
        description="Choose a default Qoro Service target and its options.",
    )
    parser.add_argument(
        "--advanced", action="store_true", help="Start with the advanced options shown."
    )
    args = parser.parse_args(argv)
    if not all(
        stream is not None and stream.isatty()
        for stream in (sys.__stdin__, sys.__stderr__)
    ):
        _fail(
            "divi-config-helper needs an interactive terminal; run it from a "
            "terminal, not a notebook cell or script. In scripts and CI, pass "
            "JobConfig, MaestroConfig and DeviceConfig to QoroService instead."
        )
    path = defaults_path()
    if path.is_dir():
        _fail(
            f"{path} is a directory, not a file. "
            "Remove or rename it, then run divi-config-helper again."
        )
    saved: SavedDefaults = (None, None, None)
    load_error = None
    try:
        saved = load_defaults(path)
    except ValueError as exc:
        load_error = str(exc)

    try:
        with _console.status("Fetching targets from the Qoro Service…"):
            service = QoroService(use_saved_defaults=False)
            blueprints = service.fetch_vendor_blueprints()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (401, 403):
            source = (
                "the QORO_API_KEY environment variable"
                if os.environ.get("QORO_API_KEY")
                else find_dotenv(usecwd=True) or "a .env file"
            )
            _fail(f"The Qoro Service refused the API key from {source} ({status}).")
        _fail(f"The Qoro Service answered {exc}")
    except requests.RequestException as exc:
        _fail(f"Could not reach the Qoro Service: {exc}")
    except ValueError as exc:
        _fail(str(exc))

    targets: list[Target] = [
        *get_available_qpu_systems(),
        *get_available_simulator_clusters(),
    ]
    if not targets:
        _fail("This API key can use no QPU systems or simulator clusters.")
    app = ConfigHelper(
        path,
        targets,
        blueprints,
        saved,
        show_advanced=args.advanced,
        load_error=load_error,
    )
    if app.run() is None:
        if app.save_error is not None:
            _fail(f"Nothing saved: {app.save_error}")
        _console.print("Nothing saved.")
        if load_error:
            _console.print(
                f"{load_error}\nIt is still unreadable, so QoroService() will refuse it.",
                style="yellow",
                markup=False,
            )
    else:
        _console.print(f"[green]✓[/green] Saved to {escape(str(path))}")
