import os
import select
import shlex
import shutil
import sys
import time
from collections.abc import Callable
from typing import Protocol

import click
from prompt_toolkit.application import Application, get_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    BufferControl,
    Float,
    FloatContainer,
    HSplit,
    Layout,
    VSplit,
    Window,
    WindowAlign,
)
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu, CompletionsMenuControl
from prompt_toolkit.layout.processors import BeforeInput
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from rich.align import Align
from rich.console import Group
from rich.table import Table
from rich.text import Text

from dirseek.theme import BORDER, GOLD, MIST, MUTED, SILVER, WARNING, get_console

PROMPT = "dirseek> "

STYLE = Style.from_dict(
    {
        "completion-menu": "bg:default",
        "completion-menu.completion": f"bg:default {SILVER}",
        "completion-menu.completion.current": f"bg:default {GOLD} bold",
        "completion-menu.meta.completion": f"bg:default {MUTED}",
        "completion-menu.meta.completion.current": f"bg:default {MIST}",
        "prompt.name": SILVER,
        "prompt.arrow": f"{GOLD} bold",
        "box.border": GOLD,
        "completion-menu.arrow": f"bg:default {GOLD} bold",
        "select.title": f"{SILVER} bold",
        "select.pointer": f"{GOLD} bold",
        "select.current": f"{GOLD} bold",
        "select.option": SILVER,
        "select.hint": MUTED,
        "select.detail": MUTED,
        "select.button": f"{SILVER} bold",
        "select.mark": f"{GOLD} bold",
        "select.size": f"{GOLD} bold",
        "hint": MUTED,
        "toggle.edge": BORDER,
        "toggle.on": f"{GOLD} bold",
        "toggle.off": MUTED,
        "toggle.focus": f"bg:{GOLD} #1E1E1E bold",
        "hint.key": f"{SILVER} bold",
        "status": MUTED,
        "status.on": GOLD,
        "status.dim": "#5E5C36",
        "status.busy": f"{GOLD} bold",
        "status.value": SILVER,
        "status.warning": WARNING,
    }
)

STYLED_PROMPT = FormattedText(
    [("class:prompt.name", "dirseek"), ("class:prompt.arrow", ">"), ("", " ")]
)


class LiveSwitch(Protocol):
    def state(self) -> bool | None: ...

    def switch(self) -> None: ...


def _description(command: click.Command) -> str:
    text = command.short_help or command.help or ""
    return text.strip().split("\n")[0]


def _is_argless(command: click.Command) -> bool:
    if hasattr(command, "commands"):
        return False
    return not any(getattr(param, "required", False) for param in command.params)


COMMAND_ORDER = ["init", "source", "index", "search", "locate", "folder", "status", "scan", "clear", "exit"]

HINT_NAMES = {
    "query": "query",
    "path": "folder",
    "directory": "folder",
    "name": "name",
    "file": "file",
}

FOLDER_NAME_COMMANDS = {"show", "remove", "update", "rename", "exclude"}
FOLDER_PAIR_COMMANDS = {"exclude"}
def _hint(command: click.Command) -> str:
    if hasattr(command, "commands"):
        return "<option>"
    return " ".join(
        f"<{HINT_NAMES.get(param.name, param.name)}>"
        if param.required
        else f"[{HINT_NAMES.get(param.name, param.name)}]"
        for param in command.params
        if param.param_type_name == "argument"
    )


def command_entries(root: click.Group) -> dict[str, tuple[str, bool, str, dict]]:
    entries: dict[str, tuple[str, bool, str, dict]] = {}
    for name, command in root.commands.items():
        subs = {}
        if hasattr(command, "commands"):
            subs = {
                sub_name: (_description(sub), _is_argless(sub), _hint(sub))
                for sub_name, sub in command.commands.items()
            }
        entries[name] = (_description(command), _is_argless(command), _hint(command), subs)
    entries["clear"] = ("Clear the screen and show the commands again.", True, "", {})
    entries["exit"] = ("Close dirseek.", True, "", {})
    ordered = [name for name in COMMAND_ORDER if name in entries]
    ordered += [name for name in entries if name not in COMMAND_ORDER]
    return {name: entries[name] for name in ordered}


def command_options(root: click.Group) -> dict[str, list[tuple[str, str, bool]]]:
    result: dict[str, list[tuple[str, str, bool]]] = {}

    def collect(name: str, command: click.Command) -> None:
        flags = []
        for param in command.params:
            if param.param_type_name != "option":
                continue
            for flag in [*param.opts, *param.secondary_opts]:
                if flag.startswith("--"):
                    flags.append((flag, getattr(param, "help", "") or "", not param.is_flag))
        if flags:
            result[name] = flags

    for name, command in root.commands.items():
        if hasattr(command, "commands"):
            for sub_name, sub in command.commands.items():
                collect(f"{name} {sub_name}", sub)
        else:
            collect(name, command)
    return result


def _label(name: str, hint: str) -> str:
    return f"/{name} {hint}".strip()


def _completion(text, start, display, meta, *, auto=True, value=False) -> Completion:
    completion = Completion(text, start_position=start, display=display, display_meta=meta)
    completion.auto = auto
    completion.value = value
    return completion


def _plain(text: str) -> bool:
    try:
        return shlex.split(text) == text.split()
    except ValueError:
        return False


def _split_partial(text: str) -> tuple[list[str], bool] | None:
    for suffix in ("", "'", '"'):
        try:
            return shlex.split(text + suffix), bool(suffix)
        except ValueError:
            continue
    return None


class SlashCompleter(Completer):
    def __init__(
        self,
        entries,
        sources: Callable[[], list[str]],
        options,
        folders: Callable[[], dict[str, list[str]]] = dict,
        apps: Callable[[], list] = list,
    ) -> None:
        self.entries = entries
        self.sources = sources
        self.options = options
        self.folders = folders
        self.apps = apps

    def _app_completions(self, text: str, argument: str):
        from dirseek.ai.text import fold
        from dirseek.apps import matching

        typed = argument.strip().strip("'\"")
        for app in matching(self.apps(), typed):
            if fold(app.name) == fold(typed):
                continue
            value = app.name if _plain(app.name) else shlex.quote(app.name)
            meta = f"{app.description} · {app.kind}" if app.description else app.kind
            display = _fit(app.name, APP_NAME_WIDTH)
            yield _completion(f"/locate {value}", -len(text), display, meta, auto=False)

    def _folder_completions(self, text: str, command: str, sub: str, argument: str):
        if argument.startswith("-"):
            return
        parsed = _split_partial(argument)
        if parsed is None:
            return
        tokens, open_quote = parsed
        data = self.folders()
        closed = argument.endswith(" ") and not open_quote

        if sub in FOLDER_PAIR_COMMANDS and tokens and (len(tokens) > 1 or closed):
            if sub != "exclude" or tokens[0] not in data or len(tokens) > 2:
                return
            typed = "" if len(tokens) == 1 else tokens[1]
            if len(tokens) == 2 and closed:
                return
            prefix = f"/{command} {sub} {shlex.quote(tokens[0])} "
            for filename in data[tokens[0]]:
                if filename.startswith(typed):
                    yield _completion(
                        prefix + shlex.quote(filename), -len(text), filename, "", auto=False
                    )
            return

        typed = argument.lstrip("'\"").rstrip("'\"") if sub not in FOLDER_PAIR_COMMANDS else (
            tokens[0] if tokens else ""
        )
        for name in data:
            if name.startswith(typed) and name != typed:
                yield _completion(
                    f"/{command} {sub} {shlex.quote(name)}", -len(text), name, "", auto=False
                )

    def _option_completions(self, name: str, words: list[str]):
        used = set(words)
        last = words[-1] if words else ""
        for flag, description, value in self.options.get(name, []):
            if flag in used or not flag.startswith(last):
                continue
            yield _completion(flag, -len(last), flag, description, auto=False, value=value)

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        body = text[1:]
        if " " not in body:
            for name, (_, _, hint, _) in self.entries.items():
                if name.startswith(body.lower()):
                    yield _completion(f"/{name}", -len(text), _label(name, hint), "")
            return

        words = body.split(" ")
        command = words[0]
        entry = self.entries.get(command)
        if entry is None:
            return

        if command == "locate":
            yield from self._app_completions(text, " ".join(words[1:]))
            return

        subs = entry[3]
        if not subs:
            last = words[-1]
            if last == "" or last.startswith("-"):
                yield from self._option_completions(command, words[1:])
            return

        if len(words) == 2:
            for name, (description, _, hint) in subs.items():
                if name.startswith(words[1].lower()):
                    yield _completion(
                        f"/{command} {name}",
                        -len(text),
                        f"{name} {hint}".strip(),
                        description,
                    )
            return

        sub = words[1]
        if sub not in subs:
            return

        argument = " ".join(words[2:])
        if command == "folder" and sub in FOLDER_NAME_COMMANDS:
            yield from self._folder_completions(text, command, sub, argument)
        elif sub == "remove":
            typed = argument.strip("'\"")
            for path in self.sources():
                if path.startswith(typed):
                    yield _completion(
                        f"/{command} remove {shlex.quote(path)}",
                        -len(text),
                        path,
                        "",
                        auto=False,
                    )
        elif sub == "add" and len(words) == 3 and "all".startswith(words[2].lower()):
            yield _completion(
                f"/{command} add all",
                -len(text),
                "all",
                "Home folder (your whole personal directory)",
                auto=False,
            )

        if words[-1] == "" or words[-1].startswith("-"):
            yield from self._option_completions(f"{command} {sub}", words[2:])


def _is_complete_without_arguments(text: str, entries) -> bool:
    try:
        tokens = shlex.split(text.strip())
    except ValueError:
        return False
    if not tokens or not tokens[0].startswith("/") or tokens[0][1:] not in entries:
        return False
    _, argless, _, subs = entries[tokens[0][1:]]
    if not subs:
        return argless or len(tokens) >= 2
    if len(tokens) < 2 or tokens[1] not in subs:
        return False
    _, sub_argless, _ = subs[tokens[1]]
    return sub_argless or len(tokens) >= 3


def make_reader(
    root: click.Group,
    sources: Callable[[], list[str]] = list,
    folders: Callable[[], dict[str, list[str]]] = dict,
    apps: Callable[[], list] = list,
    status: Callable[[], list[tuple[str, str]]] | None = None,
    live: LiveSwitch | None = None,
) -> Callable[[], str]:
    if not sys.stdin.isatty():
        return lambda: input(PROMPT)

    entries = command_entries(root)
    bindings = KeyBindings()
    focus = {"live": False}
    on_button = Condition(lambda: focus["live"])
    can_reach_button = Condition(
        lambda: not focus["live"] and live is not None and live.state() is not None
    )

    @bindings.add("down", filter=can_reach_button & ~has_completions)
    def _to_button(event) -> None:
        focus["live"] = True

    @bindings.add("up", filter=on_button)
    @bindings.add("escape", filter=on_button, eager=True)
    def _from_button(event) -> None:
        focus["live"] = False

    @bindings.add("enter", filter=on_button)
    def _switch(event) -> None:
        live.switch()

    @bindings.add("down", filter=on_button)
    def _stay(event) -> None:
        pass

    @bindings.add(Keys.Any, filter=on_button)
    def _type(event) -> None:
        focus["live"] = False
        event.current_buffer.insert_text(event.data)
        if event.current_buffer.text.startswith("/"):
            event.current_buffer.start_completion(select_first=False)

    @bindings.add("enter", filter=has_completions)
    def _accept(event) -> None:
        buffer = event.current_buffer
        state = buffer.complete_state
        completion = state.current_completion

        if completion is None:
            first = state.completions[0]
            if not getattr(first, "auto", True):
                if _is_complete_without_arguments(buffer.text, entries):
                    buffer.validate_and_handle()
                return
            completion = first

        buffer.apply_completion(completion)
        if getattr(completion, "value", False):
            buffer.insert_text(" ")
        elif _is_complete_without_arguments(buffer.text, entries):
            buffer.validate_and_handle()
        else:
            buffer.insert_text(" ")

    @bindings.add("backspace")
    @bindings.add("c-h")
    def _backspace(event) -> None:
        buffer = event.current_buffer
        buffer.delete_before_cursor(1)
        if buffer.text.startswith("/"):
            buffer.start_completion(select_first=False)

    @bindings.add("c-w")
    def _delete_word(event) -> None:
        buffer = event.current_buffer
        buffer.delete_before_cursor(
            count=-buffer.document.find_start_of_previous_word(count=1) or 1
        )
        if buffer.text.startswith("/"):
            buffer.start_completion(select_first=False)

    @bindings.add("tab")
    def _tab(event) -> None:
        buffer = event.current_buffer
        if buffer.complete_state:
            buffer.complete_next()
        else:
            buffer.start_completion(select_first=True)

    @bindings.add("c-c")
    def _interrupt(event) -> None:
        event.app.exit(exception=KeyboardInterrupt)

    @bindings.add("c-d")
    def _eof(event) -> None:
        if not event.current_buffer.text:
            event.app.exit(exception=EOFError)

    def _accept_line(buffer: Buffer) -> bool:
        application.exit(result=buffer.text)
        return False

    buffer = Buffer(
        completer=SlashCompleter(entries, sources, command_options(root), folders, apps),
        complete_while_typing=True,
        history=InMemoryHistory(),
        multiline=False,
        accept_handler=_accept_line,
    )
    application = Application(
        layout=_input_layout(buffer, status, live, focus),
        key_bindings=bindings,
        style=STYLE,
        erase_when_done=True,
        refresh_interval=STATUS_REFRESH if status or live else None,
    )

    def read() -> str:
        buffer.reset()
        focus["live"] = False
        text = application.run()
        if text.strip():
            echo_command(text)
        return text

    return read


MENU_HEIGHT = 8
STATUS_REFRESH = 0.25
PICKER_CHROME = 7
OPTION_CHROME = 6
APP_NAME_WIDTH = 28


class ArrowMenuControl(CompletionsMenuControl):
    def _get_menu_width(self, max_width, complete_state) -> int:
        return min(max_width, super()._get_menu_width(max_width, complete_state) + 1)

    def create_content(self, width: int, height: int) -> UIContent:
        content = super().create_content(width, height)
        state = get_app().current_buffer.complete_state
        if not state:
            return content
        base = content.get_line

        def get_line(index: int):
            marker = "❯" if index == state.complete_index else " "
            return [("class:completion-menu.arrow", marker), *base(index)]

        return UIContent(
            get_line=get_line,
            cursor_position=content.cursor_position,
            line_count=content.line_count,
        )


def _menu() -> CompletionsMenu:
    menu = CompletionsMenu(max_height=MENU_HEIGHT)
    menu.content.content = ArrowMenuControl()
    return menu


def _edge(left: str, right: str) -> VSplit:
    return VSplit(
        [
            Window(width=1, height=1, char=left),
            Window(height=1, char="─"),
            Window(width=1, height=1, char=right),
        ],
        style="class:box.border",
    )


def _side() -> Window:
    return Window(width=1, char="│", style="class:box.border")


def _live_button(live: LiveSwitch | None, focus: dict) -> list[tuple[str, str]]:
    if live is None:
        return []
    enabled = live.state()
    if enabled is None:
        return []
    label = "Turn off" if enabled else "Turn on"
    if focus["live"]:
        style = "class:toggle.focus"
    else:
        style = "class:toggle.on" if enabled else "class:toggle.off"
    return [("", "  "), ("class:toggle.edge", "["), (style, label), ("class:toggle.edge", "]")]


def _status_bar(
    status: Callable[[], list[tuple[str, str]]] | None,
    live: LiveSwitch | None,
    focus: dict,
) -> VSplit:
    def fragments() -> FormattedText:
        try:
            parts = list(status()) if status is not None else []
            return FormattedText([*parts, *_live_button(live, focus), ("", " ")])
        except Exception:
            return FormattedText([])

    def hint() -> FormattedText:
        if focus["live"]:
            return FormattedText(
                [
                    ("", " "),
                    ("class:hint.key", "enter"),
                    ("class:hint", " toggle  "),
                    ("class:hint.key", "↑"),
                    ("class:hint", " back"),
                ]
            )
        parts = [("", " "), ("class:hint.key", "enter"), ("class:hint", " send")]
        if live is not None and live.state() is not None:
            parts += [("class:hint.key", "  ↓"), ("class:hint", " live indexing")]
        return FormattedText(parts)

    return VSplit(
        [
            Window(FormattedTextControl(hint), height=1, dont_extend_width=True),
            Window(
                FormattedTextControl(fragments),
                height=1,
                align=WindowAlign.RIGHT,
                style="class:status",
            ),
        ]
    )


def _input_layout(
    buffer: Buffer,
    status: Callable[[], list[tuple[str, str]]] | None = None,
    live: LiveSwitch | None = None,
    focus: dict | None = None,
) -> Layout:
    field = Window(
        BufferControl(buffer, input_processors=[BeforeInput(STYLED_PROMPT)]),
        wrap_lines=True,
        dont_extend_height=True,
    )
    filler = FloatContainer(
        Window(height=Dimension(min=MENU_HEIGHT)),
        floats=[Float(bottom=0, left=2, content=_menu())],
    )
    body = HSplit(
        [
            filler,
            _edge("╭", "╮"),
            VSplit([_side(), Window(width=1), field, Window(width=1), _side()]),
            _edge("╰", "╯"),
            _status_bar(status, live, focus if focus is not None else {"live": False}),
        ]
    )
    return Layout(body, focused_element=field)


def _picker_bindings(state: dict, count: int) -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add("up")
    @bindings.add("k")
    def _up(event) -> None:
        state["index"] = (state["index"] - 1) % count

    @bindings.add("down")
    @bindings.add("j")
    def _down(event) -> None:
        state["index"] = (state["index"] + 1) % count

    @bindings.add("escape", eager=True)
    @bindings.add("c-c")
    @bindings.add("q")
    def _cancel(event) -> None:
        event.app.exit(result=None)

    return bindings


def _box_row(fragments: list[tuple[str, str]], inner: int) -> list[tuple[str, str]]:
    border = "class:box.border"
    used = sum(get_cwidth(text) for _, text in fragments)
    return [(border, "│"), *fragments, ("", " " * max(0, inner - used)), (border, "│\n")]


def _run_picker(render: Callable[[], FormattedText], bindings: KeyBindings):
    application = Application(
        layout=Layout(
            Window(
                FormattedTextControl(render, focusable=True, show_cursor=False),
                dont_extend_height=True,
            )
        ),
        key_bindings=bindings,
        style=STYLE,
        erase_when_done=True,
    )
    return application.run()


def select_option(title: str, options: list[str]) -> int | None:
    state = {"index": 0, "top": 0}
    bindings = _picker_bindings(state, len(options))

    @bindings.add("enter")
    def _choose(event) -> None:
        event.app.exit(result=state["index"])

    def render() -> FormattedText:
        terminal = shutil.get_terminal_size((100, 24))
        widest = max(get_cwidth(title) + 4, *(get_cwidth(option) + 5 for option in options))
        inner = min(max(40, terminal.columns) - 2, widest)
        budget = max(1, terminal.lines - OPTION_CHROME)
        first = min(state["top"], state["index"])
        first = max(first, state["index"] - budget + 1)
        state["top"] = first
        last = min(len(options), first + budget)
        border = "class:box.border"

        def row(fragments: list[tuple[str, str]]) -> list[tuple[str, str]]:
            return _box_row(fragments, inner)

        top = "─" * max(0, inner - get_cwidth(title) - 3)
        fragments = [
            (border, "╭─ "),
            ("class:select.title", title),
            (border, f" {top}╮\n"),
        ]
        if first > 0:
            fragments += row([("", "    "), ("class:select.hint", f"↑ {first} more")])
        for index in range(first, last):
            current = index == state["index"]
            fragments += row(
                [
                    ("", "  "),
                    ("class:select.pointer", "❯ ") if current else ("", "  "),
                    (
                        "class:select.current" if current else "class:select.option",
                        _fit(options[index], inner - 5),
                    ),
                ]
            )
        if last < len(options):
            fragments += row([("", "    "), ("class:select.hint", f"↓ {len(options) - last} more")])
        fragments += [
            (border, f"╰{'─' * inner}╯\n"),
            ("class:select.hint", "↑/↓ choose · Enter confirm · Esc cancel"),
        ]
        return FormattedText(fragments)

    return _run_picker(render, bindings)


def _fit(text: str, width: int) -> str:
    if get_cwidth(text) <= width:
        return text
    while text and get_cwidth(text) > width - 1:
        text = text[:-1]
    return text + "…"


def select_files(title: str, items: list[tuple[str, str, str, str]]) -> list[int] | None:
    state = {"index": 0, "chosen": set(), "top": 0}
    button = len(items)
    bindings = _picker_bindings(state, button + 1)

    @bindings.add("enter")
    @bindings.add("space")
    def _choose(event) -> None:
        index = state["index"]
        if index == button:
            event.app.exit(result=sorted(state["chosen"]))
        else:
            state["chosen"] ^= {index}

    label = "Confirm"

    def render() -> FormattedText:
        terminal = shutil.get_terminal_size((100, 24))
        columns = max(40, terminal.columns)
        widest = max(
            (
                get_cwidth(text) + 10
                for name, size, path, preview in items
                for text in (f"{name}  {size}", path, preview)
            ),
            default=0,
        )
        inner = min(columns - 2, max(get_cwidth(title) + 4, widest, get_cwidth(label) + 10))
        border = "class:box.border"

        def row(fragments: list[tuple[str, str]]) -> list[tuple[str, str]]:
            return _box_row(fragments, inner)

        blocks = []
        for index, (name, size, path, preview) in enumerate(items):
            current = index == state["index"]
            style = "class:select.current" if current else "class:select.option"
            mark = ("class:select.mark", "● ") if index in state["chosen"] else (style, "○ ")
            block = [
                row(
                    [
                        ("", "  "),
                        ("class:select.pointer", "❯ ") if current else ("", "  "),
                        mark,
                        (style, _fit(name, inner - 9 - get_cwidth(size))),
                        ("class:select.size", f"  {size}" if size else ""),
                    ]
                ),
                row([("", " " * 6), ("class:select.detail", _fit(path, inner - 7))]),
            ]
            if preview:
                block.append(
                    row([("", " " * 6), ("class:select.detail", _fit(f'"{preview}"', inner - 7))])
                )
            block.append(row([]))
            blocks.append(block)

        budget = max(1, terminal.lines - PICKER_CHROME)
        first = min(state["top"], max(0, len(blocks) - 1))
        if state["index"] < button:
            first = min(first, state["index"])
            while first < state["index"] and sum(map(len, blocks[first : state["index"] + 1])) > budget:
                first += 1
        state["top"] = first
        last, used = first, 0
        while last < len(blocks) and (last == first or used + len(blocks[last]) <= budget):
            used += len(blocks[last])
            last += 1

        top = "─" * max(0, inner - get_cwidth(title) - 3)
        fragments = [(border, "╭─ "), ("class:select.title", title), (border, f" {top}╮\n")]
        if first > 0:
            fragments += row([("", "    "), ("class:select.hint", f"↑ {first} more")])
        for block in blocks[first:last]:
            for line in block:
                fragments += line
        if last < len(blocks):
            fragments += row([("", "    "), ("class:select.hint", f"↓ {len(blocks) - last} more")])
        current = state["index"] == button
        fragments += row(
            [
                ("", "  "),
                ("class:select.pointer", "❯ ") if current else ("", "  "),
                ("class:select.current" if current else "class:select.button", f"[{label}]"),
            ]
        )
        fragments += [
            (border, f"╰{'─' * inner}╯\n"),
            (
                "class:select.hint",
                f"↑/↓ move · Enter select · Enter on {label} to finish · Esc discard all",
            ),
        ]
        return FormattedText(fragments)

    return _run_picker(render, bindings)


def _command_path(context) -> list[str]:
    names = []
    while context is not None and context.parent is not None:
        names.append(context.info_name)
        context = context.parent
    return names[::-1]


def _usage_rows(rows: list[tuple[Text, str]]) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_column(no_wrap=True)
    table.add_column(style=SILVER)
    for label, description in rows:
        table.add_row(Text("  ").append_text(label), description)
    return table


def _labelled(name: str, hint: str) -> Text:
    label = Text(name, style=f"bold {GOLD}")
    if hint:
        label.append(f" {hint}", style=MUTED)
    return label


def print_usage_error(message: str, names: list[str], command: click.Command) -> None:
    console = get_console(err=True)
    path = "/" + " ".join(names)
    console.print(Text(f"Error: {message}", style="sd.error"))
    console.print()
    console.print(Text("Usage:", style="sd.title"))

    if hasattr(command, "commands"):
        console.print(Text("  ").append_text(_labelled(path, "<option> [arguments]")))
        console.print()
        console.print(Text("Available options:", style="sd.title"))
        console.print(
            _usage_rows(
                [
                    (_labelled(sub_name, _hint(sub)), _description(sub))
                    for sub_name, sub in command.commands.items()
                ]
            )
        )
        return

    options = [
        (flag, getattr(param, "help", "") or "")
        for param in command.params
        if param.param_type_name == "option"
        for flag in param.opts
        if flag.startswith("--")
    ]
    hint = " ".join(part for part in (_hint(command), "[options]" if options else "") if part)
    console.print(Text("  ").append_text(_labelled(path, hint)))
    if options:
        console.print()
        console.print(Text("Options:", style="sd.title"))
        console.print(_usage_rows([(_labelled(flag, ""), help) for flag, help in options]))


def check_group(root: click.Group, args: list[str]) -> bool:
    group = root.commands.get(args[0])
    if not hasattr(group, "commands"):
        return True
    if len(args) == 1:
        print_usage_error(f"Missing option for '/{args[0]}'", args[:1], group)
        return False
    if not args[1].startswith("-") and args[1] not in group.commands:
        print_usage_error(f"Unknown option '{args[1]}' for '/{args[0]}'", args[:1], group)
        return False
    return True


def report_usage_error(error: Exception) -> None:
    context = getattr(error, "ctx", None)
    if context is None:
        get_console(err=True).print(Text(f"Error: {error.format_message()}", style="sd.error"))
        return
    names = _command_path(context)
    param = getattr(error, "param", None)
    if type(error).__name__ == "MissingParameter" and param is not None:
        hint = HINT_NAMES.get(param.name, param.name)
        message = f"Missing argument <{hint}> for '/{' '.join(names)}'"
    else:
        message = error.format_message().rstrip(".")
    print_usage_error(message, names, context.command)


def echo_command(text: str) -> None:
    get_console().print(
        Text.assemble((PROMPT.rstrip("> "), SILVER), (">", f"bold {GOLD}"), " ", text)
    )


LOGO = (
    "    ██ ██                             ██",
    "██████    ██████ ██████ ██████ ██████ ██░░██",
    "██░░██ ██ ██░░██ ██░░░░ ██░░██ ██░░██ ██░░██",
    "██░░██ ██ ██░░░░ ██████ ██████ ██████ ████░░",
    "██░░██ ██ ██░░░░ ░░░░██ ██░░░░ ██░░░░ ██░░██",
    "██████ ██ ██░░░░ ██████ ██████ ██████ ██░░██",
)

LOGO_WIDTH = max(get_cwidth(row) for row in LOGO)
INPUT_HEIGHT = MENU_HEIGHT + 4


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"v{version('dirseek')}"
    except PackageNotFoundError:
        return ""


def _logo() -> Text:
    logo = Text()
    for index, row in enumerate(LOGO):
        if index:
            logo.append("\n")
        for char in row.ljust(LOGO_WIDTH):
            logo.append(char, style=GOLD if char == "█" else BORDER)
    return logo


def print_menu(entries: dict[str, tuple[str, bool, str, dict]]) -> None:
    console = get_console()
    table = Table.grid(padding=(0, 3))
    table.add_column(no_wrap=True)
    table.add_column(style=SILVER)
    for name, (description, _, hint, _) in entries.items():
        label = Text(f"/{name}", style=f"bold {GOLD}")
        if hint:
            label.append(f" {hint}", style=MUTED)
        table.add_row(label, description)

    if console.width < LOGO_WIDTH + 2:
        header = Text("dirseek", style=f"bold {GOLD}")
    else:
        header = Text.assemble(_logo(), "\n", (_version().rjust(LOGO_WIDTH), MUTED))
    block = Group(Align.center(header), Text(), Align.center(table))

    if not console.is_terminal:
        console.print(block)
        console.print()
        return
    height = len(console.render_lines(block, pad=False))
    space = max(0, console.height - INPUT_HEIGHT - height)
    console.print("\n" * (space // 2), end="")
    console.print(block)
    console.print("\n" * (space - space // 2), end="")


def clear_screen() -> None:
    sys.stdout.write("\x1b[2J\x1b[3J\x1b[H")
    sys.stdout.flush()


LOADING_TEXT = "Loading dirseek"

TYPING_DELAYS = [0.07, 0.06, 0.08, 0.05, 0.07, 0.06, 0.1, 0.08, 0.06, 0.09, 0.07, 0.05, 0.08, 0.06, 0.07]

SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

SPINNER_INTERVAL = 0.08

DOT_PERIOD = 0.4

SPINNER_STYLE = "\x1b[32m"


def _loading_line(typed: int, spin: int, dots: int = 0) -> str:
    frame = SPINNER_FRAMES[spin % len(SPINNER_FRAMES)]
    text = LOADING_TEXT[:typed] + "." * dots
    return f"\r{SPINNER_STYLE}{frame}\x1b[0m {text}\x1b[K"


class Banner:
    def __init__(self) -> None:
        self._pid: int | None = None
        self._pipe: int | None = None

    @staticmethod
    def _draw(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    @staticmethod
    def _run(stop_fd: int) -> None:
        started = time.monotonic()
        typed_at = []
        moment = 0.0
        for delay in TYPING_DELAYS[: len(LOADING_TEXT)]:
            moment += delay
            typed_at.append(moment)
        while True:
            elapsed = time.monotonic() - started
            typed = sum(1 for moment in typed_at if moment <= elapsed)
            dots = 0
            if typed == len(LOADING_TEXT):
                dots = int((elapsed - typed_at[-1]) / DOT_PERIOD) % 4
            Banner._draw(_loading_line(typed, int(elapsed / SPINNER_INTERVAL), dots))
            if select.select([stop_fd], [], [], SPINNER_INTERVAL / 2)[0]:
                return

    def start(self) -> "Banner":
        if not sys.stdout.isatty():
            return self
        self._draw("\n\x1b[?25l")
        sys.stderr.flush()
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(write_fd)
            try:
                self._run(read_fd)
            finally:
                os._exit(0)
        os.close(read_fd)
        self._pid, self._pipe = pid, write_fd
        return self

    def stop(self) -> None:
        if self._pid is None:
            return
        os.close(self._pipe)
        os.waitpid(self._pid, 0)
        self._pid = self._pipe = None
        self._draw("\r\x1b[K\x1b[?25h")
