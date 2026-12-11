import threading


def type_keys(pipe, read, steps, delay: float = 0.3) -> str:
    pending = iter([*steps, "\x03"])
    done = threading.Event()

    def send_next() -> None:
        step = next(pending, None)
        if step is not None and not done.is_set():
            pipe.send_text(step)
            timer = threading.Timer(delay, send_next)
            timer.daemon = True
            timer.start()

    send_next()
    try:
        return read()
    finally:
        done.set()


def picker_screen(monkeypatch, size: tuple[int, int], keys: str, show):
    import os

    from prompt_toolkit.application import Application, create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from dirseek import shell

    monkeypatch.setattr(shell.shutil, "get_terminal_size", lambda fallback: os.terminal_size(size))
    screens = []
    original = Application.run

    def run(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        screens.append("".join(text for _, text in self.layout.container.content.text()))
        return result

    monkeypatch.setattr(Application, "run", run)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        result = show()
    return screens[-1], result
