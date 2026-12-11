from dirseek.cli import folders, locate, search, sources, status
from dirseek.cli.app import app

COMMAND_ORDER = ["init", "index", "scan", "search", "locate", "status"]

app.registered_commands.sort(key=lambda command: COMMAND_ORDER.index(command.callback.__name__))

__all__ = ["app", "folders", "locate", "search", "sources", "status"]
