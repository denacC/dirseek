import typer

app = typer.Typer(
    add_completion=False,
)

source_app = typer.Typer(
    help="Manage folders with documents.",
    no_args_is_help=True,
)

app.add_typer(source_app, name="source")

folder_app = typer.Typer(
    help="Folders with saved search results.",
    no_args_is_help=True,
)

app.add_typer(folder_app, name="folder")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        from dirseek.cli import common, interactive

        interactive.run(common.load_settings())
