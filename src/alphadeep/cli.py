"""Rich CLI for AlphaDeep (`alphadeep`), powered by MCP and multipart uploads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .auth import (
    clear_credentials,
    get_credentials_path,
    load_saved_credentials,
    resolve_credentials,
    save_credentials,
)
from .client import AlphaDeepClient
from .exceptions import AlphaDeepError

app = typer.Typer(name="alphadeep")
auth_app = typer.Typer(help="Manage AlphaDeep API token credentials", no_args_is_help=True)
sessions_app = typer.Typer(help="Create and inspect AlphaDeep workspace sessions", no_args_is_help=True)
data_app = typer.Typer(help="Import, upload, audit, split, and export datasets", no_args_is_help=True)
jobs_app = typer.Typer(help="Inspect and wait on asynchronous TPU/GPU jobs", no_args_is_help=True)
mcp_app = typer.Typer(help="Direct access to raw AlphaDeep MCP tools and resources", no_args_is_help=True)

app.add_typer(auth_app, name="auth")
app.add_typer(sessions_app, name="sessions")
app.add_typer(data_app, name="data")
app.add_typer(jobs_app, name="jobs")
app.add_typer(mcp_app, name="mcp")

console = Console()
err_console = Console(stderr=True)

ALPHADEEP_BANNER = r"""[bold white]       ⣠⣴⣿⣿⣿⣶⡄ ⣰⣾⣿⣿⣶⣄       [/bold white]
[bold white]    ⣴⣾⣿⣿⣿⣿⣿⣿⣿⣷ ⣿⣿⣿⣿⣿⣿⣿⣷⣦    [/bold white]
[bold white]   ⣸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿ ⣿⣿⣿⣿⣿⣿⣿⣿⣿⡇     ___    __      __          ____                  [/bold white]
[bold white] ⢠⣾⣿⣿⣿⣿⣿⣿⣿⠿⠛⠛⠻⢷⣿⣿⣿⡿⠻⣿⣿⣿⣿⣿⣷⡄    /   |  / /___  / /_  ____ _/ __ \___  ___  ____   [/bold white]
[bold white] ⢻⣿⣿⣿⣿⣿⣿⠋⢀⣴⣾⣿⣶⣄⠈⢻⡟ ⣰⣿⣿⣿⣿⣿⣿⡟   / /| | / / __ \/ __ \/ __ `/ / / / _ \/ _ \/ __ \  [/bold white]
[bold white]⣰⣿⣿⣿⣿⣿⣿⡇ ⣿⣿⣿⣿⣿⣿⣧  ⣼⣿⣿⣿⣿⣿⣿⡿⢡⣄ / ___ |/ / /_/ / / / / /_/ / /_/ /  __/  __/ /_/ /  [/bold white]
[bold white]⣿⣿⣿⣿⣿⣿⣿⣇ ⢿⣿⣿⣿⣿⠟⠁⣠ ⠹⣿⣿⣿⣿⡿⢋⣴⣿⣿ /_/  |_/_/ .___/_/ /_/\__,_/_____/\___/\___/ .___/   [/bold white]
[bold white]⠘⢿⣿⣿⣿⣿⣿⣿⣦⣄⣉⣉⣉⣁⣤⣾⣿⣷⣄⣈⣙⣋⣩⣴⣿⣿⡿⠃        /_/                               /_/        [/bold white]
[bold white]  ⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠛⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃ [/bold white]
[bold white]  ⠈⠻⢿⣿⣿⣿⣿⣿⣿⣿⣿⡇ ⣿⣿⣿⣿⣿⣿⣿⣿⣿⠿⠋  [/bold white]
[bold white]      ⠙⠿⣿⣿⣿⡿⠟⠁ ⠙⠿⣿⣿⣿⡿⠛⠁     [/bold white]"""


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        console.print(ALPHADEEP_BANNER)
        console.print()
        typer.echo(ctx.get_help())
        raise typer.Exit()


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _client(api_key: str | None = None, base_url: str | None = None) -> AlphaDeepClient:
    try:
        return AlphaDeepClient(api_key=api_key, base_url=base_url)
    except AlphaDeepError as exc:
        err_console.print(f"[red]Error:[/red] {exc.message}")
        raise typer.Exit(code=1) from exc


def _wait_with_spinner(session: Any, job_id: str, label: str, timeout: int = 600) -> dict[str, Any]:
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task_id = progress.add_task(f"{label} ({job_id[:8]})", total=100)

        def on_prog(job: dict[str, Any]) -> None:
            pct = job.get("progress")
            if isinstance(pct, (int, float)):
                progress.update(task_id, completed=min(100, max(0, int(pct))))

        return session.wait_for_job(job_id, timeout=timeout, on_progress=on_prog)


def _parse_kv_args(pairs: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in pairs:
        if "=" not in item:
            raise typer.BadParameter(f"Expected key=value, got {item!r}")
        key, raw_val = item.split("=", 1)
        try:
            parsed[key] = json.loads(raw_val)
        except ValueError:
            parsed[key] = raw_val
    return parsed


# --- Auth Commands ---

@auth_app.command("token")
def auth_token(
    token: str = typer.Argument(..., help="AlphaDeep API token (e.g. ad_...)"),
    base_url: str | None = typer.Option(None, "--base-url", help="Override AlphaDeep server URL"),
) -> None:
    """Save an AlphaDeep API token to the OS user config directory."""
    try:
        path = save_credentials(token, base_url=base_url)
    except AlphaDeepError as exc:
        err_console.print(f"[red]Error:[/red] {exc.message}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Saved API token[/green] to [bold]{path}[/bold]")


@auth_app.command("status")
def auth_status(as_json: bool = typer.Option(False, "--json", help="Print JSON output")) -> None:
    """Show active AlphaDeep credentials and config path."""
    cfg_path = str(get_credentials_path())
    try:
        creds = resolve_credentials()
        masked = f"{creds.api_key[:7]}...{creds.api_key[-4:]}" if len(creds.api_key) > 12 else "***"
        payload = {"configured": True, "source": creds.source, "base_url": creds.base_url, "token": masked, "config_path": cfg_path}
    except AlphaDeepError:
        saved = load_saved_credentials()
        payload = {"configured": False, "source": None, "base_url": saved.get("base_url"), "token": None, "config_path": cfg_path}

    if as_json:
        _emit_json(payload)
        return
    if payload["configured"]:
        console.print(f"[green]Authenticated[/green] via [bold]{payload['source']}[/bold] ({payload['token']}) -> {payload['base_url']}")
    else:
        console.print(f"[yellow]Not configured.[/yellow] Run [bold]alphadeep auth token ad_...[/bold] (config: {cfg_path})")


@auth_app.command("clear")
def auth_clear() -> None:
    """Remove saved credentials from disk."""
    removed = clear_credentials()
    if removed:
        console.print("[green]Removed saved AlphaDeep credentials.[/green]")
    else:
        console.print("[dim]No saved credentials file found.[/dim]")


# --- Sessions Commands ---

@sessions_app.command("list")
def sessions_list(
    limit: int = typer.Option(20, "--limit", "-n"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List AlphaDeep sessions owned by your account."""
    with _client() as client:
        rows = client.list_sessions(limit=limit)
    if as_json:
        _emit_json(rows)
        return
    table = Table(title="AlphaDeep Sessions")
    table.add_column("ID", style="cyan")
    table.add_column("Title")
    table.add_column("Modality")
    table.add_column("Web URL", style="dim")
    for r in rows:
        table.add_row(str(r.get("session_id", "")), str(r.get("title", "")), str(r.get("modality") or "-"), str(r.get("web_url", "")))
    console.print(table)


@sessions_app.command("create")
def sessions_create(
    title: str | None = typer.Option(None, "--title", "-t"),
    modality: str | None = typer.Option(None, "--modality", "-m", help="vision | text"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Create a new AlphaDeep workspace session."""
    with _client() as client, client.create_session(title=title, modality=modality) as s:
        payload = {"session_id": s.id, "title": s.title, "modality": s.modality, "web_url": s.web_url}
    if as_json:
        _emit_json(payload)
        return
    console.print(f"[green]Created session[/green] [bold cyan]{payload['session_id']}[/bold cyan] -> {payload['web_url']}")


@sessions_app.command("files")
def sessions_files(
    session_id: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List files stored in a session."""
    with _client() as client, client.session(session_id) as s:
        res = s.list_files()
    _emit_json(res) if as_json else console.print_json(data=res)


# --- Data Commands ---

@data_app.command("search-hf")
def data_search_hf(
    query: str = typer.Argument(...),
    modality: str = typer.Option("image", "--modality", "-m"),
    limit: int = typer.Option(10, "--limit", "-n"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Search Hugging Face datasets."""
    with _client() as client:
        res = client.search_huggingface(query, modality=modality, limit=limit)
    _emit_json(res) if as_json else console.print_json(data=res)


@data_app.command("import-hf")
def data_import_hf(
    session_id: str = typer.Argument(...),
    dataset_id: str = typer.Argument(...),
    limit: int = typer.Option(100, "--limit", "-n"),
    split: str | None = typer.Option(None, "--split"),
    task_type: str | None = typer.Option(None, "--task"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Import images or text rows from a Hugging Face dataset."""
    with _client() as client, client.session(session_id) as s:
        res = s.import_hf(dataset_id, limit=limit, split=split, task_type=task_type)
    _emit_json(res) if as_json else console.print_json(data=res)


@data_app.command("upload")
def data_upload(
    session_id: str = typer.Argument(...),
    paths: list[Path] = typer.Argument(..., help="Files or directories to upload"),
    batch_size: int = typer.Option(10, "--batch-size"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Upload local files or directories via multipart API."""
    with _client() as client, client.session(session_id) as s:
        res = s.upload(paths, batch_size=batch_size)
    if as_json:
        _emit_json(res)
        return
    console.print(f"[green]Uploaded {res['uploaded']} file(s)[/green] to session [cyan]{session_id}[/cyan]")


@data_app.command("audit")
def data_audit(
    session_id: str = typer.Argument(...),
    task_type: str | None = typer.Option(None, "--task"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Audit dataset balance and annotations."""
    with _client() as client, client.session(session_id) as s:
        res = s.audit(task_type=task_type)
    _emit_json(res) if as_json else console.print_json(data=res)


@data_app.command("holdout")
def data_holdout(
    session_id: str = typer.Argument(...),
    ratio: float = typer.Option(0.2, "--ratio"),
    seed: int = typer.Option(42, "--seed"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Configure a deterministic holdout split."""
    with _client() as client, client.session(session_id) as s:
        res = s.holdout(method="random", ratio=ratio, seed=seed)
    _emit_json(res) if as_json else console.print_json(data=res)


@data_app.command("export")
def data_export(
    session_id: str = typer.Argument(...),
    format: str = typer.Option("alphadeep-label", "--format"),
    task_type: str | None = typer.Option(None, "--task"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Export dataset archive and print download URL."""
    with _client() as client, client.session(session_id) as s:
        res = s.export(format=format, task_type=task_type)
    _emit_json(res) if as_json else console.print_json(data=res)


# --- Train, Eval, Infer, Predict, Deploy ---

@app.command("train")
def train_cmd(
    session_id: str = typer.Argument(...),
    lora: str = typer.Option(..., "--lora", help="Unique LoRA adapter name"),
    task: str = typer.Option(..., "--task", help="object-detection | classification | ocr | captioning | segmentation | text-sft"),
    epochs: int | None = typer.Option(None, "--epochs"),
    lr: float | None = typer.Option(None, "--lr"),
    wait: bool = typer.Option(False, "--wait", help="Wait for training completion"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Launch a custom LoRA fine-tuning run."""
    with _client() as client, client.session(session_id) as s:
        res = s.finetune(lora_name=lora, task_type=task, epochs=epochs, lr=lr, wait=False)
        if wait and isinstance(res, dict) and res.get("job_id"):
            res = _wait_with_spinner(s, res["job_id"], f"Fine-tuning {lora}", timeout=900)
    _emit_json(res) if as_json else console.print_json(data=res)


@app.command("eval")
def eval_cmd(
    session_id: str = typer.Argument(...),
    task: str = typer.Option(..., "--task"),
    lora: str = typer.Option("zero_adapter", "--lora"),
    target_set: str = typer.Option("holdout", "--target-set"),
    wait: bool = typer.Option(False, "--wait"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate a LoRA adapter or zero_adapter on holdout/train data."""
    with _client() as client, client.session(session_id) as s:
        res = s.evaluate(lora_name=lora, task_type=task, target_set=target_set, wait=False)
        if wait and isinstance(res, dict) and res.get("job_id"):
            res = _wait_with_spinner(s, res["job_id"], f"Evaluating {lora}", timeout=600)
    _emit_json(res) if as_json else console.print_json(data=res)


@app.command("infer")
def infer_cmd(
    session_id: str = typer.Argument(...),
    task: str = typer.Option(..., "--task", help="detect | classify | ocr | caption | segment"),
    lora: str = typer.Option("zero_adapter", "--lora"),
    classes: list[str] = typer.Option([], "--classes", "-c"),
    target_set: str = typer.Option("all", "--target-set"),
    wait: bool = typer.Option(False, "--wait"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run batch vision inference across session images."""
    with _client() as client, client.session(session_id) as s:
        if task == "detect":
            res = s.detect(classes, lora_name=lora, target_set=target_set)
        elif task == "classify":
            res = s.classify(classes, lora_name=lora, target_set=target_set)
        elif task == "segment":
            res = s.segment(classes, lora_name=lora, target_set=target_set)
        elif task == "ocr":
            res = s.ocr(lora_name=lora, target_set=target_set)
        elif task == "caption":
            res = s.caption(lora_name=lora, target_set=target_set)
        else:
            raise typer.BadParameter(f"Unknown task {task!r}")

        if wait and isinstance(res, dict) and res.get("job_id"):
            res = _wait_with_spinner(s, res["job_id"], f"Running {task}", timeout=300)
    _emit_json(res) if as_json else console.print_json(data=res)


@app.command("predict")
def predict_cmd(
    session_id: str = typer.Argument(...),
    lora: str = typer.Option("zero_adapter", "--lora"),
    image: Path | None = typer.Option(None, "--image", "-i", help="Local image file path"),
    prompt: str | None = typer.Option(None, "--prompt", "-p", help="Text prompt (for text-sft)"),
    task: str | None = typer.Option(None, "--task"),
    classes: list[str] = typer.Option([], "--classes", "-c"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run real-time single-item prediction (consumes 1 credit)."""
    input_data: Path | str | None = image if image is not None else prompt
    with _client() as client, client.session(session_id) as s:
        res = s.predict(input_data, lora_name=lora, task_type=task, classes=classes or None)
    _emit_json(res) if as_json else console.print_json(data=res)


@app.command("deploy")
def deploy_cmd(
    session_id: str = typer.Argument(...),
    lora: str = typer.Option(..., "--lora"),
    task: str = typer.Option(..., "--task"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Deploy a LoRA adapter as a serving endpoint."""
    with _client() as client, client.session(session_id) as s:
        res = s.deploy(lora_name=lora, task_type=task)
    _emit_json(res) if as_json else console.print_json(data=res)


# --- Jobs Commands ---

@jobs_app.command("status")
def jobs_status(
    session_id: str = typer.Argument(...),
    job_id: str = typer.Argument(...),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Fetch current status and metrics for a background job."""
    with _client() as client, client.session(session_id) as s:
        res = s.get_job_status(job_id)
    _emit_json(res) if as_json else console.print_json(data=res)


@jobs_app.command("wait")
def jobs_wait(
    session_id: str = typer.Argument(...),
    job_id: str = typer.Argument(...),
    timeout: int = typer.Option(600, "--timeout"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Wait for a background job to finish with a live progress bar."""
    with _client() as client, client.session(session_id) as s:
        res = _wait_with_spinner(s, job_id, "Waiting for job", timeout=timeout)
    _emit_json(res) if as_json else console.print_json(data=res)


# --- Raw MCP Pass-through ---

@mcp_app.command("tools")
def mcp_tools(as_json: bool = typer.Option(False, "--json")) -> None:
    """List all tools dynamically exposed by the AlphaDeep MCP server."""
    with _client() as client:
        tools = client.list_tools()
    if as_json:
        _emit_json(tools)
        return
    table = Table(title=f"AlphaDeep MCP Tools ({len(tools)})")
    table.add_column("Tool Name", style="cyan")
    table.add_column("Description")
    for t in tools:
        desc = str(t.get("description", "")).splitlines()[0][:80]
        table.add_row(str(t.get("name", "")), desc)
    console.print(table)


@mcp_app.command("call")
def mcp_call(
    tool_name: str = typer.Argument(...),
    arg: list[str] = typer.Option([], "--arg", "-a", help="Key=value argument (repeatable)"),
    json_args: str | None = typer.Option(None, "--json-args", help="Raw JSON object of tool arguments"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Call any AlphaDeep MCP tool directly by name."""
    payload: dict[str, Any] = {}
    if json_args:
        loaded = json.loads(json_args)
        if not isinstance(loaded, dict):
            raise typer.BadParameter("--json-args must decode to a JSON object")
        payload.update(loaded)
    if arg:
        payload.update(_parse_kv_args(arg))

    with _client() as client:
        res = client.call_tool(tool_name, **payload)
    _emit_json(res) if as_json else console.print_json(data=res)
