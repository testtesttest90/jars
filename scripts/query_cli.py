"""Interactive CLI for querying the knowledge base.

Usage:
    python scripts/query_cli.py [--api-url http://localhost:8100]
"""

import argparse
import os
import sys

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

load_dotenv()

console = Console()


def show_response(data: dict) -> None:
    console.print(Panel(data["answer"], title="Answer", border_style="green"))

    table = Table(title="Sources", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Document")
    table.add_column("Chunk", justify="right")
    table.add_column("Relevance", justify="right")
    table.add_column("Excerpt", overflow="ellipsis", max_width=60)
    for i, s in enumerate(data["sources"], 1):
        table.add_row(
            str(i),
            s["object_name"],
            str(s["chunk_index"]),
            f"{s['relevance_score']:.3f}",
            s["excerpt"].replace("\n", " "),
        )
    console.print(table)
    console.print(
        f"[dim]model={data['model']}  response_time={data['elapsed_ms']}ms[/dim]\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive RAG query CLI")
    parser.add_argument(
        "--api-url",
        default=os.getenv("RAG_API_URL", "http://localhost:8100"),
        help="rag-api base URL",
    )
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    api = args.api_url.rstrip("/")

    try:
        health = httpx.get(f"{api}/health", timeout=10).json()
    except httpx.HTTPError as exc:
        console.print(f"[red]Cannot reach rag-api at {api}: {exc}[/red]")
        return 1

    console.print(Panel.fit(
        f"jars: connected to {api}\n"
        f"status={health['status']}  ollama={'up' if health['ollama'] else 'DOWN'}\n"
        "Type a question, or 'quit'/'exit' to leave.",
        border_style="cyan",
    ))
    if not health["ollama"]:
        console.print("[yellow]Warning: Ollama is unreachable, answers will be "
                      "placeholders. Run 'ollama serve' on the host.[/yellow]\n")

    while True:
        try:
            question = Prompt.ask("[bold cyan]?[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break
        payload = {"question": question}
        if args.top_k:
            payload["top_k"] = args.top_k
        with console.status("Retrieving and generating..."):
            try:
                resp = httpx.post(f"{api}/query", json=payload, timeout=180)
            except httpx.HTTPError as exc:
                console.print(f"[red]Request failed: {exc}[/red]")
                continue
        if resp.status_code != 200:
            console.print(f"[red]{resp.status_code}: {resp.text}[/red]")
            continue
        show_response(resp.json())

    console.print("bye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
