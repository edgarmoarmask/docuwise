"""
DocuWise CLI — Interactive document Q&A interface
"""

import os
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.markdown import Markdown
from rich import print as rprint
from agent import DocumentStore, build_agent

console = Console()


BANNER = """
[bold cyan]╔══════════════════════════════════════╗[/bold cyan]
[bold cyan]║         DocuWise  🔍                 ║[/bold cyan]
[bold cyan]║   LangChain Document Intelligence   ║[/bold cyan]
[bold cyan]╚══════════════════════════════════════╝[/bold cyan]
"""

SAMPLE_DOCS = {
    "tech": """
    Quantum Computing Breakthrough Report 2024
    
    Key Findings:
    - IBM unveiled a 1000-qubit processor called Condor in December 2023
    - Google achieved quantum supremacy milestone, performing calculations 
      47 years faster than classical supercomputers
    - Error correction improved by 40% using surface code techniques
    - Quantum advantage demonstrated in optimization problems for logistics
    
    Market Impact:
    - Global quantum computing market expected to reach $450 billion by 2030
    - 35 Fortune 500 companies now have active quantum computing programs
    - Investment in quantum startups hit $2.1 billion in 2024
    
    Technical Challenges:
    - Decoherence remains the primary obstacle at ~100 microsecond coherence times
    - Operating temperature requirements: 15 millikelvin, near absolute zero
    - Qubit connectivity limited to nearest-neighbor interactions
    
    Applications in Progress:
    - Drug discovery: Pfizer and Merck running quantum chemistry simulations
    - Financial modeling: Goldman Sachs using quantum for portfolio optimization  
    - Cryptography: NIST finalizing post-quantum encryption standards
    """,

    "climate": """
    Climate Change Impact Assessment 2024
    
    Global Temperature Data:
    - 2024 was the hottest year on record at 1.52°C above pre-industrial levels
    - Arctic sea ice reached its lowest summer extent: 3.9 million km²
    - Ocean temperatures hit record highs for 14 consecutive months
    
    Economic Impact:
    - Climate-related disasters cost $380 billion globally in 2024
    - Agricultural losses due to extreme weather: $95 billion
    - Insurance industry facing $62 billion in climate-related claims
    
    Renewable Energy Progress:
    - Solar capacity added: 400 GW globally (up 60% from 2023)
    - Wind power now generates 12% of global electricity
    - EV sales reached 18 million units, 22% of all new car sales
    - Battery storage costs fell to $89/kWh (down from $140 in 2022)
    
    Policy Developments:
    - 140 countries updated their Nationally Determined Contributions
    - EU Carbon Border Adjustment Mechanism fully implemented
    - US Inflation Reduction Act deployed $200 billion in clean energy subsidies
    
    Biodiversity:
    - 28% of species assessed face extinction risk
    - Coral reef bleaching affected 77% of reefs globally
    - Deforestation declined 15% year-over-year in Amazon basin
    """,
}


def show_help():
    table = Table(title="Available Commands", border_style="cyan")
    table.add_column("Command", style="bold yellow")
    table.add_column("Description")
    table.add_row("/load <file>", "Load a PDF or TXT file")
    table.add_row("/sample tech", "Load sample quantum computing document")
    table.add_row("/sample climate", "Load sample climate report")
    table.add_row("/tools", "Show available agent tools")
    table.add_row("/clear", "Clear conversation history")
    table.add_row("/quit", "Exit DocuWise")
    console.print(table)


def run_cli():
    console.print(BANNER)
    console.print(
        "[dim]An AI agent that reads, understands, and answers questions about your documents.[/dim]\n"
    )
    show_help()
    console.print()

    doc_store = DocumentStore(persist_dir="./data/chroma_db")
    agent_executor = None
    docs_loaded = []

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()

            if not user_input:
                continue

            # ── Commands ──────────────────────────────────────────────────────

            if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
                console.print("[yellow]Goodbye! 👋[/yellow]")
                break

            elif user_input.lower() == "/help":
                show_help()

            elif user_input.lower().startswith("/sample "):
                key = user_input.split(" ", 1)[1].strip().lower()
                if key not in SAMPLE_DOCS:
                    console.print(f"[red]Unknown sample: {key}. Try 'tech' or 'climate'[/red]")
                    continue

                with console.status(f"[cyan]Ingesting sample '{key}' document..."):
                    count = doc_store.ingest_text(SAMPLE_DOCS[key], source_name=f"{key}_report.txt")
                    docs_loaded.append(f"{key}_report.txt")
                    agent_executor = build_agent(doc_store)

                console.print(
                    Panel(
                        f"✅ Loaded [bold]{key}[/bold] sample document — {count} chunks indexed.\n"
                        f"Now ask anything about it!",
                        border_style="green",
                    )
                )

            elif user_input.lower().startswith("/load "):
                file_path = user_input.split(" ", 1)[1].strip()
                if not Path(file_path).exists():
                    console.print(f"[red]File not found: {file_path}[/red]")
                    continue

                with console.status("[cyan]Ingesting document..."):
                    count = doc_store.ingest(file_path)
                    docs_loaded.append(Path(file_path).name)
                    agent_executor = build_agent(doc_store)

                console.print(
                    Panel(
                        f"✅ Loaded [bold]{Path(file_path).name}[/bold] — {count} chunks indexed.",
                        border_style="green",
                    )
                )

            elif user_input.lower() == "/tools":
                table = Table(title="Agent Tools", border_style="cyan")
                table.add_column("Tool", style="bold yellow")
                table.add_column("Purpose")
                table.add_row("SearchDocuments", "Targeted Q&A against document content")
                table.add_row("SummarizeDocuments", "High-level summaries of topics")
                table.add_row("ExtractKeyFacts", "Numbers, dates, entities extraction")
                console.print(table)

            elif user_input.lower() == "/clear":
                if agent_executor:
                    agent_executor.memory.clear()
                console.print("[yellow]Conversation history cleared.[/yellow]")

            # ── Agent Query ───────────────────────────────────────────────────

            else:
                if not agent_executor:
                    console.print(
                        "[yellow]⚠️  No documents loaded yet. "
                        "Use [bold]/sample tech[/bold] or [bold]/load <file>[/bold] first.[/yellow]"
                    )
                    continue

                if not os.environ.get("ANTHROPIC_API_KEY"):
                    console.print("[red]❌ ANTHROPIC_API_KEY not set in environment.[/red]")
                    continue

                with console.status("[cyan]DocuWise is thinking..."):
                    response = agent_executor.invoke({"input": user_input})

                answer = response.get("output", "No response generated.")
                console.print(
                    Panel(
                        Markdown(answer),
                        title="[bold cyan]DocuWise[/bold cyan]",
                        border_style="cyan",
                        padding=(1, 2),
                    )
                )

        except KeyboardInterrupt:
            console.print("\n[yellow]Use /quit to exit.[/yellow]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    run_cli()
