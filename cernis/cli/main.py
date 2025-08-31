"""CLI entry point for cernis-insights."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="cernis",
    help="Privacy-preserving pattern extraction from unstructured data at scale.",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    source: Path = typer.Argument(
        ...,
        help="Path to input file (JSON, JSONL, or CSV)",
        exists=True,
        readable=True,
    ),
    output: Path = typer.Option(
        "./output",
        "--output", "-o",
        help="Output directory for results",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to YAML config file",
    ),
    n_clusters: int = typer.Option(
        50,
        "--clusters", "-n",
        help="Number of clusters (for k-means)",
    ),
    min_cluster_size: int = typer.Option(
        10,
        "--min-size",
        help="Minimum cluster size threshold",
    ),
    model: str = typer.Option(
        "gpt-4o-mini",
        "--model", "-m",
        help="LLM model for summarization",
    ),
    embedder: str = typer.Option(
        "text-embedding-3-small",
        "--embedder", "-e",
        help="Embedding model",
    ),
    algorithm: str = typer.Option(
        "kmeans",
        "--algorithm", "-a",
        help="Clustering algorithm (kmeans or hdbscan)",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable caching",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume from checkpoint if available",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet", "-q",
        help="Suppress progress output",
    ),
):
    """
    Run the cernis pipeline on input data.

    Examples:
        cernis run ./data/conversations.jsonl
        cernis run ./data/logs.json --clusters 100 --output ./results
        cernis run ./data/tickets.csv --config cernis.yaml
    """
    from cernis.core.config import PipelineConfig
    from cernis.core.pipeline import Pipeline

    # Build config
    if config:
        pipeline_config = PipelineConfig.from_yaml(config)
    else:
        pipeline_config = PipelineConfig()

    # Auto-detect provider from model name
    if model.startswith("claude"):
        pipeline_config.summarizer.provider = "anthropic"
    elif model.startswith("gpt") or model.startswith("o1") or model.startswith("o3"):
        pipeline_config.summarizer.provider = "openai"

    # Apply CLI overrides
    pipeline_config.summarizer.model = model
    pipeline_config.embedder.model = embedder
    pipeline_config.clusterer.algorithm = algorithm
    pipeline_config.clusterer.n_clusters = n_clusters
    pipeline_config.privacy.min_cluster_size = min_cluster_size
    pipeline_config.cache.enabled = not no_cache

    # Create output directory
    output.mkdir(parents=True, exist_ok=True)

    # Create and run pipeline
    pipeline = Pipeline(config=pipeline_config, verbose=not quiet)

    try:
        result = asyncio.run(pipeline.run(source, resume=resume))

        # Export results
        output_file = output / "clusters.json"
        result.export(str(output_file))

        if not quiet:
            console.print(f"\n[green]Results saved to {output_file}[/green]")
            console.print("\n[bold]Top Clusters:[/bold]")
            result.print_hierarchy(max_depth=2)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def viz(
    data: Path = typer.Argument(
        ...,
        help="Path to clusters.json output file",
        exists=True,
        readable=True,
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output HTML file (if not specified, opens in browser)",
    ),
    chart: str = typer.Option(
        "bubble",
        "--chart", "-c",
        help="Chart type: bubble, clio, hierarchy, dashboard, bar, treemap, pie, sunburst",
    ),
    title: Optional[str] = typer.Option(
        None,
        "--title", "-t",
        help="Chart title",
    ),
    n: int = typer.Option(
        10,
        "--num", "-n",
        help="Number of clusters to display",
    ),
):
    """
    Visualize cluster results with interactive charts.

    Examples:
        cernis viz ./output/clusters.json
        cernis viz ./output/clusters.json --chart bubble -n 10
        cernis viz ./output/clusters.json --chart clio --title "Support Analysis"
        cernis viz ./output/clusters.json -o report.html
    """
    from cernis.viz.plots import ClusterVisualizer

    try:
        visualizer = ClusterVisualizer(data_path=data)

        if chart == "bubble" or chart == "bubble_grid":
            fig = visualizer.bubble_grid(
                n=n,
                title=title or "Top Use Cases",
                show=output is None,
            )
        elif chart == "clio" or chart == "clio_report":
            fig = visualizer.clio_report(
                n_bubbles=n,
                title=title or "Cluster Analysis Report",
                show=output is None,
            )
        elif chart == "hierarchy" or chart == "cards":
            # For hierarchy, use the HTML export for best results
            if output:
                visualizer.to_hierarchy_html(
                    output,
                    n_groups=min(n, 5),
                    title=title or "Hierarchical Clusters",
                )
                console.print(f"[green]Hierarchy HTML saved to {output}[/green]")
                return
            else:
                fig = visualizer.hierarchy_cards(
                    n_groups=min(n, 5),
                    title=title or "Hierarchical Clusters",
                    show=True,
                )
                return
        elif chart == "dashboard":
            fig = visualizer.dashboard(show=output is None)
        elif chart == "bar":
            fig = visualizer.bar_chart(n=n, title=title or "Top Clusters", show=output is None)
        elif chart == "treemap":
            fig = visualizer.treemap(title=title or "Cluster Distribution", show=output is None)
        elif chart == "pie":
            fig = visualizer.pie_chart(n=n, title=title or "Cluster Distribution", show=output is None)
        elif chart == "sunburst":
            fig = visualizer.sunburst(title=title or "Cluster Hierarchy", show=output is None)
        else:
            console.print(f"[red]Unknown chart type: {chart}[/red]")
            console.print("Available: bubble, clio, dashboard, bar, treemap, pie, sunburst")
            raise typer.Exit(1)

        if output:
            fig.write_html(str(output))
            console.print(f"[green]Chart saved to {output}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def export(
    data: Path = typer.Argument(
        ...,
        help="Path to clusters.json file",
        exists=True,
    ),
    output: Path = typer.Option(
        "report.html",
        "--output", "-o",
        help="Output file path",
    ),
    format: str = typer.Option(
        "html",
        "--format", "-f",
        help="Export format (html, csv, markdown)",
    ),
):
    """
    Export cluster results to different formats.

    Example:
        cernis export ./output/clusters.json --format html -o report.html
    """
    import json

    with open(data) as f:
        cluster_data = json.load(f)

    if format == "html":
        from cernis.viz.plots import ClusterVisualizer
        viz = ClusterVisualizer(data_path=data)
        viz.to_html(output)
        console.print(f"[green]HTML report saved to {output}[/green]")

    elif format == "csv":
        csv_content = _generate_csv(cluster_data)
        output.write_text(csv_content)
        console.print(f"[green]CSV saved to {output}[/green]")

    elif format == "markdown":
        md = _generate_markdown(cluster_data)
        output.write_text(md)
        console.print(f"[green]Markdown saved to {output}[/green]")

    else:
        console.print(f"[red]Unknown format: {format}[/red]")
        raise typer.Exit(1)


@app.command()
def info(
    data: Path = typer.Argument(
        ...,
        help="Path to clusters.json file",
        exists=True,
    ),
):
    """
    Show summary information about cluster results.

    Example:
        cernis info ./output/clusters.json
    """
    import json

    with open(data) as f:
        cluster_data = json.load(f)

    table = Table(title="Cluster Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    metadata = cluster_data.get("metadata", {})
    table.add_row("Records", str(cluster_data.get("record_count", "N/A")))
    table.add_row("Summaries", str(cluster_data.get("summary_count", "N/A")))
    table.add_row("Clusters", str(cluster_data.get("cluster_count", "N/A")))
    table.add_row("Processing Time", f"{metadata.get('elapsed_seconds', 'N/A')}s")
    table.add_row("Summarizer", metadata.get("config", {}).get("summarizer", "N/A"))
    table.add_row("Embedder", metadata.get("config", {}).get("embedder", "N/A"))
    table.add_row("Algorithm", metadata.get("config", {}).get("clusterer", "N/A"))

    console.print(table)

    # Show top clusters
    clusters = cluster_data.get("clusters", [])
    if clusters:
        console.print("\n[bold]Top 10 Clusters by Size:[/bold]")
        sorted_clusters = sorted(clusters, key=lambda c: c.get("count", 0), reverse=True)
        for i, c in enumerate(sorted_clusters[:10], 1):
            console.print(f"  {i}. {c.get('label', 'Unlabeled')} ({c.get('count', 0)} records)")


@app.command()
def version():
    """Show cernis-insights version."""
    from cernis import __version__

    console.print(f"cernis-insights version {__version__}")


def _generate_csv(data: dict) -> str:
    """Generate CSV from cluster data."""
    import csv
    import io

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["cluster_id", "label", "description", "count"])

    for cluster in data.get("clusters", []):
        writer.writerow([
            cluster.get("id", ""),
            cluster.get("label", ""),
            cluster.get("description", ""),
            cluster.get("count", 0),
        ])

    return output.getvalue()


def _generate_markdown(data: dict) -> str:
    """Generate Markdown from cluster data."""
    metadata = data.get("metadata", {})
    clusters = data.get("clusters", [])

    md = f"""# Cernis Insights Report

## Summary

- **Records:** {data.get('record_count', 'N/A')}
- **Clusters:** {data.get('cluster_count', 'N/A')}
- **Processing Time:** {metadata.get('elapsed_seconds', 'N/A')}s

## Clusters

| Rank | Label | Records | Description |
|------|-------|---------|-------------|
"""

    for i, cluster in enumerate(sorted(clusters, key=lambda c: c.get("count", 0), reverse=True), 1):
        label = cluster.get("label", "Unlabeled")
        count = cluster.get("count", 0)
        desc = cluster.get("description", "")[:50]
        md += f"| {i} | {label} | {count} | {desc}... |\n"

    return md


if __name__ == "__main__":
    app()
