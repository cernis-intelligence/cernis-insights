"""Plotly-based visualization for cluster results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cernis.core.types import Cluster, PipelineResult


class ClusterVisualizer:
    """
    Interactive visualization for cluster analysis results.

    Uses Plotly for interactive charts that work in Jupyter notebooks
    and can be exported to HTML.
    """

    def __init__(
        self,
        result: PipelineResult | None = None,
        data_path: str | Path | None = None,
    ):
        """
        Initialize visualizer.

        Args:
            result: PipelineResult object from pipeline.run().
            data_path: Path to clusters.json file (alternative to result).
        """
        if result:
            self.clusters = result.clusters
            self.hierarchy = result.hierarchy
            self.metadata = result.metadata
            self.record_count = len(result.records)
        elif data_path:
            self._load_from_file(data_path)
        else:
            raise ValueError("Provide either 'result' or 'data_path'")

        self._df = self._build_dataframe()

    def _load_from_file(self, path: str | Path):
        """Load cluster data from JSON file."""
        with open(path) as f:
            data = json.load(f)

        self.clusters = [Cluster.from_dict(c) for c in data.get("clusters", [])]
        self.hierarchy = Cluster.from_dict(data["hierarchy"]) if data.get("hierarchy") else None
        self.metadata = data.get("metadata", {})
        self.record_count = data.get("record_count", 0)

    def _build_dataframe(self) -> pd.DataFrame:
        """Build pandas DataFrame from clusters."""
        data = []
        for c in self.clusters:
            data.append({
                "id": c.id,
                "label": c.label,
                "description": c.description,
                "count": c.count,
            })
        return pd.DataFrame(data).sort_values("count", ascending=False)

    @property
    def df(self) -> pd.DataFrame:
        """Get clusters as pandas DataFrame."""
        return self._df

    def bar_chart(
        self,
        n: int = 20,
        title: str = "Top Clusters by Size",
        color: str = "#4361ee",
        show: bool = True,
    ) -> go.Figure:
        """
        Create bar chart of top clusters.

        Args:
            n: Number of top clusters to show.
            title: Chart title.
            color: Bar color.
            show: Whether to display the chart.

        Returns:
            Plotly Figure object.
        """
        df = self._df.head(n)

        fig = px.bar(
            df,
            x="label",
            y="count",
            title=title,
            labels={"label": "Cluster", "count": "Records"},
            color_discrete_sequence=[color],
            hover_data=["description"],
        )

        fig.update_xaxes(tickangle=-45)
        fig.update_layout(
            xaxis_title="",
            yaxis_title="Number of Records",
            showlegend=False,
            margin=dict(b=150),
        )

        if show:
            fig.show()

        return fig

    def treemap(
        self,
        title: str = "Cluster Distribution",
        color_scale: str = "Blues",
        show: bool = True,
    ) -> go.Figure:
        """
        Create treemap visualization.

        Args:
            title: Chart title.
            color_scale: Plotly color scale name.
            show: Whether to display the chart.

        Returns:
            Plotly Figure object.
        """
        fig = px.treemap(
            self._df,
            path=["label"],
            values="count",
            title=title,
            color="count",
            color_continuous_scale=color_scale,
            hover_data=["description"],
        )

        fig.update_layout(margin=dict(t=50, l=25, r=25, b=25))

        if show:
            fig.show()

        return fig

    def sunburst(
        self,
        title: str = "Cluster Hierarchy",
        show: bool = True,
    ) -> go.Figure:
        """
        Create sunburst chart for hierarchy visualization.

        Args:
            title: Chart title.
            show: Whether to display the chart.

        Returns:
            Plotly Figure object.
        """
        if not self.hierarchy:
            raise ValueError("No hierarchy data available")

        # Build hierarchical data
        ids = []
        labels = []
        parents = []
        values = []

        def traverse(node: Cluster, parent_id: str = ""):
            node_id = node.id
            ids.append(node_id)
            labels.append(f"{node.label} ({node.total_count})")
            parents.append(parent_id)
            values.append(node.count if not node.children else 0)

            for child in node.children:
                traverse(child, node_id)

        traverse(self.hierarchy)

        fig = go.Figure(go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
        ))

        fig.update_layout(
            title=title,
            margin=dict(t=50, l=25, r=25, b=25),
        )

        if show:
            fig.show()

        return fig

    def pie_chart(
        self,
        n: int = 10,
        title: str = "Cluster Distribution",
        show: bool = True,
    ) -> go.Figure:
        """
        Create pie chart of top clusters.

        Args:
            n: Number of top clusters to show.
            title: Chart title.
            show: Whether to display the chart.

        Returns:
            Plotly Figure object.
        """
        df = self._df.head(n).copy()

        # Add "Other" for remaining clusters
        other_count = self._df.iloc[n:]["count"].sum() if len(self._df) > n else 0
        if other_count > 0:
            other_row = pd.DataFrame([{
                "label": f"Other ({len(self._df) - n} clusters)",
                "count": other_count,
            }])
            df = pd.concat([df, other_row], ignore_index=True)

        fig = px.pie(
            df,
            values="count",
            names="label",
            title=title,
        )

        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(showlegend=False)

        if show:
            fig.show()

        return fig

    def dashboard(
        self,
        show: bool = True,
    ) -> go.Figure:
        """
        Create a multi-panel dashboard.

        Args:
            show: Whether to display the dashboard.

        Returns:
            Plotly Figure object.
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Top 15 Clusters",
                "Cluster Distribution",
                "Size Distribution",
                "Summary Stats",
            ),
            specs=[
                [{"type": "bar"}, {"type": "pie"}],
                [{"type": "histogram"}, {"type": "table"}],
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.1,
        )

        # Bar chart (top-left)
        df_top = self._df.head(15)
        fig.add_trace(
            go.Bar(
                x=df_top["label"],
                y=df_top["count"],
                marker_color="#4361ee",
                name="Count",
            ),
            row=1, col=1,
        )

        # Pie chart (top-right)
        fig.add_trace(
            go.Pie(
                labels=self._df.head(8)["label"],
                values=self._df.head(8)["count"],
                textinfo="percent",
                showlegend=False,
            ),
            row=1, col=2,
        )

        # Histogram (bottom-left)
        fig.add_trace(
            go.Histogram(
                x=self._df["count"],
                nbinsx=20,
                marker_color="#4361ee",
                name="Frequency",
            ),
            row=2, col=1,
        )

        # Stats table (bottom-right)
        stats = [
            ["Total Records", f"{self.record_count:,}"],
            ["Total Clusters", f"{len(self.clusters):,}"],
            ["Largest Cluster", f"{self._df['count'].max():,}"],
            ["Smallest Cluster", f"{self._df['count'].min():,}"],
            ["Avg Cluster Size", f"{self._df['count'].mean():.1f}"],
            ["Median Size", f"{self._df['count'].median():.1f}"],
        ]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=["Metric", "Value"],
                    fill_color="#4361ee",
                    font_color="white",
                    align="left",
                ),
                cells=dict(
                    values=list(zip(*stats)),
                    fill_color="white",
                    align="left",
                ),
            ),
            row=2, col=2,
        )

        fig.update_layout(
            title_text="Cluster Analysis Dashboard",
            height=800,
            showlegend=False,
        )

        fig.update_xaxes(tickangle=-45, row=1, col=1)

        if show:
            fig.show()

        return fig

    def to_html(
        self,
        path: str | Path,
        include_plotlyjs: bool = True,
    ) -> None:
        """
        Export dashboard to standalone HTML file.

        Args:
            path: Output file path.
            include_plotlyjs: Whether to include Plotly JS (larger file but standalone).
        """
        fig = self.dashboard(show=False)
        fig.write_html(
            str(path),
            include_plotlyjs=include_plotlyjs,
            full_html=True,
        )

    def summary(self) -> dict[str, Any]:
        """Get summary statistics."""
        return {
            "record_count": self.record_count,
            "cluster_count": len(self.clusters),
            "largest_cluster": {
                "label": self._df.iloc[0]["label"],
                "count": int(self._df.iloc[0]["count"]),
            },
            "smallest_cluster": {
                "label": self._df.iloc[-1]["label"],
                "count": int(self._df.iloc[-1]["count"]),
            },
            "avg_cluster_size": float(self._df["count"].mean()),
            "median_cluster_size": float(self._df["count"].median()),
            "std_cluster_size": float(self._df["count"].std()),
        }

    def bubble_grid(
        self,
        n: int = 10,
        cols: int = 5,
        title: str = "Top Use Cases",
        bubble_color: str = "#E8EEF4",
        text_color: str = "#1E5288",
        label_color: str = "#2D3748",
        show: bool = True,
        width: int = 1200,
        height: int = 600,
    ) -> go.Figure:
        """
        Create a bubble grid visualization showing top clusters as circles with percentages.

        Similar to the CLIO visualization style with circles containing percentages
        and labels below each bubble.

        Args:
            n: Number of clusters to show (will be arranged in rows).
            cols: Number of columns in the grid.
            title: Chart title.
            bubble_color: Fill color for bubbles.
            text_color: Color for percentage text inside bubbles.
            label_color: Color for labels below bubbles.
            show: Whether to display the chart.
            width: Figure width in pixels.
            height: Figure height in pixels.

        Returns:
            Plotly Figure object.
        """
        df = self._df.head(n).copy()
        total = self._df["count"].sum()

        # Calculate percentages
        df["percentage"] = (df["count"] / total * 100).round(1)

        # Calculate grid positions
        rows = (len(df) + cols - 1) // cols  # Ceiling division
        fig = go.Figure()

        # Calculate bubble size and spacing
        x_spacing = 1.0 / cols
        y_spacing = 1.0 / (rows + 0.5)  # Extra space for labels
        bubble_size = min(x_spacing, y_spacing) * 0.7

        for idx, row in enumerate(df.itertuples()):
            col_idx = idx % cols
            row_idx = idx // cols

            # Calculate center position (reversed y so first row is at top)
            x = (col_idx + 0.5) * x_spacing
            y = 1 - (row_idx + 0.5) * y_spacing - 0.05  # Offset for title

            # Add bubble (circle)
            fig.add_shape(
                type="circle",
                xref="paper",
                yref="paper",
                x0=x - bubble_size / 2,
                y0=y - bubble_size / 2,
                x1=x + bubble_size / 2,
                y1=y + bubble_size / 2,
                fillcolor=bubble_color,
                line=dict(color=bubble_color, width=2),
            )

            # Add percentage text inside bubble
            fig.add_annotation(
                x=x,
                y=y,
                xref="paper",
                yref="paper",
                text=f"<b>{row.percentage}%</b>",
                showarrow=False,
                font=dict(size=24, color=text_color, family="Arial"),
                align="center",
            )

            # Add label below bubble (wrap long labels)
            label = row.label
            if len(label) > 20:
                # Try to split at a good point
                words = label.split()
                mid = len(words) // 2
                label = " ".join(words[:mid]) + "<br>" + " ".join(words[mid:])
            elif len(label) > 12:
                # Insert line break at space closest to middle
                mid = len(label) // 2
                space_idx = label.find(" ", mid - 5)
                if space_idx == -1:
                    space_idx = label.rfind(" ", 0, mid + 5)
                if space_idx != -1:
                    label = label[:space_idx] + "<br>" + label[space_idx + 1:]

            fig.add_annotation(
                x=x,
                y=y - bubble_size / 2 - 0.06,
                xref="paper",
                yref="paper",
                text=label,
                showarrow=False,
                font=dict(size=14, color=label_color, family="Arial"),
                align="center",
            )

        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                x=0.5,
                y=0.98,
                font=dict(size=28, color=label_color, family="Arial"),
            ),
            width=width,
            height=height,
            xaxis=dict(visible=False, range=[0, 1]),
            yaxis=dict(visible=False, range=[0, 1]),
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=40, r=40, t=80, b=40),
        )

        if show:
            fig.show()

        return fig

    def clio_report(
        self,
        title: str = "Cluster Analysis Report",
        n_bubbles: int = 10,
        show: bool = True,
        width: int = 1400,
        height: int = 900,
    ) -> go.Figure:
        """
        Create a comprehensive CLIO-style report with bubble grid and stats.

        Args:
            title: Report title.
            n_bubbles: Number of bubbles to show in grid.
            show: Whether to display.
            width: Figure width.
            height: Figure height.

        Returns:
            Plotly Figure object.
        """
        df = self._df.head(n_bubbles).copy()
        total = self._df["count"].sum()
        df["percentage"] = (df["count"] / total * 100).round(1)

        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.7, 0.3],
            vertical_spacing=0.08,
            specs=[[{"type": "scatter"}], [{"type": "bar"}]],
            subplot_titles=("", "Record Distribution"),
        )

        # Top section: Bubble grid
        cols = 5
        rows_grid = (len(df) + cols - 1) // cols
        x_spacing = 1.0 / cols
        y_spacing = 0.7 / (rows_grid + 0.3)

        bubble_color = "#E8EEF4"
        text_color = "#1E5288"
        label_color = "#2D3748"

        for idx, row in enumerate(df.itertuples()):
            col_idx = idx % cols
            row_idx = idx // cols

            x = (col_idx + 0.5) * x_spacing
            y = 0.95 - (row_idx + 0.5) * y_spacing

            bubble_size = min(x_spacing, y_spacing) * 0.6

            fig.add_shape(
                type="circle",
                xref="paper",
                yref="paper",
                x0=x - bubble_size / 2,
                y0=y - bubble_size / 2,
                x1=x + bubble_size / 2,
                y1=y + bubble_size / 2,
                fillcolor=bubble_color,
                line=dict(color=bubble_color, width=2),
            )

            fig.add_annotation(
                x=x,
                y=y,
                xref="paper",
                yref="paper",
                text=f"<b>{row.percentage}%</b>",
                showarrow=False,
                font=dict(size=20, color=text_color),
            )

            label = row.label
            if len(label) > 18:
                words = label.split()
                mid = len(words) // 2
                label = " ".join(words[:mid]) + "<br>" + " ".join(words[mid:])

            fig.add_annotation(
                x=x,
                y=y - bubble_size / 2 - 0.04,
                xref="paper",
                yref="paper",
                text=label,
                showarrow=False,
                font=dict(size=11, color=label_color),
            )

        # Bottom section: Bar chart
        fig.add_trace(
            go.Bar(
                x=df["label"],
                y=df["count"],
                marker_color=text_color,
                text=df["count"].apply(lambda x: f"{x:,}"),
                textposition="auto",
            ),
            row=2,
            col=1,
        )

        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                x=0.5,
                y=0.99,
                font=dict(size=26, color=label_color),
            ),
            width=width,
            height=height,
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            margin=dict(l=60, r=60, t=80, b=60),
        )

        fig.update_xaxes(tickangle=-45, row=2, col=1)
        fig.update_yaxes(title_text="Records", row=2, col=1)

        if show:
            fig.show()

        return fig


    def hierarchy_cards(
        self,
        n_groups: int = 5,
        children_per_group: int = 3,
        title: str = "Hierarchical Clusters",
        subtitle: str = "Clusters audited and grouped recursively",
        show: bool = True,
        width: int = 500,
        height: int = 800,
        colors: list[str] | None = None,
    ) -> go.Figure:
        """
        Create a hierarchical card visualization showing parent clusters with children.

        Args:
            n_groups: Number of parent cluster groups to show.
            children_per_group: Number of child clusters per parent.
            title: Chart title.
            subtitle: Chart subtitle.
            show: Whether to display the chart.
            width: Figure width in pixels.
            height: Figure height in pixels.
            colors: List of background colors for parent cards.

        Returns:
            Plotly Figure object.
        """
        # Default color palette (soft, muted colors)
        if colors is None:
            colors = [
                "#C8E6C9",  # Light green
                "#E1BEE7",  # Light purple
                "#FFE0B2",  # Light orange
                "#B3E5FC",  # Light blue
                "#F8BBD9",  # Light pink
                "#DCEDC8",  # Lime
                "#D1C4E9",  # Deep purple light
                "#FFCCBC",  # Deep orange light
            ]

        # Get hierarchy or build from flat clusters
        if self.hierarchy and self.hierarchy.children:
            groups = self._extract_hierarchy_groups(n_groups, children_per_group)
        else:
            groups = self._build_groups_from_flat(n_groups, children_per_group)

        fig = go.Figure()

        # Calculate card dimensions and spacing
        card_height = 0.15
        card_spacing = 0.02
        child_height = 0.03
        child_spacing = 0.01
        start_y = 0.85

        # Add title and subtitle
        fig.add_annotation(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            text=f"<b>{title}</b>",
            showarrow=False,
            font=dict(size=24, color="#1a1a1a", family="Arial"),
            xanchor="left",
        )
        fig.add_annotation(
            x=0.02,
            y=0.93,
            xref="paper",
            yref="paper",
            text=subtitle,
            showarrow=False,
            font=dict(size=14, color="#666666", family="Arial"),
            xanchor="left",
        )

        y_pos = start_y

        for idx, (parent_label, parent_count, children) in enumerate(groups):
            color = colors[idx % len(colors)]

            # Calculate card height based on number of children
            actual_children = min(len(children), children_per_group)
            total_card_height = 0.06 + (actual_children * (child_height + child_spacing))

            # Parent card background
            fig.add_shape(
                type="rect",
                xref="paper",
                yref="paper",
                x0=0.02,
                y0=y_pos - total_card_height,
                x1=0.98,
                y1=y_pos,
                fillcolor=color,
                line=dict(color=color, width=0),
                layer="below",
            )

            # Rounded corners effect (add small circles at corners)
            corner_radius = 0.015

            # Parent label
            fig.add_annotation(
                x=0.05,
                y=y_pos - 0.025,
                xref="paper",
                yref="paper",
                text=f"<b>{parent_label}</b>",
                showarrow=False,
                font=dict(size=16, color="#1a1a1a", family="Arial"),
                xanchor="left",
            )

            # Child items
            child_y = y_pos - 0.055
            for child_label, child_count in children[:children_per_group]:
                # Child pill background
                fig.add_shape(
                    type="rect",
                    xref="paper",
                    yref="paper",
                    x0=0.05,
                    y0=child_y - child_height,
                    x1=0.93,
                    y1=child_y,
                    fillcolor="white",
                    line=dict(color="white", width=0),
                    layer="below",
                )

                # Child label
                fig.add_annotation(
                    x=0.07,
                    y=child_y - child_height / 2,
                    xref="paper",
                    yref="paper",
                    text=child_label,
                    showarrow=False,
                    font=dict(size=13, color="#333333", family="Arial"),
                    xanchor="left",
                )

                child_y -= child_height + child_spacing

            y_pos -= total_card_height + card_spacing

        # Add "More clusters" section if there are more
        remaining = len(self.clusters) - sum(len(g[2]) for g in groups) - len(groups)
        if remaining > 0:
            fig.add_annotation(
                x=0.02,
                y=y_pos - 0.02,
                xref="paper",
                yref="paper",
                text=f"<b>More clusters</b> ({remaining} more)",
                showarrow=False,
                font=dict(size=14, color="#666666", family="Arial"),
                xanchor="left",
            )

            # Placeholder cards
            for i in range(min(2, remaining)):
                fig.add_shape(
                    type="rect",
                    xref="paper",
                    yref="paper",
                    x0=0.02,
                    y0=y_pos - 0.08 - (i * 0.04),
                    x1=0.98,
                    y1=y_pos - 0.05 - (i * 0.04),
                    fillcolor="#F5F5F5",
                    line=dict(color="#E0E0E0", width=1),
                )

        fig.update_layout(
            width=width,
            height=height,
            xaxis=dict(visible=False, range=[0, 1]),
            yaxis=dict(visible=False, range=[0, 1]),
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=10, r=10, t=10, b=10),
        )

        if show:
            fig.show()

        return fig

    def _extract_hierarchy_groups(
        self,
        n_groups: int,
        children_per_group: int,
    ) -> list[tuple[str, int, list[tuple[str, int]]]]:
        """Extract groups from hierarchy structure."""
        groups = []

        if not self.hierarchy or not self.hierarchy.children:
            return groups

        for parent in self.hierarchy.children[:n_groups]:
            children = []
            if parent.children:
                for child in parent.children[:children_per_group]:
                    children.append((child.label, child.count))
            else:
                # Parent has no children, use summary IDs to find related
                children.append((parent.label, parent.count))

            groups.append((parent.label, parent.count, children))

        return groups

    def _build_groups_from_flat(
        self,
        n_groups: int,
        children_per_group: int,
    ) -> list[tuple[str, int, list[tuple[str, int]]]]:
        """Build groups from flat cluster list by grouping similar clusters."""
        df = self._df.copy()
        total_items = n_groups * (1 + children_per_group)

        if len(df) < total_items:
            # Not enough clusters, use what we have
            groups = []
            idx = 0
            while idx < len(df) and len(groups) < n_groups:
                parent = df.iloc[idx]
                children = []
                for j in range(1, children_per_group + 1):
                    if idx + j < len(df):
                        child = df.iloc[idx + j]
                        children.append((child["label"], child["count"]))
                groups.append((parent["label"], parent["count"], children))
                idx += 1 + children_per_group
            return groups

        # Group top clusters
        groups = []
        idx = 0
        for i in range(n_groups):
            parent = df.iloc[idx]
            children = []
            for j in range(1, children_per_group + 1):
                if idx + j < len(df):
                    child = df.iloc[idx + j]
                    children.append((child["label"], child["count"]))
            groups.append((parent["label"], parent["count"], children))
            idx += 1 + children_per_group

        return groups

    def to_hierarchy_html(
        self,
        path: str | Path,
        n_groups: int = 5,
        children_per_group: int = 3,
        title: str = "Hierarchical Clusters",
    ) -> None:
        """
        Export hierarchy visualization to a beautiful standalone HTML file.

        This generates a pure HTML/CSS visualization that looks exactly like the
        reference image with colored cards and nested children.

        Args:
            path: Output file path.
            n_groups: Number of parent groups to show.
            children_per_group: Number of children per group.
            title: Page title.
        """
        # Get hierarchy groups
        if self.hierarchy and self.hierarchy.children:
            groups = self._extract_hierarchy_groups(n_groups, children_per_group)
        else:
            groups = self._build_groups_from_flat(n_groups, children_per_group)

        # Color palette
        colors = [
            ("#C8E6C9", "#2E7D32"),  # Green (bg, accent)
            ("#E1BEE7", "#7B1FA2"),  # Purple
            ("#FFE0B2", "#E65100"),  # Orange
            ("#B3E5FC", "#0277BD"),  # Blue
            ("#F8BBD0", "#C2185B"),  # Pink
            ("#DCEDC8", "#558B2F"),  # Lime
            ("#D1C4E9", "#512DA8"),  # Deep purple
            ("#FFCCBC", "#D84315"),  # Deep orange
        ]

        # Build HTML
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: #ffffff;
            padding: 40px;
            max-width: 600px;
            margin: 0 auto;
        }}
        h1 {{
            font-size: 28px;
            font-weight: 700;
            color: #1a1a1a;
            margin-bottom: 8px;
        }}
        .subtitle {{
            font-size: 16px;
            color: #666;
            margin-bottom: 32px;
        }}
        .cluster-card {{
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 16px;
            position: relative;
        }}
        .cluster-card::before {{
            content: '';
            position: absolute;
            left: -8px;
            top: 50%;
            transform: translateY(-50%);
            width: 4px;
            height: 40%;
            border-radius: 2px;
        }}
        .cluster-title {{
            font-size: 18px;
            font-weight: 600;
            color: #1a1a1a;
            margin-bottom: 12px;
        }}
        .cluster-children {{
            display: flex;
            flex-direction: column;
            gap: 8px;
        }}
        .child-item {{
            background: rgba(255, 255, 255, 0.9);
            padding: 12px 16px;
            border-radius: 8px;
            font-size: 14px;
            color: #333;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .child-count {{
            font-size: 12px;
            color: #888;
            background: rgba(0,0,0,0.05);
            padding: 2px 8px;
            border-radius: 10px;
        }}
        .more-section {{
            margin-top: 24px;
        }}
        .more-title {{
            font-size: 16px;
            font-weight: 600;
            color: #666;
            margin-bottom: 12px;
        }}
        .placeholder {{
            background: #f5f5f5;
            border: 1px solid #e0e0e0;
            border-radius: 12px;
            height: 48px;
            margin-bottom: 8px;
        }}
        .stats {{
            margin-top: 32px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 12px;
        }}
        .stats-title {{
            font-size: 14px;
            font-weight: 600;
            color: #666;
            margin-bottom: 12px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
        }}
        .stat-item {{
            text-align: center;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: 700;
            color: #1a1a1a;
        }}
        .stat-label {{
            font-size: 12px;
            color: #888;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p class="subtitle">Clusters audited and grouped recursively</p>
"""

        # Add cluster cards
        for idx, (parent_label, parent_count, children) in enumerate(groups):
            bg_color, accent_color = colors[idx % len(colors)]
            html += f"""
    <div class="cluster-card" style="background: {bg_color};">
        <div style="position: absolute; left: -8px; top: 50%; transform: translateY(-50%); width: 4px; height: 40%; background: {accent_color}; border-radius: 2px;"></div>
        <div class="cluster-title">{parent_label}</div>
        <div class="cluster-children">
"""
            for child_label, child_count in children:
                html += f"""            <div class="child-item">
                <span>{child_label}</span>
                <span class="child-count">{child_count:,}</span>
            </div>
"""
            html += """        </div>
    </div>
"""

        # More clusters section
        remaining = len(self.clusters) - sum(len(g[2]) for g in groups) - len(groups)
        if remaining > 0:
            html += f"""
    <div class="more-section">
        <div class="more-title">More clusters ({remaining} more)</div>
        <div class="placeholder"></div>
        <div class="placeholder"></div>
    </div>
"""

        # Stats section
        html += f"""
    <div class="stats">
        <div class="stats-title">Summary Statistics</div>
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-value">{self.record_count:,}</div>
                <div class="stat-label">Records</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{len(self.clusters):,}</div>
                <div class="stat-label">Clusters</div>
            </div>
            <div class="stat-item">
                <div class="stat-value">{len(groups)}</div>
                <div class="stat-label">Groups</div>
            </div>
        </div>
    </div>
</body>
</html>
"""

        Path(path).write_text(html)


# Convenience functions
def plot_clusters(
    result: PipelineResult | None = None,
    data_path: str | Path | None = None,
    chart_type: str = "bar",
    n: int = 20,
    **kwargs,
) -> go.Figure:
    """
    Quick plot function for cluster results.

    Args:
        result: PipelineResult from pipeline.run().
        data_path: Path to clusters.json file.
        chart_type: One of "bar", "treemap", "pie", "sunburst", "dashboard".
        n: Number of clusters to show.
        **kwargs: Additional arguments passed to the chart function.

    Returns:
        Plotly Figure object.
    """
    viz = ClusterVisualizer(result=result, data_path=data_path)

    if chart_type == "bar":
        return viz.bar_chart(n=n, **kwargs)
    elif chart_type == "treemap":
        return viz.treemap(**kwargs)
    elif chart_type == "pie":
        return viz.pie_chart(n=n, **kwargs)
    elif chart_type == "sunburst":
        return viz.sunburst(**kwargs)
    elif chart_type == "dashboard":
        return viz.dashboard(**kwargs)
    elif chart_type == "bubble" or chart_type == "bubble_grid":
        return viz.bubble_grid(n=n, **kwargs)
    elif chart_type == "clio" or chart_type == "clio_report":
        return viz.clio_report(n_bubbles=n, **kwargs)
    else:
        raise ValueError(f"Unknown chart type: {chart_type}")


def plot_hierarchy(
    result: PipelineResult | None = None,
    data_path: str | Path | None = None,
    **kwargs,
) -> go.Figure:
    """
    Plot cluster hierarchy as sunburst chart.

    Args:
        result: PipelineResult from pipeline.run().
        data_path: Path to clusters.json file.
        **kwargs: Additional arguments.

    Returns:
        Plotly Figure object.
    """
    viz = ClusterVisualizer(result=result, data_path=data_path)
    return viz.sunburst(**kwargs)
