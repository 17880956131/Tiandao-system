import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from typing import Dict, List, Any, Optional
from common.L3_0_base import BaseModule


class HighlightRenderer(BaseModule):
    def __init__(self, colors: Optional[Dict[str, str]] = None):
        self.colors = colors or {
            'input': '#4CAF50', 'output': '#2196F3', 'conv2d': '#FF9800',
            'dense': '#9C27B0', 'flatten': '#607D8B', 'maxpool2d': '#795548',
            'relu': '#FF5722', 'softmax': '#E91E63',
        }
        self.dim_color = '#DDDDDD'
        self.highlight_border = '#FF0000'
        self.highlight_bg = '#FFF9C4'

    def render_with_highlight(self, gene_sequence: List[Dict[str, Any]],
                              highlight_ids: List[int],
                              show_plot: bool = True,
                              save_path: Optional[str] = None) -> plt.Figure:
        layers, connections = self._parse(gene_sequence)
        if not layers:
            return None

        layer_map = {l['id']: l for l in layers}
        G = nx.DiGraph()
        for l in layers:
            G.add_node(l['id'], type=l['type'],
                       params=l.get('parameters', {}))
        for c in connections:
            G.add_edge(c['from_layer'], c['to_layer'])

        fig = plt.figure(figsize=(14, 6))
        gs = fig.add_gridspec(1, 2, width_ratios=[5, 1])
        ax_main = fig.add_subplot(gs[0])
        ax_legend = fig.add_subplot(gs[1])

        pos = nx.spring_layout(G, seed=42, k=0.5)

        selected = set(highlight_ids)
        node_colors = []
        node_edge_colors = []
        node_linewidths = []
        for n in G.nodes():
            if n in selected:
                node_colors.append(self.highlight_bg)
                node_edge_colors.append(self.highlight_border)
                node_linewidths.append(3.0)
            else:
                ntype = G.nodes[n].get('type', 'default')
                node_colors.append(self.colors.get(ntype, self.dim_color))
                node_edge_colors.append('#999999')
                node_linewidths.append(1.0)

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               edgecolors=node_edge_colors,
                               linewidths=node_linewidths,
                               node_size=2000, alpha=0.9, ax=ax_main)

        edge_colors = []
        edge_widths = []
        for u, v in G.edges():
            if u in selected and v in selected:
                edge_colors.append('#FF0000')
                edge_widths.append(2.5)
            else:
                edge_colors.append('#AAAAAA')
                edge_widths.append(1.0)

        nx.draw_networkx_edges(G, pos, edge_color=edge_colors,
                               width=edge_widths, arrows=True,
                               arrowsize=20, ax=ax_main)

        labels = {n: self._label(G.nodes[n]) for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels, font_size=8,
                                font_weight='bold', ax=ax_main)

        if highlight_ids:
            title = f"Architecture ({len(highlight_ids)}/{len(layers)} selected)"
        else:
            title = f"Architecture ({len(layers)} layers)"
        ax_main.set_title(title, fontsize=13, fontweight='bold')
        ax_main.axis('off')

        self._draw_legend(ax_legend, selected, layer_map)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig

    def render_compact_bar(self, gene_sequence: List[Dict[str, Any]],
                           highlight_ids: Optional[List[int]] = None,
                           show_plot: bool = True,
                           save_path: Optional[str] = None) -> plt.Figure:
        layers, _ = self._parse(gene_sequence)
        if not layers:
            return None

        fig, ax = plt.subplots(figsize=(12, 2))
        selected = set(highlight_ids or [])

        for i, l in enumerate(layers):
            ltype = l.get('type', '?')
            color = self.colors.get(ltype, '#CCC')
            edge = self.highlight_border if l['id'] in selected else '#666'
            lw = 3 if l['id'] in selected else 1
            params = l.get('parameters', {})
            detail = self._short_param(ltype, params)
            rect = plt.Rectangle((i, 0), 0.9, 0.8, facecolor=color,
                                 edgecolor=edge, linewidth=lw, alpha=0.85)
            ax.add_patch(rect)
            ax.text(i + 0.45, 0.4, detail, ha='center', va='center',
                    fontsize=7, fontweight='bold' if l['id'] in selected else 'normal')

            if i < len(layers) - 1:
                ax.annotate('', xy=(i + 1, 0.4), xytext=(i + 0.9, 0.4),
                           arrowprops=dict(arrowstyle='->', color='#888', lw=1))

        ax.set_xlim(-0.2, len(layers) + 0.2)
        ax.set_ylim(-0.1, 1.0)
        ax.set_title("Compact Layer Bar" +
                     (f" ({len(selected)} highlighted)" if selected else ""),
                     fontsize=11)
        ax.axis('off')
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        if show_plot:
            plt.show()
        return fig

    def render_with_legend(self, gene_sequence: List[Dict[str, Any]],
                           show_plot: bool = True,
                           save_path: Optional[str] = None) -> plt.Figure:
        return self.render_with_highlight(gene_sequence, [],
                                          show_plot=show_plot,
                                          save_path=save_path)

    # ── 内部工具 ──

    def _parse(self, seq):
        layers, connections = [], []
        for item in seq:
            if 'type' in item and 'id' in item:
                layers.append(item)
            elif 'from_layer' in item and 'to_layer' in item:
                connections.append(item)
        return layers, connections

    def _label(self, node):
        t = node.get('type', '?')
        p = node.get('params', {})
        if t == 'input':
            sh = p.get('shape', '?')
            return f"INPUT\n{sh}"
        elif t == 'output':
            return f"OUTPUT\n{p.get('units', '?')}"
        elif t == 'conv2d':
            return f"CONV\n{p.get('filters', '?')}@{p.get('kernel_size', '?')}"
        elif t == 'dense':
            return f"DENSE\n{p.get('units', '?')}"
        elif t == 'flatten':
            return "FLATTEN"
        else:
            return f"{t.upper()}"

    def _short_param(self, ltype, params):
        if ltype == 'input':
            return f"IN{params.get('shape', '?')}"
        elif ltype == 'output':
            return f"OUT({params.get('units', '?')})"
        elif ltype == 'conv2d':
            return f"Conv{params.get('filters','?')}"
        elif ltype == 'dense':
            return f"FC{params.get('units','?')}"
        elif ltype == 'flatten':
            return "Flat"
        elif ltype == 'relu':
            return "ReLU"
        elif ltype == 'softmax':
            return "SM"
        return ltype.upper()[:4]

    def _draw_legend(self, ax, selected_ids, layer_map):
        ax.axis('off')
        handles = []

        for label, color in self.colors.items():
            count = sum(1 for l in layer_map.values() if l.get('type') == label)
            if count > 0:
                handles.append(mpatches.Patch(color=color, label=f"{label} ({count})"))

        if selected_ids:
            handles.append(mpatches.Patch(color=self.highlight_bg,
                                           edgecolor=self.highlight_border,
                                           label=f"selected ({len(selected_ids)})"))
        ax.legend(handles=handles, loc='center', frameon=False,
                 fontsize=9, title="Layer Legend")
