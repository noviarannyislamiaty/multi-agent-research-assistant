"""Render docs/agent_flow.png and docs/metrics.png from the evaluation output."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
INK, MUTED, ACCENT, WARN = "#1f2937", "#6b7280", "#2563eb", "#d97706"


def agent_flow():
    g = nx.DiGraph()
    pos = {"Question": (0, 0), "Planner": (1.4, 0), "Researchers\n(1 per sub-q)": (3.0, 0),
           "Writer": (4.6, 0), "Critic": (6.2, 0), "Cited briefing\n(Markdown)": (7.8, 0),
           "Blackboard\n(shared state)": (3.9, -1.5), "Local corpus\n(BM25)": (3.0, 1.4)}
    main = [("Question", "Planner"), ("Planner", "Researchers\n(1 per sub-q)"),
            ("Researchers\n(1 per sub-q)", "Writer"), ("Writer", "Critic"), ("Critic", "Cited briefing\n(Markdown)")]
    loops = [("Critic", "Writer"), ("Critic", "Researchers\n(1 per sub-q)")]
    g.add_nodes_from(pos)
    g.add_edges_from(main + loops + [("Local corpus\n(BM25)", "Researchers\n(1 per sub-q)")])
    fig, ax = plt.subplots(figsize=(12, 4.6))
    colors = [("#e5e7eb" if n in ("Question", "Cited briefing\n(Markdown)") else
               "#fef3c7" if n.startswith(("Blackboard", "Local")) else "#dbeafe") for n in g.nodes]
    nx.draw_networkx_nodes(g, pos, node_size=5200, node_color=colors, edgecolors=INK, linewidths=1, ax=ax, node_shape="s")
    nx.draw_networkx_labels(g, pos, font_size=9, font_color=INK, ax=ax)
    nx.draw_networkx_edges(g, pos, edgelist=main, arrowsize=16, width=1.6, edge_color=INK, node_size=5200, ax=ax)
    nx.draw_networkx_edges(g, pos, edgelist=[("Local corpus\n(BM25)", "Researchers\n(1 per sub-q)")],
                           arrowsize=14, width=1.2, edge_color=MUTED, node_size=5200, ax=ax)
    nx.draw_networkx_edges(g, pos, edgelist=[("Critic", "Writer")], connectionstyle="arc3,rad=0.45",
                           arrowsize=16, width=1.6, edge_color=WARN, style="dashed", node_size=5200, ax=ax)
    nx.draw_networkx_edges(g, pos, edgelist=[("Critic", "Researchers\n(1 per sub-q)")],
                           connectionstyle="arc3,rad=0.5", arrowsize=16, width=1.4, edge_color=WARN,
                           style="dotted", node_size=5200, ax=ax)
    for n in ["Planner", "Researchers\n(1 per sub-q)", "Writer", "Critic"]:
        x, y = pos[n]
        ax.annotate("", xy=(x, y - 0.42), xytext=(3.9, -1.08),
                    arrowprops=dict(arrowstyle="<->", color="#9ca3af", lw=0.8))
    ax.text(6.0, -1.35, "Critic loops (orange):\n- - -  flagged claims -> Writer revises (max N)\n· · ·  evidence gap -> Researcher re-searches (wider k)",
            color=WARN, fontsize=9, ha="left", va="center")
    ax.set_title("Multi-agent research pipeline (guardrails: max steps, max revisions, timeout, token budget)",
                 fontsize=11, color=INK)
    ax.set_xlim(-0.7, 8.6); ax.set_ylim(-2.1, 1.9); ax.axis("off")
    fig.tight_layout(); fig.savefig(DOCS / "agent_flow.png", dpi=150); plt.close(fig)


def metrics(path):
    res = json.loads(Path(path).read_text())
    s = res["summary"]
    labels = ["Retrieval recall@3\n(one-shot BM25)", "Retrieval recall@3\n(planner + researchers)",
              "Citation coverage\n(final report)", "Unsupported claims\n(first draft)", "Unsupported claims\n(after critic loop)"]
    vals = [s["mean_baseline_recall_at_k"], s["mean_recall_at_k"], s["mean_citation_coverage"],
            s["mean_first_draft_unsupported_rate"], s["mean_unsupported_rate"]]
    cols = ["#93c5fd", ACCENT, ACCENT, WARN, WARN]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars = ax.bar(labels, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, 1.12); ax.set_ylabel("mean over questions", color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.set_title(f"Evaluation on {s['n_questions']} labeled questions (scripted offline LLM)", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(DOCS / "metrics.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    agent_flow()
    metrics(sys.argv[1] if len(sys.argv) > 1 else ROOT / "reports" / "eval_results.json")
    print("wrote docs/agent_flow.png and docs/metrics.png")
