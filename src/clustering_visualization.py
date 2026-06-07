"""Visualization utilities for meta-cluster analysis.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Any, Dict
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML, display


def print_metacluster_tabs(
    labels_list,
    meta_clusters,
    detokenized_list,
    response_names: Optional[List[str]] = None,
    title: str = "Meta-Cluster Analysis by Response and Tab",
    return_html: bool = False,
    display_inline: bool = True,
    response_meta: Optional[List[Dict[str, Any]]] = None,
):
    """Print interactive HTML with controls for responses and meta-clusters.

    Args:
        labels_list: list (or single array) of per-token cluster id arrays
        meta_clusters: array mapping cluster id -> (ordered) meta-cluster id
        detokenized_list: list (or single array) of token strings
        response_names: optional list of names for responses
        title: HTML title
        response_meta: optional list of metadata dicts per response containing keys like 'prompt',
            'correctness' ("correct"/"incorrect"), or 'ground_truth'.
    """
    # Handle single inputs by converting to lists
    if not isinstance(labels_list, list):
        labels_list = [labels_list]
        detokenized_list = [detokenized_list]

    n_responses = len(labels_list)

    if response_names is None:
        response_names = [f"Response {i}" for i in range(n_responses)]
    if response_meta is None or len(response_meta) != n_responses:
        # Build empty metadata placeholders to simplify downstream logic
        response_meta = [dict() for _ in range(n_responses)]

    unique_meta_clusters = np.unique(meta_clusters)
    n_meta_clusters = len(unique_meta_clusters)

    def generate_colors_for_metacluster(metacluster_id):
        clusters_in_meta = [i for i, meta in enumerate(meta_clusters) if meta == metacluster_id]
        n_clusters_in_meta = len(clusters_in_meta)
        if n_clusters_in_meta == 1:
            return {clusters_in_meta[0]: '#FFB347'}
        else:
            colors = plt.cm.Set3(np.linspace(0, 1, n_clusters_in_meta))
            color_dict = {}
            for i, cluster_id in enumerate(clusters_in_meta):
                rgb = colors[i][:3]
                hex_color = '#{:02x}{:02x}{:02x}'.format(int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255))
                color_dict[cluster_id] = hex_color
            return color_dict

    html_parts = [f"<h3>{title}</h3>"]

    html_parts.append(
        """
<style>
.control-container { font-family: Arial, sans-serif; margin-bottom: 20px; }
.control-section { margin-bottom: 15px; padding: 10px; background-color: #f8f9fa; border-radius: 8px; border: 1px solid #dee2e6; }
.control-label { font-weight: bold; margin-bottom: 8px; color: #495057; font-size: 14px; }
.response-buttons { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 10px; }
.response-button { background-color: #e3f2fd; border: 2px solid #2196F3; outline: none; cursor: pointer; padding: 8px 16px; transition: 0.3s; border-radius: 6px; font-weight: bold; font-size: 14px; }
.response-button:hover { background-color: #bbdefb; }
.response-button.active { background-color: #2196F3; color: white; }
.metacluster-buttons { display: flex; gap: 5px; flex-wrap: wrap; }
.metacluster-button { background-color: #fff3e0; border: 2px solid #ff9800; outline: none; cursor: pointer; padding: 6px 12px; transition: 0.3s; border-radius: 6px; font-size: 12px; }
.metacluster-button:hover { background-color: #ffe0b2; }
.metacluster-button.active { background-color: #ff9800; color: white; }
.content-area { border: 2px solid #2196F3; border-radius: 8px; padding: 20px; background-color: #ffffff; min-height: 400px; }
.response-info { margin-bottom: 15px; padding: 10px; background-color: #e3f2fd; border-radius: 4px; border-left: 4px solid #2196F3; }
.cluster-info { margin-bottom: 15px; padding: 10px; background-color: #fff3e0; border-radius: 4px; border-left: 4px solid #ff9800; }
.legend { margin-bottom: 15px; padding: 10px; background-color: #f9f9f9; border-radius: 4px; border: 1px solid #ddd; }
.legend-item { display: inline-block; margin-right: 15px; margin-bottom: 5px; }
.legend-color { display: inline-block; width: 20px; height: 15px; margin-right: 5px; border: 1px solid #333; vertical-align: middle; }
.text-content { font-family: monospace; font-size: 14px; line-height: 1.8; }
</style>
"""
    )

    html_parts.append(
        f"""
<script>
let currentResponse = 0;
let currentMetaCluster = {unique_meta_clusters[0]};
function selectResponse(responseId) {{
    currentResponse = responseId;
    document.querySelectorAll('.response-button').forEach(btn => btn.classList.remove('active'));
    document.getElementById('response-btn-' + responseId).classList.add('active');
    updateContent();
}}
function selectMetaCluster(metaClusterId) {{
    currentMetaCluster = metaClusterId;
    document.querySelectorAll('.metacluster-button').forEach(btn => btn.classList.remove('active'));
    document.getElementById('metacluster-btn-' + metaClusterId).classList.add('active');
    updateContent();
}}
function updateContent() {{
    document.querySelectorAll('[id^="content-\"]').forEach(div => div.style.display = 'none');
    const contentId = 'content-' + currentResponse + '-' + currentMetaCluster;
    const contentDiv = document.getElementById(contentId);
    if (contentDiv) {{ contentDiv.style.display = 'block'; }}
}}
</script>
"""
    )

    html_parts.append('<div class="control-container">')
    html_parts.append('<div class="control-section">')
    html_parts.append('<div class="control-label">Select Response:</div>')
    html_parts.append('<div class="response-buttons">')
    for response_idx in range(n_responses):
        active_class = "active" if response_idx == 0 else ""
        html_parts.append(f'<button id="response-btn-{response_idx}" class="response-button {active_class}" onclick="selectResponse({response_idx})">{response_names[response_idx]}</button>')
    html_parts.append('</div></div>')

    html_parts.append('<div class="control-section">')
    html_parts.append('<div class="control-label">Select Meta-Cluster:</div>')
    html_parts.append('<div class="metacluster-buttons">')
    for i, meta_cluster_id in enumerate(unique_meta_clusters):
        active_class = "active" if i == 0 else ""
        html_parts.append(f'<button id="metacluster-btn-{meta_cluster_id}" class="metacluster-button {active_class}" onclick="selectMetaCluster({meta_cluster_id})">Meta-Cluster {meta_cluster_id}</button>')
    html_parts.append('</div></div>')
    html_parts.append('</div>')  # close control container

    html_parts.append('<div class="content-area">')

    for response_idx in range(n_responses):
        labels = labels_list[response_idx]
        detokenized = detokenized_list[response_idx]
        token_meta_clusters = [meta_clusters[cluster_id] for cluster_id in labels]
        for highlight_meta_cluster in unique_meta_clusters:
            is_default = (response_idx == 0 and highlight_meta_cluster == unique_meta_clusters[0])
            display_style = "block" if is_default else "none"
            content_id = f'content-{response_idx}-{highlight_meta_cluster}'
            html_parts.append(f'<div id="{content_id}" style="display: {display_style};">')
            meta = response_meta[response_idx] if response_meta else {}
            prompt_snippet = ''
            if meta.get('prompt'):
                # Truncate long prompts for compact display
                p = str(meta['prompt']).strip().replace('\n', ' ')
                if len(p) > 160:
                    p = p[:157] + '...'
                prompt_snippet = f'<br><span style="font-size:12px; color:#333;"><em>Prompt:</em> {p}</span>'
            correctness_line = ''
            if 'correctness' in meta:
                status = meta['correctness']
                color = '#2e7d32' if status == 'correct' else '#c62828'
                correctness_line = f'<br><span style="font-size:12px; color:{color};"><em>Correctness:</em> {status}</span>'
            elif 'ground_truth' in meta:
                gt = meta['ground_truth']
                correctness_line = f'<br><span style="font-size:12px; color:#555;"><em>Ground Truth:</em> {gt}</span>'
            html_parts.append(
                f'<div class="response-info"><strong>{response_names[response_idx]}</strong> - {len(detokenized)} tokens across {n_meta_clusters} meta-clusters'
                f'{prompt_snippet}{correctness_line}</div>'
            )
            cluster_colors = generate_colors_for_metacluster(highlight_meta_cluster)
            meta_cluster_count = np.sum(np.array(token_meta_clusters) == highlight_meta_cluster)
            percentage = (meta_cluster_count / len(token_meta_clusters)) * 100
            clusters_in_meta = [i for i, meta in enumerate(meta_clusters) if meta == highlight_meta_cluster]
            html_parts.append('<div class="cluster-info">')
            html_parts.append(f'<strong>Meta-Cluster {highlight_meta_cluster}</strong> - {meta_cluster_count} tokens ({percentage:.1f}% of total)')
            html_parts.append(f'<br>Contains clusters: {", ".join(map(str, clusters_in_meta))}')
            html_parts.append('</div>')
            if len(cluster_colors) > 1:
                html_parts.append('<div class="legend"><strong>Cluster Colors:</strong><br>')
                for cluster_id in sorted(cluster_colors.keys()):
                    cluster_count = np.sum(labels == cluster_id)
                    html_parts.append('<div class="legend-item">')
                    html_parts.append(f'<span class="legend-color" style="background-color: {cluster_colors[cluster_id]};"></span>')
                    html_parts.append(f'Cluster {cluster_id} ({cluster_count} tokens)')
                    html_parts.append('</div>')
                html_parts.append('</div>')
            html_parts.append('<div class="text-content">')
            pending_newline = False
            for token, cluster_id, token_meta_cluster in zip(detokenized, labels, token_meta_clusters):
                # Detect tokens composed solely of one or more newline characters.
                # Previous implementation incorrectly treated ANY token without '\n' as newline due to empty all() input.
                if token and token.strip('\n') == '':  # all chars are '\n'
                    pending_newline = True
                    # Visual placeholder spans indicating explicit newline tokens
                    count = token.count('\n') or 1
                    for _ in range(count):
                        html_parts.append("<span style='background-color: #f0f0f0; color: #555; padding: 2px 3px; margin: 1px; border-radius: 3px; border: 1px solid #ccc;' title='Newline token'>\\n</span>")
                    continue
                if pending_newline:
                    # Insert a single actual line break then reset (collapsing multiple blank lines visually)
                    html_parts.append('<br/>')
                    pending_newline = False
                escaped_token = token.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                if token_meta_cluster == highlight_meta_cluster:
                    bg_color = cluster_colors[cluster_id]
                    border_color = '#333'
                    title_text = f'Meta-cluster {highlight_meta_cluster}, Cluster {cluster_id}'
                else:
                    bg_color = '#FFFFFF'
                    border_color = '#ddd'
                    title_text = f'Meta-cluster {token_meta_cluster}, Cluster {cluster_id}'
                html_parts.append(f"<span style='background-color: {bg_color}; color: black; padding: 2px 3px; margin: 1px; border-radius: 3px; border: 1px solid {border_color};' title='{title_text}'>{escaped_token}</span>")
            if pending_newline:
                html_parts.append('<br/>')
            html_parts.append('</div>')  # text-content
            html_parts.append('</div>')  # content div
    html_parts.append('</div>')  # content area

    html = ''.join(html_parts)
    if display_inline:
        try:
            display(HTML(html))  # type: ignore
        except Exception:
            pass
    if return_html:
        return html
    return None


def plot_meta_cluster_group_counts(
    meta_cluster_labels_sequences: Sequence[np.ndarray],
    n_metaclusters: int,
    group_split_index: int,
    ax: Optional[plt.Axes] = None,
    labels: Sequence[str] = ("Group A", "Group B"),
):
    """Replicate the line plot comparing meta-cluster proportions between two groups.

    Args:
        meta_cluster_labels_sequences: list of arrays, each token meta-cluster labels for a sequence
        n_metaclusters: total number of meta-clusters
        group_split_index: index where second group starts (e.g., 3 for first 3 vs remaining)
        ax: optional Matplotlib Axes
        labels: legend labels for the two groups
    Returns:
        ax used for plotting
    """
    if ax is None:
        fig, ax = plt.subplots()
    counts = np.zeros((len(meta_cluster_labels_sequences), n_metaclusters), dtype=float)
    for i, seq in enumerate(meta_cluster_labels_sequences):
        for j in range(n_metaclusters):
            counts[i, j] = np.sum(seq == j)
    group_a = counts[:group_split_index]
    group_b = counts[group_split_index:]
    a_norm = group_a.mean(axis=0) / group_a.mean(axis=0).sum()
    b_norm = group_b.mean(axis=0) / group_b.mean(axis=0).sum()
    ax.plot(a_norm, label=labels[0])
    ax.plot(b_norm, label=labels[1])
    ax.set_xlabel("Meta-Cluster")
    ax.set_ylabel("Proportion")
    ax.legend()
    ax.set_title("Meta-Cluster Proportion Comparison")
    return ax


if __name__ == "__main__":  # minimal smoke example
    # Generate dummy data for quick manual validation
    rng = np.random.default_rng(0)
    meta_map = np.array([0, 1, 0, 1, 2, 2])  # cluster -> meta
    labels_list = [rng.integers(0, len(meta_map), size=50) for _ in range(2)]
    detok = [[f"tok{i}" for i in range(len(lab))] for lab in labels_list]
    print("Generating HTML (only visible in notebook environment)...")
    try:
        print_metacluster_tabs(labels_list, meta_map, detok)
    except Exception as e:
        print(f"HTML display skipped: {e}")
    meta_sequences = [meta_map[lab] for lab in labels_list]
    plot_meta_cluster_group_counts(meta_sequences, n_metaclusters=3, group_split_index=1)
    plt.show()
