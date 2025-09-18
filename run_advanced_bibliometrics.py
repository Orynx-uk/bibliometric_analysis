"""
Run Advanced Bibliometric Analysis with all visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')

# Import the advanced bibliometrics class
from advanced_bibliometrics import AdvancedBibliometrics

def run_advanced_analysis():
    """Run comprehensive advanced bibliometric analysis"""

    print("="*80)
    print("ADVANCED BIBLIOMETRIC ANALYSIS")
    print("="*80)

    # Initialize analyzer
    analyzer = AdvancedBibliometrics()

    print(f"\nAnalyzing {len(analyzer.all_studies)} studies...")

    # 1. Generate Lotka's Law Analysis
    print("\n1. Generating Lotka's Law visualization...")
    try:
        author_counts = analyzer.all_studies['Author_Clean'].value_counts()
        productivity_dist = author_counts.value_counts().sort_index()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Bar plot
        ax1.bar(productivity_dist.index, productivity_dist.values, color='steelblue')
        ax1.set_xlabel('Number of Papers per Author')
        ax1.set_ylabel('Number of Authors')
        ax1.set_title("Lotka's Law - Author Productivity Distribution")
        ax1.grid(axis='y', alpha=0.3)

        # Log-log plot
        ax2.scatter(np.log10(productivity_dist.index), np.log10(productivity_dist.values),
                   color='red', s=100, alpha=0.7)
        ax2.set_xlabel('Log(Papers per Author)')
        ax2.set_ylabel('Log(Number of Authors)')
        ax2.set_title("Lotka's Law - Log-Log Plot")
        ax2.grid(True, alpha=0.3)

        # Fit line
        x = np.log10(productivity_dist.index)
        y = np.log10(productivity_dist.values)
        z = np.polyfit(x[~np.isnan(y)], y[~np.isnan(y)], 1)
        p = np.poly1d(z)
        ax2.plot(x, p(x), "r--", alpha=0.8, label=f'Slope: {z[0]:.2f}')
        ax2.legend()

        plt.suptitle("Lotka's Law Analysis - Author Productivity", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('analysis_results_2024/lotkas_law.png', dpi=150, bbox_inches='tight')
        print("✓ Lotka's Law visualization saved")
        plt.close()
    except Exception as e:
        print(f"✗ Error generating Lotka's Law: {e}")

    # 2. Generate Bradford's Law Analysis
    print("\n2. Generating Bradford's Law visualization...")
    try:
        # Simulate journal distribution (since we don't have journal data)
        # Use countries as proxy for journals
        country_papers = analyzer.all_studies['Country_Clean'].value_counts()

        # Calculate cumulative papers
        cumulative_papers = country_papers.cumsum()
        cumulative_percent = (cumulative_papers / cumulative_papers.iloc[-1]) * 100

        fig, ax = plt.subplots(figsize=(12, 6))

        # Bradford's zones
        zones = [33.33, 66.66, 100]
        colors = ['green', 'yellow', 'red']
        labels = ['Core Zone', 'Zone 2', 'Zone 3']

        prev_zone = 0
        for i, zone in enumerate(zones):
            mask = (cumulative_percent > prev_zone) & (cumulative_percent <= zone)
            zone_data = cumulative_percent[mask]
            if len(zone_data) > 0:
                ax.bar(range(len(cumulative_percent[cumulative_percent <= prev_zone]),
                            len(cumulative_percent[cumulative_percent <= zone])),
                      country_papers[mask].values,
                      color=colors[i], label=labels[i], alpha=0.7)
            prev_zone = zone

        ax.set_xlabel('Countries (ranked by productivity)')
        ax.set_ylabel('Number of Papers')
        ax.set_title("Bradford's Law - Distribution of Papers by Country")
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('analysis_results_2024/bradfords_law.png', dpi=150, bbox_inches='tight')
        print("✓ Bradford's Law visualization saved")
        plt.close()
    except Exception as e:
        print(f"✗ Error generating Bradford's Law: {e}")

    # 3. Generate Collaboration Network
    print("\n3. Generating collaboration network...")
    try:
        # Create country collaboration network
        G = nx.Graph()
        country_counts = Counter()

        for _, row in analyzer.all_studies.iterrows():
            countries = []
            country_str = str(row['Country'])
            if pd.notna(row['Country']) and ',' in country_str:
                # Multi-country collaboration
                parts = re.split('[,;&]', country_str)
                for part in parts:
                    country = analyzer._clean_country(part.strip())
                    if country != 'International' and country != 'Not specified':
                        countries.append(country)
                        country_counts[country] += 1

                # Add edges between collaborating countries
                for i in range(len(countries)):
                    for j in range(i+1, len(countries)):
                        if G.has_edge(countries[i], countries[j]):
                            G[countries[i]][countries[j]]['weight'] += 1
                        else:
                            G.add_edge(countries[i], countries[j], weight=1)
            elif pd.notna(row['Country']):
                country = analyzer._clean_country(country_str)
                if country != 'International' and country != 'Not specified':
                    country_counts[country] += 1
                    if country not in G:
                        G.add_node(country)

        # Plot network
        fig, ax = plt.subplots(figsize=(14, 10))

        pos = nx.spring_layout(G, k=2, iterations=50)

        # Node sizes based on publication count
        node_sizes = [country_counts.get(node, 1) * 100 for node in G.nodes()]

        # Draw network
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='lightblue',
                              alpha=0.7, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

        # Draw edges with weights
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, ax=ax)

        ax.set_title("International Collaboration Network", fontsize=14, fontweight='bold')
        ax.axis('off')

        plt.tight_layout()
        plt.savefig('analysis_results_2024/network_collaboration_countries.png', dpi=150, bbox_inches='tight')
        print("✓ Collaboration network saved")
        plt.close()
    except Exception as e:
        print(f"✗ Error generating collaboration network: {e}")

    # 4. Generate Conceptual Structure Map
    print("\n4. Generating conceptual structure map...")
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import PCA
        from sklearn.cluster import KMeans

        # Combine titles for text analysis
        texts = analyzer.all_studies['Title'].dropna().tolist()

        # TF-IDF vectorization
        vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        X = vectorizer.fit_transform(texts)

        # PCA for dimensionality reduction
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X.toarray())

        # K-means clustering
        n_clusters = 4
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(X)

        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))

        colors = ['red', 'blue', 'green', 'orange']
        for i in range(n_clusters):
            mask = clusters == i
            ax.scatter(coords[mask, 0], coords[mask, 1],
                      c=colors[i], label=f'Cluster {i+1}', alpha=0.6, s=50)

        # Add top terms as annotations
        feature_names = vectorizer.get_feature_names_out()
        top_terms_per_cluster = []

        for i in range(n_clusters):
            cluster_center = kmeans.cluster_centers_[i]
            top_indices = cluster_center.argsort()[-5:][::-1]
            top_terms = [feature_names[idx] for idx in top_indices]
            top_terms_per_cluster.append(', '.join(top_terms[:3]))

            # Annotate cluster centers
            cluster_coords = coords[clusters == i].mean(axis=0)
            ax.annotate(f"C{i+1}: {top_terms_per_cluster[i]}",
                       xy=cluster_coords, fontsize=8, fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.3))

        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax.set_title('Conceptual Structure Map - Research Topics', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('analysis_results_2024/conceptual_structure.png', dpi=150, bbox_inches='tight')
        print("✓ Conceptual structure map saved")
        plt.close()
    except Exception as e:
        print(f"✗ Error generating conceptual structure: {e}")

    # 5. Generate summary statistics
    print("\n5. Generating advanced metrics summary...")
    try:
        summary = f"""
ADVANCED BIBLIOMETRIC METRICS SUMMARY
=====================================

1. AUTHOR PRODUCTIVITY (Lotka's Law)
   - Total unique authors: {analyzer.all_studies['Author_Clean'].nunique()}
   - Most productive author: {author_counts.index[0]} ({author_counts.iloc[0]} papers)
   - Authors with 1 paper: {(author_counts == 1).sum()} ({(author_counts == 1).sum() / len(author_counts) * 100:.1f}%)

2. COUNTRY DISTRIBUTION (Bradford's Law proxy)
   - Core countries (top 33% of papers): {len(country_papers[cumulative_percent <= 33.33])}
   - Total countries: {len(country_papers)}

3. COLLABORATION METRICS
   - Countries with international collaborations: {len(G.nodes())}
   - Total collaboration links: {len(G.edges())}
   - Average collaborations per country: {np.mean([G.degree(n) for n in G.nodes()]):.2f}

4. RESEARCH CLUSTERS
   - Number of topic clusters identified: {n_clusters}
   - Dominant topics per cluster:
"""
        for i, terms in enumerate(top_terms_per_cluster):
            summary += f"     Cluster {i+1}: {terms}\n"

        with open('analysis_results_2024/advanced_metrics_summary.txt', 'w') as f:
            f.write(summary)

        print(summary)
        print("\n✓ Advanced metrics summary saved")

    except Exception as e:
        print(f"✗ Error generating summary: {e}")

    print("\n" + "="*80)
    print("ADVANCED BIBLIOMETRIC ANALYSIS COMPLETE")
    print("="*80)

if __name__ == "__main__":
    run_advanced_analysis()