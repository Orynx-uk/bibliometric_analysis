"""
Run Topic Modeling Analysis on Updated Dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import warnings
warnings.filterwarnings('ignore')

def run_topic_modeling():
    """Run comprehensive topic modeling analysis"""

    print("="*80)
    print("TOPIC MODELING ANALYSIS")
    print("="*80)

    # Load data
    file_path = "Literature search results (updated 21_11_24).xlsx"
    treatment_df = pd.read_excel(file_path, sheet_name='Treatment outcome')
    detection_df = pd.read_excel(file_path, sheet_name='Detect aneurysm')
    rupture_df = pd.read_excel(file_path, sheet_name='Predict rupture risk')

    # Combine all studies
    all_studies = pd.concat([
        treatment_df.assign(Category='Treatment'),
        detection_df.assign(Category='Detection'),
        rupture_df.assign(Category='Rupture Risk')
    ], ignore_index=True)

    print(f"Analyzing {len(all_studies)} studies...")

    # Extract year
    def extract_year(author_str):
        if pd.isna(author_str):
            return None
        import re
        match = re.search(r'\((\d{4})\)', str(author_str))
        return int(match.group(1)) if match else None

    all_studies['Year'] = all_studies['Author (Year of Publication)'].apply(extract_year)

    # Combine title and purpose for topic modeling
    all_studies['Text'] = all_studies['Title'].fillna('') + ' ' + all_studies['Purpose of Study'].fillna('')

    # Remove empty texts
    valid_texts = all_studies[all_studies['Text'].str.strip() != '']

    print(f"Valid texts for analysis: {len(valid_texts)}")

    # 1. Prepare text for LDA
    print("\n1. Performing LDA Topic Modeling...")

    # Vectorize text
    vectorizer = CountVectorizer(
        max_features=100,
        stop_words='english',
        max_df=0.8,
        min_df=2
    )

    doc_term_matrix = vectorizer.fit_transform(valid_texts['Text'])
    feature_names = vectorizer.get_feature_names_out()

    # LDA Topic Modeling
    n_topics = 5
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=10,
        learning_method='online'
    )

    lda_output = lda.fit_transform(doc_term_matrix)

    # Extract top words for each topic
    n_top_words = 10
    topics = []

    for topic_idx, topic in enumerate(lda.components_):
        top_words_idx = topic.argsort()[-n_top_words:][::-1]
        top_words = [feature_names[i] for i in top_words_idx]
        topics.append(top_words)
        print(f"\nTopic {topic_idx + 1}:")
        print(", ".join(top_words[:5]))

    # 2. Visualize Topics
    print("\n2. Creating topic visualizations...")

    # Topic distribution visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Plot 1: Topic word importance
    ax1 = axes[0, 0]
    for i, topic_words in enumerate(topics[:5]):
        y_pos = np.arange(len(topic_words[:5]))
        weights = lda.components_[i][np.argsort(lda.components_[i])[-5:][::-1]]
        ax1.barh(y_pos + i*0.15, weights, height=0.15, label=f'Topic {i+1}', alpha=0.7)

    ax1.set_yticks(y_pos + 0.3)
    ax1.set_yticklabels(topics[0][:5])
    ax1.set_xlabel('Word Weight')
    ax1.set_title('Top Words per Topic')
    ax1.legend(loc='best', fontsize=8)

    # Plot 2: Document-Topic Distribution
    ax2 = axes[0, 1]
    topic_proportions = lda_output.mean(axis=0)
    ax2.bar(range(1, n_topics + 1), topic_proportions, color='steelblue')
    ax2.set_xlabel('Topic')
    ax2.set_ylabel('Average Proportion')
    ax2.set_title('Overall Topic Distribution')
    ax2.set_xticks(range(1, n_topics + 1))

    # Plot 3: Topics by Category
    ax3 = axes[0, 2]
    valid_texts['Dominant_Topic'] = lda_output.argmax(axis=1)
    category_topic = valid_texts.groupby(['Category', 'Dominant_Topic']).size().unstack(fill_value=0)

    category_topic.plot(kind='bar', stacked=True, ax=ax3, colormap='viridis')
    ax3.set_xlabel('Research Category')
    ax3.set_ylabel('Number of Studies')
    ax3.set_title('Topic Distribution by Category')
    ax3.legend(title='Topic', labels=[f'T{i+1}' for i in range(n_topics)])
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')

    # Plot 4: Topic Evolution Over Time
    ax4 = axes[1, 0]
    year_topic = valid_texts.groupby(['Year', 'Dominant_Topic']).size().unstack(fill_value=0)

    for topic in range(n_topics):
        if topic in year_topic.columns:
            ax4.plot(year_topic.index, year_topic[topic], marker='o', label=f'Topic {topic+1}')

    ax4.set_xlabel('Year')
    ax4.set_ylabel('Number of Studies')
    ax4.set_title('Topic Evolution Over Time')
    ax4.legend(loc='best', fontsize=8)
    ax4.grid(True, alpha=0.3)

    # Plot 5: Topic Heatmap
    ax5 = axes[1, 1]
    topic_matrix = pd.DataFrame(lda_output[:20], columns=[f'Topic {i+1}' for i in range(n_topics)])
    sns.heatmap(topic_matrix.T, cmap='YlOrRd', cbar_kws={'label': 'Probability'},
                ax=ax5, xticklabels=False)
    ax5.set_title('Document-Topic Probability Heatmap (First 20 docs)')
    ax5.set_xlabel('Documents')
    ax5.set_ylabel('Topics')

    # Plot 6: Topic Coherence/Diversity
    ax6 = axes[1, 2]
    topic_terms = []
    for i in range(n_topics):
        terms = ', '.join(topics[i][:3])
        topic_terms.append(f"T{i+1}: {terms}")

    # Calculate topic diversity (unique terms per topic)
    unique_terms = [len(set(topics[i])) for i in range(n_topics)]
    ax6.bar(range(1, n_topics + 1), unique_terms, color='coral')
    ax6.set_xlabel('Topic')
    ax6.set_ylabel('Number of Unique Terms')
    ax6.set_title('Topic Term Diversity')
    ax6.set_xticks(range(1, n_topics + 1))

    plt.suptitle('Topic Modeling Analysis - Brain Aneurysm AI Research', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('analysis_results_2024/topic_modeling_analysis.png', dpi=150, bbox_inches='tight')
    print("✓ Topic modeling visualization saved")
    plt.close()

    # 3. Generate individual topic visualizations
    print("\n3. Generating detailed topic visualizations...")

    # Topic evolution line plot
    fig, ax = plt.subplots(figsize=(12, 6))
    year_topic_norm = year_topic.div(year_topic.sum(axis=1), axis=0)

    for topic in range(n_topics):
        if topic in year_topic_norm.columns:
            ax.plot(year_topic_norm.index, year_topic_norm[topic] * 100,
                   marker='o', linewidth=2, label=f'Topic {topic+1}')

    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Percentage of Studies (%)', fontsize=12)
    ax.set_title('Topic Evolution - Relative Proportions Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig('analysis_results_2024/topic_evolution.png', dpi=150, bbox_inches='tight')
    print("✓ Topic evolution plot saved")
    plt.close()

    # Topic correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))

    # Calculate topic correlations
    topic_corr = pd.DataFrame(lda_output, columns=[f'Topic {i+1}' for i in range(n_topics)]).corr()

    sns.heatmap(topic_corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={'label': 'Correlation'},
                ax=ax)
    ax.set_title('Topic Correlation Matrix', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('analysis_results_2024/topic_correlation.png', dpi=150, bbox_inches='tight')
    print("✓ Topic correlation matrix saved")
    plt.close()

    # 4. Generate topic summary report
    print("\n4. Generating topic modeling report...")

    report = """
TOPIC MODELING ANALYSIS REPORT
==============================

Dataset: Literature search results (updated 21_11_24).xlsx
Total Studies Analyzed: {}
Valid Texts for Topic Modeling: {}
Number of Topics: {}

TOPIC DESCRIPTIONS
==================

""".format(len(all_studies), len(valid_texts), n_topics)

    for i, topic_words in enumerate(topics):
        report += f"\nTopic {i+1}:\n"
        report += f"Top 10 words: {', '.join(topic_words)}\n"
        report += f"Studies in topic: {(valid_texts['Dominant_Topic'] == i).sum()}\n"
        report += f"Percentage: {(valid_texts['Dominant_Topic'] == i).sum() / len(valid_texts) * 100:.1f}%\n"

        # Find most representative studies for each topic
        topic_docs = valid_texts[valid_texts['Dominant_Topic'] == i].copy()
        topic_docs['Topic_Score'] = lda_output[valid_texts['Dominant_Topic'] == i, i]
        top_doc = topic_docs.nlargest(1, 'Topic_Score')

        if not top_doc.empty:
            report += f"Most representative study: {top_doc.iloc[0]['Title'][:100]}...\n"

    report += """

TOPIC DISTRIBUTION BY CATEGORY
===============================
"""

    for category in ['Treatment', 'Detection', 'Rupture Risk']:
        cat_data = valid_texts[valid_texts['Category'] == category]
        if len(cat_data) > 0:
            report += f"\n{category}:\n"
            topic_dist = cat_data['Dominant_Topic'].value_counts().sort_index()
            for topic_id, count in topic_dist.items():
                report += f"  Topic {topic_id + 1}: {count} studies ({count/len(cat_data)*100:.1f}%)\n"

    report += """

TEMPORAL TRENDS
===============
"""

    for year in sorted(valid_texts['Year'].dropna().unique()):
        year_data = valid_texts[valid_texts['Year'] == year]
        if len(year_data) > 0:
            dominant_topic = year_data['Dominant_Topic'].mode()[0]
            report += f"\n{int(year)}: Most dominant topic = Topic {dominant_topic + 1}\n"

    # Save report
    with open('analysis_results_2024/topic_modeling_report.txt', 'w') as f:
        f.write(report)

    print(report)
    print("\n✓ Topic modeling report saved")

    print("\n" + "="*80)
    print("TOPIC MODELING ANALYSIS COMPLETE")
    print("="*80)

if __name__ == "__main__":
    run_topic_modeling()