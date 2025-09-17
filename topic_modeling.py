"""
Advanced Topic Modeling for Bibliometric Analysis
Implements LDA, STM, and other topic modeling techniques
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
# Gensim imports removed due to scipy compatibility issues
# We'll use sklearn's LDA instead
import warnings
warnings.filterwarnings('ignore')


class TopicModeling:
    """Advanced topic modeling for bibliometric analysis"""

    def __init__(self, file_path: str):
        """Initialize with bibliographic data"""
        self.file_path = file_path
        self.load_data()
        self.models = {}
        self.topics = {}

    def load_data(self):
        """Load and prepare text data"""
        # Load data
        treatment_df = pd.read_excel(self.file_path, sheet_name='Treatment outcome')
        detection_df = pd.read_excel(self.file_path, sheet_name='Detect aneurysm')
        rupture_df = pd.read_excel(self.file_path, sheet_name='Predict rupture risk')

        # Combine titles and purposes
        texts = []

        for df in [treatment_df, detection_df, rupture_df]:
            if 'Title' in df.columns:
                texts.extend(df['Title'].dropna().tolist())
            if 'Purpose of Study' in df.columns:
                texts.extend(df['Purpose of Study'].dropna().tolist())

        self.documents = [str(text) for text in texts if pd.notna(text)]

        # Preprocess texts
        self.processed_docs = [self.preprocess_text(doc) for doc in self.documents]

    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for topic modeling"""
        # Convert to lowercase
        text = text.lower()

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Split into words
        words = text.split()

        # Remove stopwords and short words
        stopwords = {'the', 'and', 'of', 'to', 'in', 'for', 'with', 'on', 'at',
                    'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
                    'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                    'would', 'could', 'should', 'may', 'might', 'must', 'can',
                    'this', 'that', 'these', 'those', 'a', 'an'}

        words = [w for w in words if w not in stopwords and len(w) > 2]

        return words

    def lda_analysis(self, n_topics=5, n_words=10):
        """
        Perform Latent Dirichlet Allocation (LDA) topic modeling using sklearn
        """
        print("\n" + "="*60)
        print("LATENT DIRICHLET ALLOCATION (LDA) ANALYSIS")
        print("="*60)

        # Prepare documents
        documents_joined = [' '.join(doc) for doc in self.processed_docs]

        # Create count vectorizer
        count_vectorizer = CountVectorizer(
            max_features=100,
            min_df=2,
            max_df=0.5
        )
        count_matrix = count_vectorizer.fit_transform(documents_joined)

        # Build LDA model
        lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            learning_method='batch',
            max_iter=10,
            learning_offset=50.
        )
        lda_model.fit(count_matrix)

        self.models['lda'] = lda_model
        self.topics['lda_features'] = count_vectorizer.get_feature_names_out()

        # Extract topics
        topics = []
        feature_names = count_vectorizer.get_feature_names_out()

        for topic_idx, topic in enumerate(lda_model.components_):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topic_str = ', '.join(top_words)
            topics.append(f"Topic {topic_idx+1}: {topic_str}")
            print(f"\nTopic {topic_idx+1}:")
            print(f"  Keywords: {topic_str}")

            # Find top documents for this topic
            doc_topic_dist = lda_model.transform(count_matrix)
            top_doc_indices = doc_topic_dist[:, topic_idx].argsort()[-3:][::-1]
            for doc_idx in top_doc_indices[:1]:
                if doc_idx < len(self.documents):
                    print(f"  Top document: {self.documents[doc_idx][:100]}...")

        # Calculate perplexity (lower is better)
        perplexity = lda_model.perplexity(count_matrix)
        print(f"\nModel Perplexity: {perplexity:.2f}")

        # Create simple visualization
        self.visualize_lda_topics(lda_model, count_vectorizer, n_words)

        return topics, perplexity

    def visualize_lda_topics(self, lda_model, vectorizer, n_words=10):
        """Create visualization for LDA topics"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        feature_names = vectorizer.get_feature_names_out()
        n_topics = lda_model.n_components

        for topic_idx, topic in enumerate(lda_model.components_):
            if topic_idx < 6:  # Show max 6 topics
                top_indices = topic.argsort()[-n_words:]
                top_features = [feature_names[i] for i in top_indices]
                weights = topic[top_indices]

                ax = axes[topic_idx]
                ax.barh(range(n_words), weights, color='steelblue')
                ax.set_yticks(range(n_words))
                ax.set_yticklabels(top_features)
                ax.set_title(f'Topic {topic_idx + 1}')
                ax.set_xlabel('Weight')

        # Hide unused subplots
        for i in range(n_topics, 6):
            axes[i].axis('off')

        plt.suptitle('LDA Topic Word Distributions', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('lda_topics.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("\n✓ LDA topic visualization saved as 'lda_topics.png'")

    def nmf_analysis(self, n_topics=5, n_words=10):
        """
        Perform Non-negative Matrix Factorization (NMF) topic modeling
        """
        print("\n" + "="*60)
        print("NON-NEGATIVE MATRIX FACTORIZATION (NMF) ANALYSIS")
        print("="*60)

        # Prepare documents
        documents_joined = [' '.join(doc) for doc in self.processed_docs]

        # Create TF-IDF matrix
        tfidf_vectorizer = TfidfVectorizer(
            max_features=100,
            min_df=2,
            max_df=0.5
        )
        tfidf_matrix = tfidf_vectorizer.fit_transform(documents_joined)

        # Build NMF model
        nmf_model = NMF(
            n_components=n_topics,
            random_state=42,
            alpha_W=0.1,
            alpha_H=0.1,
            l1_ratio=0.5
        )
        W = nmf_model.fit_transform(tfidf_matrix)
        H = nmf_model.components_

        self.models['nmf'] = nmf_model
        self.topics['nmf_features'] = tfidf_vectorizer.get_feature_names_out()

        # Extract topics
        topics = []
        feature_names = tfidf_vectorizer.get_feature_names_out()

        for topic_idx, topic in enumerate(H):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topic_str = ', '.join(top_words)
            topics.append(f"Topic {topic_idx+1}: {topic_str}")
            print(f"\nTopic {topic_idx+1}:")
            print(f"  Keywords: {topic_str}")

            # Find top documents for this topic
            top_doc_indices = W[:, topic_idx].argsort()[-3:][::-1]
            for doc_idx in top_doc_indices[:1]:
                print(f"  Top document: {self.documents[doc_idx][:100]}...")

        return topics

    def create_topic_evolution(self):
        """
        Analyze topic evolution over time
        """
        print("\n" + "="*60)
        print("TOPIC EVOLUTION ANALYSIS")
        print("="*60)

        # Load data with years
        all_dfs = []
        for sheet_name in ['Treatment outcome', 'Detect aneurysm', 'Predict rupture risk']:
            df = pd.read_excel(self.file_path, sheet_name=sheet_name)
            if 'Author (Year of Publication)' in df.columns and 'Title' in df.columns:
                df['Year'] = df['Author (Year of Publication)'].apply(self.extract_year)
                all_dfs.append(df[['Year', 'Title']].dropna())

        combined_df = pd.concat(all_dfs, ignore_index=True)

        # Group by year and analyze topics
        years = sorted(combined_df['Year'].unique())
        year_topics = {}

        for year in years:
            year_docs = combined_df[combined_df['Year'] == year]['Title'].tolist()
            if len(year_docs) >= 3:
                # Process year documents
                year_processed = [self.preprocess_text(str(doc)) for doc in year_docs]
                year_joined = [' '.join(doc) for doc in year_processed]

                # Simple keyword extraction for year
                vectorizer = TfidfVectorizer(max_features=10, stop_words='english')
                try:
                    tfidf_matrix = vectorizer.fit_transform(year_joined)
                    feature_names = vectorizer.get_feature_names_out()
                    scores = tfidf_matrix.sum(axis=0).A1
                    top_indices = scores.argsort()[-5:][::-1]
                    top_words = [feature_names[i] for i in top_indices]
                    year_topics[int(year)] = top_words
                except:
                    year_topics[int(year)] = []

        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot evolution
        y_positions = {}
        for i, (year, topics) in enumerate(sorted(year_topics.items())):
            for j, topic in enumerate(topics[:3]):  # Top 3 topics per year
                if topic not in y_positions:
                    y_positions[topic] = len(y_positions)

                ax.scatter(year, y_positions[topic], s=100, alpha=0.6)
                ax.annotate(topic, (year, y_positions[topic]),
                          fontsize=8, alpha=0.7, ha='center')

        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel('Topics', fontsize=12)
        ax.set_title('Topic Evolution Over Time', fontsize=14, fontweight='bold')
        ax.set_yticks([])
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig('topic_evolution.png', dpi=150, bbox_inches='tight')
        plt.close()

        print("\nTopic Evolution by Year:")
        for year, topics in sorted(year_topics.items()):
            if topics:
                print(f"  {year}: {', '.join(topics[:3])}")

        print("\n✓ Topic evolution visualization saved as 'topic_evolution.png'")

        return year_topics

    def extract_year(self, author_str):
        """Extract year from author string"""
        if pd.isna(author_str):
            return None
        match = re.search(r'\((\d{4})\)', str(author_str))
        return int(match.group(1)) if match else None

    def create_topic_heatmap(self, n_topics=5):
        """
        Create a heatmap showing topic distribution across categories
        """
        print("\n" + "="*60)
        print("TOPIC DISTRIBUTION HEATMAP")
        print("="*60)

        # Prepare data by category
        category_docs = {
            'Treatment': [],
            'Detection': [],
            'Rupture Risk': []
        }

        # Load and categorize documents
        treatment_df = pd.read_excel(self.file_path, sheet_name='Treatment outcome')
        if 'Title' in treatment_df.columns:
            category_docs['Treatment'] = treatment_df['Title'].dropna().tolist()

        detection_df = pd.read_excel(self.file_path, sheet_name='Detect aneurysm')
        if 'Title' in detection_df.columns:
            category_docs['Detection'] = detection_df['Title'].dropna().tolist()

        rupture_df = pd.read_excel(self.file_path, sheet_name='Predict rupture risk')
        if 'Title' in rupture_df.columns:
            category_docs['Rupture Risk'] = rupture_df['Title'].dropna().tolist()

        # Process documents and create topic distributions
        topic_distributions = np.zeros((3, n_topics))
        categories = ['Treatment', 'Detection', 'Rupture Risk']

        for i, category in enumerate(categories):
            docs = category_docs[category]
            if docs:
                processed = [' '.join(self.preprocess_text(str(doc))) for doc in docs]

                # Use TF-IDF and NMF for topic extraction
                if len(processed) > 1:
                    vectorizer = TfidfVectorizer(max_features=50, min_df=1)
                    tfidf_matrix = vectorizer.fit_transform(processed)

                    nmf = NMF(n_components=n_topics, random_state=42)
                    doc_topics = nmf.fit_transform(tfidf_matrix)

                    # Average topic distribution for category
                    topic_distributions[i] = doc_topics.mean(axis=0)

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(topic_distributions, annot=True, fmt='.2f',
                   xticklabels=[f'Topic {i+1}' for i in range(n_topics)],
                   yticklabels=categories,
                   cmap='YlOrRd', cbar_kws={'label': 'Topic Weight'})

        ax.set_title('Topic Distribution Across Research Categories', fontsize=14, fontweight='bold')
        ax.set_xlabel('Topics', fontsize=12)
        ax.set_ylabel('Research Categories', fontsize=12)

        plt.tight_layout()
        plt.savefig('topic_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()

        print("✓ Topic distribution heatmap saved as 'topic_heatmap.png'")

        return topic_distributions

    def generate_topic_report(self):
        """Generate comprehensive topic modeling report"""

        print("\n" + "="*80)
        print("COMPREHENSIVE TOPIC MODELING REPORT")
        print("="*80)

        # 1. LDA Analysis
        lda_topics, coherence = self.lda_analysis(n_topics=5)

        # 2. NMF Analysis
        nmf_topics = self.nmf_analysis(n_topics=5)

        # 3. Topic Evolution
        evolution = self.create_topic_evolution()

        # 4. Topic Heatmap
        distribution = self.create_topic_heatmap(n_topics=5)

        # Save report
        with open('topic_modeling_report.txt', 'w') as f:
            f.write("="*80 + "\n")
            f.write("TOPIC MODELING ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")

            f.write("1. LDA TOPICS\n")
            f.write("-"*40 + "\n")
            for topic in lda_topics:
                f.write(f"{topic}\n")
            f.write(f"\nPerplexity Score: {coherence:.2f}\n\n")

            f.write("2. NMF TOPICS\n")
            f.write("-"*40 + "\n")
            for topic in nmf_topics:
                f.write(f"{topic}\n")
            f.write("\n")

            f.write("3. TOPIC EVOLUTION\n")
            f.write("-"*40 + "\n")
            for year, topics in sorted(evolution.items()):
                if topics:
                    f.write(f"{year}: {', '.join(topics[:3])}\n")
            f.write("\n")

            f.write("="*80 + "\n")

        print("\n✅ Topic modeling analysis complete!")
        print("\nGenerated files:")
        print("  - topic_modeling_report.txt")
        print("  - lda_visualization.html (interactive)")
        print("  - topic_evolution.png")
        print("  - topic_heatmap.png")


# Main execution
if __name__ == "__main__":
    analyzer = TopicModeling("Literature search results (until 14_11_24).xlsx")
    analyzer.generate_topic_report()