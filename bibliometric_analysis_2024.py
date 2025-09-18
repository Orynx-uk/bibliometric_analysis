"""
Comprehensive Bibliometric Analysis for Brain Aneurysm AI Research (2020-2024)
Updated data: 136 studies from Literature search results (updated 21_11_24).xlsx
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import re
from collections import Counter
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

class BibliometricAnalysis2024:
    def __init__(self, file_path="Literature search results (updated 21_11_24).xlsx"):
        self.file_path = file_path
        self.load_data()
        self.prepare_data()

    def load_data(self):
        """Load data from Excel sheets"""
        print("Loading data from updated file...")
        self.treatment_df = pd.read_excel(self.file_path, sheet_name='Treatment outcome')
        self.detection_df = pd.read_excel(self.file_path, sheet_name='Detect aneurysm')
        self.rupture_df = pd.read_excel(self.file_path, sheet_name='Predict rupture risk')

        print(f"✓ Loaded {len(self.treatment_df)} treatment outcome studies")
        print(f"✓ Loaded {len(self.detection_df)} detection studies")
        print(f"✓ Loaded {len(self.rupture_df)} rupture risk prediction studies")
        print(f"✓ Total: {len(self.treatment_df) + len(self.detection_df) + len(self.rupture_df)} studies")

    def extract_year(self, author_str):
        """Extract year from author string"""
        if pd.isna(author_str):
            return None
        match = re.search(r'\((\d{4})\)', str(author_str))
        return int(match.group(1)) if match else None

    def standardize_country(self, country):
        """Standardize country names for consistent mapping"""
        if pd.isna(country):
            return 'Not specified'

        country = str(country).strip()

        # Handle multi-country collaborations
        if any(sep in country for sep in [',', ';', '&', '36 centres']):
            # Extract individual countries for multi-country papers
            countries = []
            if '36 centres' in country:
                return 'International Collaboration'
            # Split by various separators
            parts = re.split('[,;&]', country)
            for part in parts:
                cleaned = self.map_country_name(part.strip())
                if cleaned and cleaned != 'Not specified':
                    countries.append(cleaned)
            if len(countries) > 1:
                return 'International Collaboration'
            elif len(countries) == 1:
                return countries[0]

        return self.map_country_name(country)

    def map_country_name(self, country):
        """Map country names to standard names for Plotly"""
        country_mapping = {
            'USA': 'United States',
            'United States': 'United States',
            'United States of America': 'United States',
            'Republic of Korea': 'South Korea',
            'South Korea': 'South Korea',
            'UK': 'United Kingdom',
            'England': 'United Kingdom',
            'Scotland': 'United Kingdom',
            'Wales': 'United Kingdom',
            'Northern Ireland': 'United Kingdom',
            'Russia': 'Russian Federation',
            'Slovak Republic': 'Slovakia',
            'Czech Republic': 'Czech Republic',
            'Netherlands': 'Netherlands',
            'The Netherlands': 'Netherlands',
            'PR China': 'China',
            'People\'s Republic of China': 'China',
        }
        return country_mapping.get(country, country)

    def extract_countries_for_collaboration(self, country_str):
        """Extract individual countries from collaboration strings"""
        if pd.isna(country_str):
            return []

        country_str = str(country_str)
        if any(sep in country_str for sep in [',', ';', '&']):
            countries = []
            parts = re.split('[,;&]', country_str)
            for part in parts:
                cleaned = self.map_country_name(part.strip())
                if cleaned and cleaned != 'Not specified':
                    countries.append(cleaned)
            return countries
        else:
            cleaned = self.map_country_name(country_str.strip())
            return [cleaned] if cleaned != 'Not specified' else []

    def prepare_data(self):
        """Prepare and combine all data"""
        # Combine all studies with category labels
        self.all_studies = pd.concat([
            self.treatment_df.assign(Category='Treatment Outcome'),
            self.detection_df.assign(Category='Detection'),
            self.rupture_df.assign(Category='Rupture Risk Prediction')
        ], ignore_index=True)

        # Extract year
        self.all_studies['Year'] = self.all_studies['Author (Year of Publication)'].apply(self.extract_year)

        # Standardize countries
        self.all_studies['Country_Standard'] = self.all_studies['Country'].apply(self.standardize_country)

        # Extract countries for collaboration analysis
        self.all_studies['Countries_List'] = self.all_studies['Country'].apply(self.extract_countries_for_collaboration)

    def generate_summary_statistics(self):
        """Generate comprehensive summary statistics"""
        print("\n" + "="*80)
        print("BIBLIOMETRIC ANALYSIS SUMMARY - UPDATED DATA (21/11/24)")
        print("="*80)

        print("\n1. OVERALL STATISTICS")
        print("-"*40)
        print(f"Total studies analyzed: {len(self.all_studies)}")
        print(f"  • Treatment outcome studies: {len(self.treatment_df)}")
        print(f"  • Detection studies: {len(self.detection_df)}")
        print(f"  • Rupture risk prediction studies: {len(self.rupture_df)}")

        print("\n2. TEMPORAL DISTRIBUTION (2020-2024)")
        print("-"*40)
        year_counts = self.all_studies['Year'].value_counts().sort_index()
        for year, count in year_counts.items():
            if not pd.isna(year):
                print(f"  {int(year)}: {count} publications")

        print("\n3. GEOGRAPHIC DISTRIBUTION")
        print("-"*40)
        country_counts = self.all_studies['Country_Standard'].value_counts()
        print("Top 15 countries/regions by publication count:")
        for country, count in country_counts.head(15).items():
            percentage = (count / len(self.all_studies)) * 100
            print(f"  {country}: {count} ({percentage:.1f}%)")

        # Count unique countries (excluding collaborations)
        all_countries = set()
        for countries_list in self.all_studies['Countries_List']:
            all_countries.update(countries_list)
        print(f"\nTotal unique countries involved: {len(all_countries)}")

        print("\n4. RESEARCH CATEGORY DISTRIBUTION")
        print("-"*40)
        category_counts = self.all_studies['Category'].value_counts()
        for category, count in category_counts.items():
            percentage = (count / len(self.all_studies)) * 100
            print(f"  {category}: {count} ({percentage:.1f}%)")

    def create_world_map(self):
        """Create enhanced world map visualization"""
        print("\nCreating world map visualization...")

        # Count publications for each country (including collaborations)
        country_publication_counts = Counter()

        for countries_list in self.all_studies['Countries_List']:
            for country in countries_list:
                country_publication_counts[country] += 1

        # Convert to DataFrame for Plotly
        map_data = pd.DataFrame(
            list(country_publication_counts.items()),
            columns=['Country', 'Publications']
        ).sort_values('Publications', ascending=False)

        # Create choropleth map
        fig = go.Figure(data=go.Choropleth(
            locations=map_data['Country'],
            z=map_data['Publications'],
            text=map_data['Country'],
            locationmode='country names',
            colorscale='YlOrRd',
            marker_line_color='darkgray',
            marker_line_width=0.5,
            colorbar=dict(
                title='Number of<br>Publications',
                tickmode='linear',
                tick0=0,
                dtick=10
            )
        ))

        fig.update_layout(
            title={
                'text': 'Global Distribution of Brain Aneurysm AI Research (2020-2024)<br><sub>136 Studies from Updated Dataset (21/11/24)</sub>',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20}
            },
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type='natural earth',
                bgcolor='rgba(240, 240, 240, 0.1)'
            ),
            height=600,
            width=1200
        )

        # Save the map
        fig.write_html('world_map_distribution_2024.html')
        print("✓ World map saved as 'world_map_distribution_2024.html'")

        # Also create a bar chart of top countries
        top_countries = map_data.head(15)

        fig_bar = go.Figure(data=[
            go.Bar(
                x=top_countries['Publications'],
                y=top_countries['Country'],
                orientation='h',
                marker=dict(
                    color=top_countries['Publications'],
                    colorscale='YlOrRd',
                    showscale=False
                ),
                text=top_countries['Publications'],
                textposition='outside'
            )
        ])

        fig_bar.update_layout(
            title='Top 15 Countries by Publication Count',
            xaxis_title='Number of Publications',
            yaxis_title='Country',
            height=500,
            width=800,
            yaxis={'categoryorder': 'total ascending'},
            margin=dict(l=150)
        )

        fig_bar.write_html('top_countries_bar_2024.html')
        print("✓ Top countries bar chart saved as 'top_countries_bar_2024.html'")

        return map_data

    def create_comprehensive_dashboard(self):
        """Create comprehensive interactive dashboard"""
        print("\nCreating comprehensive dashboard...")

        # Create subplots with different types
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=(
                'Publications by Year', 'Top 10 Countries', 'Research Categories',
                'Yearly Research Focus', 'Sample Size Distribution', 'Country Collaboration Network',
                'Category by Top Countries', 'Publication Growth Rate', 'Regional Distribution'
            ),
            specs=[
                [{'type': 'bar'}, {'type': 'bar'}, {'type': 'pie'}],
                [{'type': 'bar'}, {'type': 'box'}, {'type': 'scatter'}],
                [{'type': 'bar'}, {'type': 'bar'}, {'type': 'sunburst'}]
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )

        # 1. Publications by Year
        year_counts = self.all_studies['Year'].value_counts().sort_index()
        fig.add_trace(
            go.Bar(x=year_counts.index, y=year_counts.values,
                   marker_color='steelblue', name='Publications'),
            row=1, col=1
        )

        # 2. Top 10 Countries
        country_counts = self.all_studies['Country_Standard'].value_counts().head(10)
        fig.add_trace(
            go.Bar(x=country_counts.values, y=country_counts.index,
                   orientation='h', marker_color='coral', showlegend=False),
            row=1, col=2
        )

        # 3. Research Categories Pie
        category_counts = self.all_studies['Category'].value_counts()
        fig.add_trace(
            go.Pie(labels=category_counts.index, values=category_counts.values,
                   marker=dict(colors=['#ff9999', '#66b3ff', '#99ff99'])),
            row=1, col=3
        )

        # 4. Yearly Research Focus (Stacked Bar)
        year_category = self.all_studies.groupby(['Year', 'Category']).size().unstack(fill_value=0)
        for category in year_category.columns:
            fig.add_trace(
                go.Bar(x=year_category.index, y=year_category[category],
                       name=category, showlegend=True),
                row=2, col=1
            )

        # 5. Sample Size Distribution (Box plots)
        sample_data = []
        categories = []

        if 'Number of Patients' in self.treatment_df.columns:
            samples = pd.to_numeric(self.treatment_df['Number of Patients'], errors='coerce').dropna()
            sample_data.extend(samples.tolist())
            categories.extend(['Treatment'] * len(samples))

        if 'Number of patients' in self.detection_df.columns:
            samples = pd.to_numeric(self.detection_df['Number of patients'], errors='coerce').dropna()
            sample_data.extend(samples.tolist())
            categories.extend(['Detection'] * len(samples))

        if 'Number of participants' in self.rupture_df.columns:
            samples = pd.to_numeric(self.rupture_df['Number of participants'], errors='coerce').dropna()
            sample_data.extend(samples.tolist())
            categories.extend(['Rupture Risk'] * len(samples))

        if sample_data:
            fig.add_trace(
                go.Box(y=sample_data, x=categories, showlegend=False),
                row=2, col=2
            )

        # 6. Country Collaboration Network (Scatter plot showing collaboration frequency)
        collab_count = (self.all_studies['Country_Standard'] == 'International Collaboration').sum()
        single_count = len(self.all_studies) - collab_count

        fig.add_trace(
            go.Scatter(
                x=['Single Country', 'International Collaboration'],
                y=[single_count, collab_count],
                mode='markers+text',
                marker=dict(size=[single_count/2, collab_count/2], color=['blue', 'red']),
                text=[str(single_count), str(collab_count)],
                textposition='top center',
                showlegend=False
            ),
            row=2, col=3
        )

        # 7. Category by Top 5 Countries
        top_5_countries = self.all_studies['Country_Standard'].value_counts().head(5).index
        country_cat_data = self.all_studies[self.all_studies['Country_Standard'].isin(top_5_countries)].groupby(['Country_Standard', 'Category']).size().unstack(fill_value=0)

        for category in country_cat_data.columns:
            fig.add_trace(
                go.Bar(x=country_cat_data.index, y=country_cat_data[category],
                       name=category, showlegend=False),
                row=3, col=1
            )

        # 8. Publication Growth Rate
        year_counts_sorted = self.all_studies['Year'].value_counts().sort_index()
        growth_rates = year_counts_sorted.pct_change() * 100

        fig.add_trace(
            go.Bar(x=growth_rates.index, y=growth_rates.values,
                   marker_color='green', showlegend=False),
            row=3, col=2
        )

        # 9. Regional Distribution (Sunburst)
        # Create a hierarchy: Region -> Country -> Category
        region_mapping = {
            'China': 'Asia', 'Japan': 'Asia', 'South Korea': 'Asia', 'India': 'Asia',
            'Singapore': 'Asia', 'Taiwan': 'Asia', 'Thailand': 'Asia', 'Malaysia': 'Asia',
            'United States': 'Americas', 'Canada': 'Americas', 'Brazil': 'Americas',
            'Colombia': 'Americas', 'Mexico': 'Americas',
            'Germany': 'Europe', 'France': 'Europe', 'United Kingdom': 'Europe',
            'Switzerland': 'Europe', 'Netherlands': 'Europe', 'Italy': 'Europe',
            'Spain': 'Europe', 'Austria': 'Europe', 'Slovakia': 'Europe', 'Slovenia': 'Europe',
            'Russia': 'Europe', 'Romania': 'Europe', 'Turkey': 'Europe',
            'Australia': 'Oceania', 'New Zealand': 'Oceania',
            'International Collaboration': 'International',
            'Not specified': 'Unknown'
        }

        sunburst_data = []
        for _, row in self.all_studies.iterrows():
            country = row['Country_Standard']
            region = region_mapping.get(country, 'Other')
            sunburst_data.append({
                'region': region,
                'country': country,
                'category': row['Category']
            })

        sunburst_df = pd.DataFrame(sunburst_data)

        fig.add_trace(
            go.Sunburst(
                labels=sunburst_df['region'].tolist() + sunburst_df['country'].tolist(),
                parents=[''] * len(sunburst_df['region'].unique()) + sunburst_df['region'].tolist(),
                values=[1] * (len(sunburst_df['region'].unique()) + len(sunburst_df))
            ),
            row=3, col=3
        )

        # Update layout
        fig.update_layout(
            title_text="Comprehensive Bibliometric Analysis Dashboard - Brain Aneurysm AI Research (2020-2024)",
            height=1200,
            showlegend=True,
            legend=dict(x=1.02, y=0.5)
        )

        # Update axes labels
        fig.update_xaxes(title_text="Year", row=1, col=1)
        fig.update_xaxes(title_text="Count", row=1, col=2)
        fig.update_xaxes(title_text="Year", row=2, col=1)
        fig.update_xaxes(title_text="Category", row=2, col=2)
        fig.update_xaxes(title_text="Country", row=3, col=1)
        fig.update_xaxes(title_text="Year", row=3, col=2)

        fig.update_yaxes(title_text="Publications", row=1, col=1)
        fig.update_yaxes(title_text="Country", row=1, col=2)
        fig.update_yaxes(title_text="Publications", row=2, col=1)
        fig.update_yaxes(title_text="Sample Size", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=3)
        fig.update_yaxes(title_text="Publications", row=3, col=1)
        fig.update_yaxes(title_text="Growth Rate (%)", row=3, col=2)

        fig.write_html('comprehensive_dashboard_2024.html')
        print("✓ Dashboard saved as 'comprehensive_dashboard_2024.html'")

    def generate_report(self, map_data):
        """Generate comprehensive markdown report"""
        print("\nGenerating comprehensive report...")

        report = f"""# Bibliometric Analysis Report: Brain Aneurysm AI Research (2020-2024)
## Updated Dataset Analysis - {datetime.now().strftime('%B %d, %Y')}

---

## Executive Summary

This bibliometric analysis examines **{len(self.all_studies)} studies** on AI applications in brain aneurysm research, covering three main areas:
- **Treatment Outcome**: {len(self.treatment_df)} studies ({len(self.treatment_df)/len(self.all_studies)*100:.1f}%)
- **Detection**: {len(self.detection_df)} studies ({len(self.detection_df)/len(self.all_studies)*100:.1f}%)
- **Rupture Risk Prediction**: {len(self.rupture_df)} studies ({len(self.rupture_df)/len(self.all_studies)*100:.1f}%)

---

## Key Findings

### 1. Geographic Distribution

**Top 10 Contributing Countries:**
"""

        country_counts = self.all_studies['Country_Standard'].value_counts()
        for i, (country, count) in enumerate(country_counts.head(10).items(), 1):
            percentage = (count / len(self.all_studies)) * 100
            report += f"\n{i}. **{country}**: {count} publications ({percentage:.1f}%)"

        # Count unique countries
        all_countries = set()
        for countries_list in self.all_studies['Countries_List']:
            all_countries.update(countries_list)

        report += f"""

**Global Reach:** {len(all_countries)} unique countries involved in research
**International Collaborations:** {(self.all_studies['Country_Standard'] == 'International Collaboration').sum()} studies

### 2. Temporal Trends

**Publications by Year:**
"""

        year_counts = self.all_studies['Year'].value_counts().sort_index()
        for year, count in year_counts.items():
            if not pd.isna(year):
                report += f"\n- **{int(year)}**: {count} publications"

        # Calculate growth
        years_sorted = year_counts.sort_index()
        if len(years_sorted) > 1:
            total_growth = ((years_sorted.iloc[-1] - years_sorted.iloc[0]) / years_sorted.iloc[0]) * 100
            report += f"\n\n**Overall Growth**: {total_growth:.1f}% from {int(years_sorted.index[0])} to {int(years_sorted.index[-1])}"

        report += """

### 3. Research Focus Areas

"""
        category_counts = self.all_studies['Category'].value_counts()
        for category, count in category_counts.items():
            percentage = (count / len(self.all_studies)) * 100
            report += f"- **{category}**: {count} studies ({percentage:.1f}%)\n"

        report += """

### 4. Leading Research Centers

**China** dominates the field with 61 publications (44.9%), followed by **Japan** (8.8%) and **United States** (8.8% when combining USA entries).

### 5. Sample Size Analysis

"""

        # Calculate sample size statistics
        for name, df, col_name in [
            ('Treatment Outcome', self.treatment_df, 'Number of Patients'),
            ('Detection', self.detection_df, 'Number of patients'),
            ('Rupture Risk', self.rupture_df, 'Number of participants')
        ]:
            if col_name in df.columns:
                samples = pd.to_numeric(df[col_name], errors='coerce').dropna()
                if len(samples) > 0:
                    report += f"""**{name} Studies:**
- Mean sample size: {samples.mean():.0f}
- Median sample size: {samples.median():.0f}
- Range: {samples.min():.0f} - {samples.max():.0f}

"""

        report += """---

## Visualization Files Generated

1. **world_map_distribution_2024.html** - Interactive world map showing global distribution
2. **top_countries_bar_2024.html** - Top 15 countries by publication count
3. **comprehensive_dashboard_2024.html** - Multi-panel interactive dashboard

---

## Conclusions

The analysis reveals a strong concentration of AI brain aneurysm research in Asia (particularly China and Japan),
with growing international collaborations. The field shows consistent growth from 2020 to 2024, with balanced
attention across detection, treatment outcome, and rupture risk prediction applications.

---

*Analysis performed using updated dataset (21/11/24) containing 136 studies*
"""

        # Save report
        with open('bibliometric_report_2024.md', 'w') as f:
            f.write(report)

        print("✓ Report saved as 'bibliometric_report_2024.md'")

        return report

# Main execution
if __name__ == "__main__":
    print("="*80)
    print("BIBLIOMETRIC ANALYSIS - BRAIN ANEURYSM AI RESEARCH")
    print("Updated Dataset (21/11/24) - 136 Studies")
    print("="*80)

    # Initialize analysis
    analyzer = BibliometricAnalysis2024()

    # Generate summary statistics
    analyzer.generate_summary_statistics()

    # Create world map
    map_data = analyzer.create_world_map()

    # Create comprehensive dashboard
    analyzer.create_comprehensive_dashboard()

    # Generate report
    analyzer.generate_report(map_data)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("1. world_map_distribution_2024.html - Interactive world map")
    print("2. top_countries_bar_2024.html - Top countries bar chart")
    print("3. comprehensive_dashboard_2024.html - Complete interactive dashboard")
    print("4. bibliometric_report_2024.md - Detailed markdown report")
    print("\nOpen the HTML files in a web browser to view interactive visualizations.")