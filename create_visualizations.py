import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import re
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")

# Read data
file_path = "Literature search results (updated 21_11_24).xlsx"
treatment_df = pd.read_excel(file_path, sheet_name='Treatment outcome')
detection_df = pd.read_excel(file_path, sheet_name='Detect aneurysm')
rupture_df = pd.read_excel(file_path, sheet_name='Predict rupture risk')

# Helper functions
def extract_year(author_str):
    if pd.isna(author_str):
        return None
    match = re.search(r'\((\d{4})\)', str(author_str))
    if match:
        return int(match.group(1))
    return None

def clean_country(country):
    if pd.isna(country):
        return 'Not specified'
    country = str(country).strip()
    if ',' in country or ';' in country or '&' in country:
        return 'International collaboration'
    # Standardize country names
    country_mapping = {
        'USA': 'United States',
        'United States': 'United States',
        'Republic of Korea': 'South Korea',
        'South Korea': 'South Korea'
    }
    return country_mapping.get(country, country)

# Prepare data
all_studies = pd.concat([
    treatment_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'}).assign(Category='Treatment Outcome'),
    detection_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'}).assign(Category='Detection'),
    rupture_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'}).assign(Category='Rupture Risk Prediction')
], ignore_index=True)

all_studies['Year'] = all_studies['Author'].apply(extract_year)
all_studies['Country_Clean'] = all_studies['Country'].apply(clean_country)

print("Creating visualizations...")

# ==========================================
# 1. Create Static Visualizations (Matplotlib)
# ==========================================

fig = plt.figure(figsize=(16, 10))

# 1.1 Publications by Year
ax1 = plt.subplot(2, 3, 1)
year_counts = all_studies['Year'].value_counts().sort_index()
ax1.bar(year_counts.index, year_counts.values, color='steelblue', edgecolor='black')
ax1.set_xlabel('Year')
ax1.set_ylabel('Number of Publications')
ax1.set_title('Publications Over Time (2020-2024)')
ax1.grid(axis='y', alpha=0.3)

# 1.2 Top Countries
ax2 = plt.subplot(2, 3, 2)
country_counts = all_studies['Country_Clean'].value_counts().head(10)
ax2.barh(range(len(country_counts)), country_counts.values, color='coral')
ax2.set_yticks(range(len(country_counts)))
ax2.set_yticklabels(country_counts.index)
ax2.set_xlabel('Number of Publications')
ax2.set_title('Top 10 Countries by Publication Count')

# 1.3 Research Categories
ax3 = plt.subplot(2, 3, 3)
category_counts = all_studies['Category'].value_counts()
colors = ['#ff9999', '#66b3ff', '#99ff99']
ax3.pie(category_counts.values, labels=category_counts.index,
        colors=colors, autopct='%1.1f%%', startangle=90)
ax3.set_title('Distribution of Research Categories')

# 1.4 Year-wise Category Distribution
ax4 = plt.subplot(2, 3, 4)
year_category = all_studies.groupby(['Year', 'Category']).size().unstack(fill_value=0)
year_category.plot(kind='bar', stacked=True, ax=ax4, color=['#ff9999', '#66b3ff', '#99ff99'])
ax4.set_xlabel('Year')
ax4.set_ylabel('Number of Publications')
ax4.set_title('Research Focus Evolution Over Time')
ax4.legend(title='Category', loc='upper left', fontsize=8)

# 1.5 Country-wise Research Focus
ax5 = plt.subplot(2, 3, 5)
top_countries = all_studies['Country_Clean'].value_counts().head(5).index
country_category = all_studies[all_studies['Country_Clean'].isin(top_countries)].groupby(['Country_Clean', 'Category']).size().unstack(fill_value=0)
country_category.plot(kind='bar', ax=ax5, color=['#ff9999', '#66b3ff', '#99ff99'])
ax5.set_xlabel('Country')
ax5.set_ylabel('Number of Publications')
ax5.set_title('Research Focus by Top 5 Countries')
ax5.legend(title='Category', fontsize=8)
ax5.set_xticklabels(ax5.get_xticklabels(), rotation=45, ha='right')

# 1.6 Sample Size Statistics
ax6 = plt.subplot(2, 3, 6)
sample_stats = []
labels = []

if 'Number of Patients' in treatment_df.columns:
    treatment_samples = pd.to_numeric(treatment_df['Number of Patients'], errors='coerce').dropna()
    if len(treatment_samples) > 0:
        sample_stats.append([treatment_samples.mean(), treatment_samples.median()])
        labels.append('Treatment')

if 'Number of patients' in detection_df.columns:
    detection_samples = pd.to_numeric(detection_df['Number of patients'], errors='coerce').dropna()
    if len(detection_samples) > 0:
        sample_stats.append([detection_samples.mean(), detection_samples.median()])
        labels.append('Detection')

if 'Number of participants' in rupture_df.columns:
    rupture_samples = pd.to_numeric(rupture_df['Number of participants'], errors='coerce').dropna()
    if len(rupture_samples) > 0:
        sample_stats.append([rupture_samples.mean(), rupture_samples.median()])
        labels.append('Rupture Risk')

if sample_stats:
    x = np.arange(len(labels))
    width = 0.35
    sample_stats = np.array(sample_stats)
    ax6.bar(x - width/2, sample_stats[:, 0], width, label='Mean', color='lightblue')
    ax6.bar(x + width/2, sample_stats[:, 1], width, label='Median', color='lightcoral')
    ax6.set_xlabel('Study Type')
    ax6.set_ylabel('Sample Size')
    ax6.set_title('Average Sample Sizes by Study Type')
    ax6.set_xticks(x)
    ax6.set_xticklabels(labels)
    ax6.legend()

plt.suptitle('Bibliometric Analysis: Brain Aneurysm AI Research', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('analysis_results_2024/bibliometric_analysis_overview.png', dpi=150, bbox_inches='tight')
print("✓ Static visualization saved as 'analysis_results_2024/bibliometric_analysis_overview.png'")

# Don't show the plot to avoid blocking
plt.close()

# ==========================================
# 2. Create Interactive World Map (Plotly)
# ==========================================

# Prepare country data for world map
country_total = all_studies['Country_Clean'].value_counts().reset_index()
country_total.columns = ['Country', 'Total']

# Create world map using country names
fig_map = go.Figure(data=go.Choropleth(
    locations=country_total['Country'],
    z=country_total['Total'],
    text=country_total['Country'],
    locationmode='country names',
    colorscale='Blues',
    marker_line_color='darkgray',
    marker_line_width=0.5,
    colorbar_title='Publications',
))

fig_map.update_layout(
    title_text='Global Distribution of Brain Aneurysm AI Research (2020-2024)',
    geo=dict(
        showframe=False,
        showcoastlines=True,
        projection_type='natural earth'
    ),
    height=500,
)

fig_map.write_html('analysis_results_2024/country_map.html')
print("✓ Interactive world map saved as 'analysis_results_2024/country_map.html'")

# ==========================================
# 3. Create Simple Interactive Dashboard
# ==========================================

# Create subplots
fig_dashboard = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Publications by Year', 'Top Countries',
                    'Research Categories', 'Country-wise Research Focus'),
    specs=[[{'type': 'bar'}, {'type': 'bar'}],
           [{'type': 'pie'}, {'type': 'bar'}]]
)

# 1. Publications by Year
year_counts = all_studies['Year'].value_counts().sort_index()
fig_dashboard.add_trace(
    go.Bar(x=year_counts.index, y=year_counts.values, name='Publications', marker_color='steelblue'),
    row=1, col=1
)

# 2. Top Countries
country_counts = all_studies['Country_Clean'].value_counts().head(10)
fig_dashboard.add_trace(
    go.Bar(x=country_counts.values, y=country_counts.index, orientation='h', marker_color='coral', showlegend=False),
    row=1, col=2
)

# 3. Research Categories Pie
category_counts = all_studies['Category'].value_counts()
fig_dashboard.add_trace(
    go.Pie(labels=category_counts.index, values=category_counts.values,
           marker=dict(colors=['#ff9999', '#66b3ff', '#99ff99'])),
    row=2, col=1
)

# 4. Country-wise Research Focus
top_countries = all_studies['Country_Clean'].value_counts().head(5).index
for category in ['Treatment Outcome', 'Detection', 'Rupture Risk Prediction']:
    country_cat_data = all_studies[(all_studies['Country_Clean'].isin(top_countries)) &
                                   (all_studies['Category'] == category)].groupby('Country_Clean').size()
    fig_dashboard.add_trace(
        go.Bar(x=country_cat_data.index, y=country_cat_data.values, name=category),
        row=2, col=2
    )

# Update layout
fig_dashboard.update_layout(
    height=700,
    showlegend=True,
    title_text="Interactive Bibliometric Analysis Dashboard",
)

fig_dashboard.write_html('analysis_results_2024/interactive_dashboard.html')
print("✓ Interactive dashboard saved as 'analysis_results_2024/interactive_dashboard.html'")

print("\n✅ All visualizations created successfully!")
print("\nFiles generated:")
print("1. bibliometric_analysis_overview.png - Static overview visualization")
print("2. country_map.html - Interactive world map")
print("3. interactive_dashboard.html - Interactive analysis dashboard")