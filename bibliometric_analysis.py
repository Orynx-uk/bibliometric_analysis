import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Read all relevant sheets
file_path = "Literature search results (updated 21_11_24).xlsx"

# Load data from different sheets
treatment_df = pd.read_excel(file_path, sheet_name='Treatment outcome')
detection_df = pd.read_excel(file_path, sheet_name='Detect aneurysm')
rupture_df = pd.read_excel(file_path, sheet_name='Predict rupture risk')

# Combine all research data
all_studies = pd.concat([
    treatment_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'}),
    detection_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'}),
    rupture_df[['Author (Year of Publication)', 'Title', 'Country']].rename(columns={'Author (Year of Publication)': 'Author'})
], ignore_index=True)

# Extract years from author column
def extract_year(author_str):
    if pd.isna(author_str):
        return None
    match = re.search(r'\((\d{4})\)', str(author_str))
    if match:
        return int(match.group(1))
    return None

all_studies['Year'] = all_studies['Author'].apply(extract_year)

print("=" * 80)
print("BIBLIOMETRIC ANALYSIS SUMMARY")
print("=" * 80)
print()

# 1. Overall statistics
print("1. OVERALL PUBLICATION STATISTICS")
print("-" * 40)
print(f"Total number of studies analyzed: {len(all_studies)}")
print(f"Studies on treatment outcomes: {len(treatment_df)}")
print(f"Studies on aneurysm detection: {len(detection_df)}")
print(f"Studies on rupture risk prediction: {len(rupture_df)}")
print()

# 2. Temporal analysis
print("2. TEMPORAL DISTRIBUTION")
print("-" * 40)
year_counts = all_studies['Year'].value_counts().sort_index()
print("Publications by year:")
for year, count in year_counts.items():
    if not pd.isna(year):
        print(f"  {int(year)}: {count} publications")
print()

# 3. Country-wise analysis
print("3. COUNTRY-WISE DISTRIBUTION")
print("-" * 40)

# Clean and standardize country names
def clean_country(country):
    if pd.isna(country):
        return 'Not specified'
    country = str(country).strip()
    # Handle multi-country collaborations
    if ',' in country or ';' in country or '&' in country:
        return 'International collaboration'
    return country

all_studies['Country_Clean'] = all_studies['Country'].apply(clean_country)

# Country distribution
country_counts = all_studies['Country_Clean'].value_counts()
print("Publications by country/region:")
for country, count in country_counts.items():
    percentage = (count / len(all_studies)) * 100
    print(f"  {country}: {count} ({percentage:.1f}%)")
print()

# 4. Research focus by country
print("4. RESEARCH FOCUS BY COUNTRY")
print("-" * 40)

# Treatment outcomes by country
treatment_countries = treatment_df['Country'].apply(clean_country).value_counts()
print("\nTreatment Outcome Studies:")
for country, count in treatment_countries.head(10).items():
    print(f"  {country}: {count}")

# Detection studies by country
detection_countries = detection_df['Country'].apply(clean_country).value_counts()
print("\nDetection Studies:")
for country, count in detection_countries.head(10).items():
    print(f"  {country}: {count}")

# Rupture prediction by country
rupture_countries = rupture_df['Country'].apply(clean_country).value_counts()
print("\nRupture Risk Prediction Studies:")
for country, count in rupture_countries.head(10).items():
    print(f"  {country}: {count}")

print()
print("=" * 80)
print("DETAILED METRICS")
print("=" * 80)

# 5. Study characteristics analysis
print("\n5. STUDY CHARACTERISTICS")
print("-" * 40)

# Analyze study designs
if 'Study Design' in treatment_df.columns:
    study_designs = treatment_df['Study Design'].value_counts()
    print("\nStudy Designs (Treatment Outcomes):")
    for design, count in study_designs.items():
        if not pd.isna(design):
            print(f"  {design}: {count}")

# Analyze AI methods used
ai_methods = []
for df in [treatment_df, detection_df, rupture_df]:
    if 'AI Method' in df.columns:
        ai_methods.extend(df['AI Method'].dropna().tolist())
    elif 'Method' in df.columns:
        ai_methods.extend(df['Method'].dropna().tolist())
    elif 'Algorithm' in df.columns:
        ai_methods.extend(df['Algorithm'].dropna().tolist())

if ai_methods:
    print("\n6. AI/ML METHODS USED")
    print("-" * 40)
    method_counts = Counter(ai_methods)
    for method, count in method_counts.most_common(10):
        print(f"  {method}: {count}")

# Sample sizes analysis
print("\n7. SAMPLE SIZE STATISTICS")
print("-" * 40)

for name, df, col_name in [
    ('Treatment', treatment_df, 'Number of Patients'),
    ('Detection', detection_df, 'Number of patients'),
    ('Rupture Risk', rupture_df, 'Number of participants')
]:
    if col_name in df.columns:
        sample_sizes = pd.to_numeric(df[col_name], errors='coerce').dropna()
        if len(sample_sizes) > 0:
            print(f"\n{name} Studies:")
            print(f"  Mean sample size: {sample_sizes.mean():.0f}")
            print(f"  Median sample size: {sample_sizes.median():.0f}")
            print(f"  Min: {sample_sizes.min():.0f}, Max: {sample_sizes.max():.0f}")

print("\n" + "=" * 80)