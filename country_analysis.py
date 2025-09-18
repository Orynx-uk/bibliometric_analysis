import pandas as pd
import numpy as np
import re
from tabulate import tabulate

# Read data
file_path = "Literature search results (updated 21_11_24).xlsx"
treatment_df = pd.read_excel(file_path, sheet_name='Treatment outcome')
detection_df = pd.read_excel(file_path, sheet_name='Detect aneurysm')
rupture_df = pd.read_excel(file_path, sheet_name='Predict rupture risk')

# Helper functions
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

def extract_year(author_str):
    if pd.isna(author_str):
        return None
    match = re.search(r'\((\d{4})\)', str(author_str))
    if match:
        return int(match.group(1))
    return None

# Process data
for df in [treatment_df, detection_df, rupture_df]:
    df['Country_Clean'] = df['Country'].apply(clean_country)
    df['Year'] = df['Author (Year of Publication)'].apply(extract_year)

print("=" * 100)
print("COUNTRY-WISE DETECTION AND TREATMENT OUTCOME ANALYSIS")
print("=" * 100)
print()

# ============================================
# 1. TREATMENT OUTCOMES BY COUNTRY
# ============================================
print("1. TREATMENT OUTCOME PROGRAMS BY COUNTRY")
print("-" * 80)

# Analyze treatment approaches and outcomes
treatment_summary = []
for country in treatment_df['Country_Clean'].unique():
    country_data = treatment_df[treatment_df['Country_Clean'] == country]
    n_studies = len(country_data)

    # Get sample sizes
    if 'Number of Patients' in country_data.columns:
        sample_sizes = pd.to_numeric(country_data['Number of Patients'], errors='coerce').dropna()
        avg_sample = int(sample_sizes.mean()) if len(sample_sizes) > 0 else 'N/A'
        total_patients = int(sample_sizes.sum()) if len(sample_sizes) > 0 else 'N/A'
    else:
        avg_sample = 'N/A'
        total_patients = 'N/A'

    # Get study designs
    if 'Study Design' in country_data.columns:
        designs = country_data['Study Design'].dropna().value_counts()
        primary_design = designs.index[0] if len(designs) > 0 else 'N/A'
    else:
        primary_design = 'N/A'

    # Get years
    years = country_data['Year'].dropna()
    year_range = f"{int(years.min())}-{int(years.max())}" if len(years) > 0 else 'N/A'

    treatment_summary.append({
        'Country': country,
        'Studies': n_studies,
        'Total Patients': total_patients,
        'Avg Sample Size': avg_sample,
        'Primary Design': primary_design,
        'Years': year_range
    })

treatment_summary_df = pd.DataFrame(treatment_summary).sort_values('Studies', ascending=False)
print(tabulate(treatment_summary_df, headers='keys', tablefmt='grid', showindex=False))
print()

# Treatment approaches analysis
if 'Treatment approach' in treatment_df.columns:
    print("Treatment Approaches by Country:")
    print("-" * 40)
    for country in treatment_df['Country_Clean'].value_counts().head(5).index:
        country_treatments = treatment_df[treatment_df['Country_Clean'] == country]['Treatment approach'].dropna()
        if len(country_treatments) > 0:
            print(f"\n{country}:")
            for treatment in country_treatments.unique()[:3]:
                if not pd.isna(treatment):
                    treatment_str = str(treatment)[:100] + '...' if len(str(treatment)) > 100 else str(treatment)
                    print(f"  • {treatment_str}")
print()

# ============================================
# 2. DETECTION PROGRAMS BY COUNTRY
# ============================================
print("2. ANEURYSM DETECTION PROGRAMS BY COUNTRY")
print("-" * 80)

detection_summary = []
for country in detection_df['Country_Clean'].unique():
    country_data = detection_df[detection_df['Country_Clean'] == country]
    n_studies = len(country_data)

    # Get sample sizes
    if 'Number of patients' in country_data.columns:
        sample_sizes = pd.to_numeric(country_data['Number of patients'], errors='coerce').dropna()
        avg_sample = int(sample_sizes.mean()) if len(sample_sizes) > 0 else 'N/A'
        total_patients = int(sample_sizes.sum()) if len(sample_sizes) > 0 else 'N/A'
    else:
        avg_sample = 'N/A'
        total_patients = 'N/A'

    # Get imaging modalities
    if 'Input Data' in country_data.columns:
        modalities = country_data['Input Data'].dropna()
        primary_modality = modalities.value_counts().index[0] if len(modalities) > 0 else 'N/A'
    else:
        primary_modality = 'N/A'

    # Get performance metrics
    performance_metrics = []
    for col in ['Sensitivity', 'Specificity', 'Accuracy']:
        if col in country_data.columns:
            values = pd.to_numeric(country_data[col], errors='coerce').dropna()
            if len(values) > 0:
                performance_metrics.append(f"{col[:4]}: {values.mean():.1f}%")

    performance = ', '.join(performance_metrics) if performance_metrics else 'N/A'

    detection_summary.append({
        'Country': country,
        'Studies': n_studies,
        'Total Patients': total_patients,
        'Avg Sample': avg_sample,
        'Primary Modality': primary_modality,
        'Avg Performance': performance
    })

detection_summary_df = pd.DataFrame(detection_summary).sort_values('Studies', ascending=False)
print(tabulate(detection_summary_df, headers='keys', tablefmt='grid', showindex=False))
print()

# AI Methods used for detection
if 'AI Method' in detection_df.columns or 'Method' in detection_df.columns:
    print("AI Methods for Detection by Country:")
    print("-" * 40)
    method_col = 'AI Method' if 'AI Method' in detection_df.columns else 'Method'
    for country in detection_df['Country_Clean'].value_counts().head(5).index:
        country_methods = detection_df[detection_df['Country_Clean'] == country][method_col].dropna()
        if len(country_methods) > 0:
            print(f"\n{country}:")
            method_counts = country_methods.value_counts()
            for method, count in method_counts.head(3).items():
                print(f"  • {method}: {count} studies")
print()

# ============================================
# 3. COMPARATIVE ANALYSIS
# ============================================
print("3. COMPARATIVE COUNTRY PERFORMANCE")
print("-" * 80)

# Create combined summary
all_countries = set()
all_countries.update(treatment_df['Country_Clean'].unique())
all_countries.update(detection_df['Country_Clean'].unique())
all_countries.update(rupture_df['Country_Clean'].unique())

comparative_summary = []
for country in all_countries:
    if country == 'Not specified':
        continue

    treatment_count = len(treatment_df[treatment_df['Country_Clean'] == country])
    detection_count = len(detection_df[detection_df['Country_Clean'] == country])
    rupture_count = len(rupture_df[rupture_df['Country_Clean'] == country])
    total = treatment_count + detection_count + rupture_count

    # Get primary focus
    focus_counts = {
        'Treatment': treatment_count,
        'Detection': detection_count,
        'Rupture Risk': rupture_count
    }
    primary_focus = max(focus_counts, key=focus_counts.get)

    # Calculate focus percentage
    if total > 0:
        focus_pct = (focus_counts[primary_focus] / total) * 100
    else:
        focus_pct = 0

    comparative_summary.append({
        'Country': country,
        'Total Studies': total,
        'Treatment': treatment_count,
        'Detection': detection_count,
        'Rupture Risk': rupture_count,
        'Primary Focus': f"{primary_focus} ({focus_pct:.0f}%)"
    })

comparative_df = pd.DataFrame(comparative_summary).sort_values('Total Studies', ascending=False)
print(tabulate(comparative_df.head(10), headers='keys', tablefmt='grid', showindex=False))
print()

# ============================================
# 4. KEY INSIGHTS
# ============================================
print("4. KEY INSIGHTS")
print("-" * 80)

# Leading countries
top_countries = comparative_df.head(5)['Country'].tolist()
print(f"• Top 5 research countries: {', '.join(top_countries)}")

# Research focus trends
print(f"\n• Research distribution:")
total_treatment = len(treatment_df)
total_detection = len(detection_df)
total_rupture = len(rupture_df)
total_all = total_treatment + total_detection + total_rupture
print(f"  - Detection studies: {total_detection} ({total_detection/total_all*100:.1f}%)")
print(f"  - Rupture risk prediction: {total_rupture} ({total_rupture/total_all*100:.1f}%)")
print(f"  - Treatment outcomes: {total_treatment} ({total_treatment/total_all*100:.1f}%)")

# Country specializations
print(f"\n• Country specializations:")
for _, row in comparative_df.head(5).iterrows():
    if row['Country'] != 'International collaboration':
        print(f"  - {row['Country']}: {row['Primary Focus']}")

# Sample size insights
all_samples = []
for df, col in [(treatment_df, 'Number of Patients'),
                (detection_df, 'Number of patients'),
                (rupture_df, 'Number of participants')]:
    if col in df.columns:
        samples = pd.to_numeric(df[col], errors='coerce').dropna()
        all_samples.extend(samples.tolist())

if all_samples:
    print(f"\n• Sample size statistics across all studies:")
    print(f"  - Total participants: {int(sum(all_samples)):,}")
    print(f"  - Average sample size: {int(np.mean(all_samples)):,}")
    print(f"  - Median sample size: {int(np.median(all_samples)):,}")

print("\n" + "=" * 100)

# Save summary report
with open('country_analysis_report.txt', 'w') as f:
    f.write("COUNTRY-WISE DETECTION AND TREATMENT OUTCOME ANALYSIS\n")
    f.write("=" * 100 + "\n\n")

    f.write("1. TREATMENT OUTCOME PROGRAMS BY COUNTRY\n")
    f.write("-" * 80 + "\n")
    f.write(tabulate(treatment_summary_df, headers='keys', tablefmt='grid', showindex=False))
    f.write("\n\n")

    f.write("2. ANEURYSM DETECTION PROGRAMS BY COUNTRY\n")
    f.write("-" * 80 + "\n")
    f.write(tabulate(detection_summary_df, headers='keys', tablefmt='grid', showindex=False))
    f.write("\n\n")

    f.write("3. COMPARATIVE COUNTRY PERFORMANCE\n")
    f.write("-" * 80 + "\n")
    f.write(tabulate(comparative_df.head(10), headers='keys', tablefmt='grid', showindex=False))
    f.write("\n")

print("\nAnalysis report saved as 'country_analysis_report.txt'")