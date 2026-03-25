import pandas as pd
import os

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "311_cleaned.csv")

def main():
    print("Loading data...")
    df = pd.read_csv(OUTPUT_FILE, low_memory=False)
    
    # Ensure year and month are present
    if 'OPEN_DATE' in df.columns and 'year' not in df.columns:
        df['OPEN_DATE'] = pd.to_datetime(df['OPEN_DATE'], errors='coerce')
        df['year'] = df['OPEN_DATE'].dt.year
        df['month'] = df['OPEN_DATE'].dt.month

    # Ensure response_time_hours exists
    if 'CLOSED_DATE' in df.columns and 'OPEN_DATE' in df.columns and 'response_time_hours' not in df.columns:
        df['CLOSED_DATE'] = pd.to_datetime(df['CLOSED_DATE'], errors='coerce')
        df['response_time_hours'] = (df['CLOSED_DATE'] - df['OPEN_DATE']).dt.total_seconds() / 3600.0

    print("\n--- Q1: Shift in request volumes and types over 16 years ---")
    if 'year' in df.columns:
        yearly_vol = df['year'].value_counts().sort_index()
        print("Yearly Volume:")
        print(yearly_vol)
        
        # See shifts in top types over decades
        if 'Type' in df.columns:
            for y in sorted(df['year'].dropna().unique()):
                if y % 5 == 0 or y == 2024:
                    top_types = df[df['year'] == y]['Type'].value_counts().head(3)
                    print(f"\nTop 3 types in {int(y)}:")
                    print(top_types)

    print("\n--- Q2: Neighborhoods with slowest response times ---")
    if 'Neighborhood' in df.columns and 'response_time_hours' in df.columns:
        closed_df = df[df['response_time_hours'].notna() & (df['response_time_hours'] > 0)]
        nhood_rt = closed_df.groupby('Neighborhood')['response_time_hours'].agg(['median', 'mean', 'count'])
        # Filter sparse neighborhoods
        nhood_rt = nhood_rt[nhood_rt['count'] > 100]
        slowest = nhood_rt.sort_values('median', ascending=False).head(10)
        fastest = nhood_rt.sort_values('median', ascending=True).head(5)
        print("Slowest Neighborhoods (Median config hours):")
        print(slowest)
        print("\nFastest Neighborhoods (Median config hours):")
        print(fastest)

    print("\n--- Q3: Seasonal or recurring issues ---")
    if 'month' in df.columns and 'Type' in df.columns:
        for m in [1, 4, 7, 10]:
            month_name = {1:'Jan (Winter)', 4:'Apr (Spring)', 7:'Jul (Summer)', 10:'Oct (Fall)'}[m]
            top_seasonal = df[df['month'] == m]['Type'].value_counts().head(3)
            print(f"\nTop 3 types in {month_name}:")
            print(top_seasonal)

if __name__ == "__main__":
    main()
