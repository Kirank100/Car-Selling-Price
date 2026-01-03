import pandas as pd
import re

def clean_data(df):
    # Standardize column names
    df.columns = [col.strip().replace(' ', '_').upper() for col in df.columns]
    
    # Drop rows with critical missing values
    df = df.dropna(subset=['CAR_NAME', 'SELLING_PRICE'])

    # Helper function to clean currency strings (e.g., '₹ 4,06,199.00' -> 406199.0)
    def clean_currency(value):
        if pd.isna(value) or 'Zero' in str(value): return 0.0
        cleaned = re.sub(r'[^\d.]', '', str(value))
        return float(cleaned) if cleaned else 0.0

    # Cleaning Numerical Columns
    df['SELLING_PRICE'] = df['SELLING_PRICE'].apply(clean_currency)
    df['KM_DRIVEN'] = df['KM_DIVEN_BY'].str.replace(r'[^\d]', '', regex=True).astype(float)
    
    # Feature Engineering from CAR_NAME
    df['YEAR'] = df['CAR_NAME'].str.extract(r'^(\d{4})').astype(float)
    df['BRAND'] = df['CAR_NAME'].str.extract(r'^\d{4}\s+(\w+)')
    
    # Selecting useful features
    features = ['YEAR', 'BRAND', 'TRANSMISSION__TYPE', 'KM_DRIVEN', 'OWNER_TYPE', 'FUEL_TYPE']
    target = 'SELLING_PRICE'
    
    return df[features + [target]]

# Usage
if __name__ == "__main__":
    df = pd.read_csv('cars24.csv')
    df_clean = clean_data(df)
    df_clean.to_csv('cleaned_cars.csv', index=False)
    print("Preprocessed data saved to cleaned_cars.csv")