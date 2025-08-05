import pandas as pd
import os

def load_resume_data():
    """
    Load and process resume screening data
    """
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 
                           'data', 
                           'resume_screening_data_500.csv')
    
    try:
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded {len(df)} resume records")
        return df
    except FileNotFoundError:
        print(f"Error: Could not find CSV file at {csv_path}")
        return None
    except Exception as e:
        print(f"Error loading CSV: {str(e)}")
        return None

if __name__ == "__main__":
    df = load_resume_data()
    if df is not None:
        print("\nFirst few records:")
        print(df.head())
        print("\nDataset info:")
        print(df.info())
