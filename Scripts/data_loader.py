import pandas as pd
from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent.parent/ "Data" / "Project Data.xlsx"

def load_data(from_file_path=FILE_PATH):
    data = pd.read_excel(from_file_path, sheet_name=None)

    prepared_data = {}

    for name, df in data.items():
        sheet_name = name.strip().lower()
        prepared_data[sheet_name] = df.set_index(df.columns[0])

    return(prepared_data)
