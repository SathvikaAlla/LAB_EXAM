import openpyxl
import pandas as pd

def main():
    workbook = openpyxl.load_workbook("./create_raw_data_asset/got_persona_dataset_100.xlsx")
    sheet = workbook["personas"]

    rows = list(sheet.iter_rows(values_only=True))
    headers = rows[0]

    data = {header: [] for header in headers}

    for row in rows[1:]:
        for header, value in zip(headers, row):
            data[header].append(value)

    print(data.keys())

    df = pd.DataFrame(data)
    print(df.head())
    print("\n", df.dtypes.to_list())
    df.to_parquet("./create_raw_data_asset/personas.parquet", index=False)

if __name__ == "__main__":
    main()