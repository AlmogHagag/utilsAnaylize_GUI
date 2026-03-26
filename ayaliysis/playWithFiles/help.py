import pandas as pd

# Replace 'file.xlsx' with the path to your Excel file
file_path = 'C:/Users/850503/Desktop/test1.xlsx'

# Read the Excel file into a DataFrame
df = pd.read_excel(file_path, 'Sheet1')

# Display the DataFrame
print(df)
