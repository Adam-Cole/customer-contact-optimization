import pandas as pd
import numpy as np
import datetime

np.random.seed(42)

# --- Ask for number of rows ---
rows_input = input("How many rows to generate? (default 1000): ").strip()

if rows_input.isdigit():
    rows = int(rows_input)
else:
    rows = 1000

print(f"Generating {rows} rows...\n")

if rows > 10000:
    print("Warning: Large dataset may take time to process.")

def one_hot(size):
    arr = np.zeros(size, dtype=int)
    arr[np.random.randint(size)] = 1
    return arr

data = []

for _ in range(rows):
    age = np.random.randint(18, 70)
    
    job = one_hot(12)
    marital = one_hot(3)
    education = one_hot(4)
    contact = one_hot(3)
    poutcome = one_hot(4)
    
    row = {
        "age": age,
        "job=management": job[0],
        "job=technician": job[1],
        "job=entrepreneur": job[2],
        "job=blue-collar": job[3],
        "job=unknown": job[4],
        "job=retired": job[5],
        "job=admin.": job[6],
        "job=services": job[7],
        "job=self-employed": job[8],
        "job=unemployed": job[9],
        "job=housemaid": job[10],
        "job=student": job[11],
        "married": marital[0],
        "single": marital[1],
        "divorced": marital[2],
        "education=tertiary": education[0],
        "education=secondary": education[1],
        "education=unknown": education[2],
        "education=primary": education[3],
        "default": np.random.randint(0, 2),
        "balance": np.random.randint(-1000, 30000),
        "housing": np.random.randint(0, 2),
        "loan": np.random.randint(0, 2),
        "contact=other": contact[0],
        "contact=cellular": contact[1],
        "contact=telephone": contact[2],
        "month": np.random.randint(1, 13),
        "campaign": np.random.randint(1, 10),
        "pdays": np.random.choice([-1, np.random.randint(1, 300)]),
        "previous": np.random.randint(0, 5),
        "poutcome=unknown": poutcome[0],
        "poutcome=failure": poutcome[1],
        "poutcome=other": poutcome[2],
        "poutcome=success": poutcome[3],
    }
    
    data.append(row)

df = pd.DataFrame(data)

# --- Ask user for filename ---
custom_name = input("Enter custom name (or press Enter to auto-name): ").strip()

if custom_name:
    filename = custom_name
else:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"new_customers_{timestamp}"

# Ensure .csv extension
if not filename.endswith(".csv"):
    filename += ".csv"

# Save to data folder (recommended)
file_path = f"data/{filename}"

df.to_csv(file_path, index=False)

print(f"Dataset saved to {file_path}")