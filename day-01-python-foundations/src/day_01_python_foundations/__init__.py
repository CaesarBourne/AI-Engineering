import numpy as np
import pandas as pd

amounts  =  np.array([100, 200, 5, 150, 600])
result  =  amounts * 1.10
print(result)

def main() -> None:
    print("Hello from day-01-python-foundations!")
    data = {
    "transaction_id": ["TX001", "TX002", "TX003", "TX004"],
    "customer": ["John", "Mary", "Peter", "Sarah"],
    "amount": [100, 500, 250, 1000],
    "country": ["Nigeria", "Ghana", "Nigeria", "Ghana"]
    }
    df = pd.DataFrame(data)
    print(df["amount"])
    print(df[df["amount"] > 300])
    print(df.isna().sum())

if __name__ == "__main__":
    main()