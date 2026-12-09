import pandas as pd
import numpy as np

transactions = {
    "transaction_id": [
        "TX001", "TX002", "TX003", "TX004",
        "TX005", "TX006", "TX007", "TX008"
    ],
    "customer_id": [
        "C001", "C002", "C001", "C003",
        "C002", "C004", "C001", "C005"
    ],
    "amount": [
        1000, 2500, 15000, 750,
        30000, 500, 45000, 1200
    ],
    "country": [
        "Nigeria", "Ghana", "Nigeria", "Ghana",
        "Nigeria", "Nigeria", "Ghana", "Nigeria"
    ],
    "status": [
        "SUCCESS", "SUCCESS", "FAILED", "SUCCESS",
        "SUCCESS", "FAILED", "SUCCESS", "SUCCESS"
    ]
}

def excercise () -> None :
    df  =  pd.DataFrame(transactions)
    ara = np.array(transactions)
    print("0", (df))
    print("Number 1:", len(df))
    print("Number 2: ", df["amount"].sum())
    print("Number 3: ", df["amount"].mean())
    print("Number 4: ", df["amount"].max())
    success = (df["status"] == "SUCCESS").sum()
    failure = (df["status"] == "FAILED").sum()
    print(f"Number 5 : success number {success}, failure number {failure}")
    countrygp = df.groupby("country")
    print("6:S", countrygp.size())
    print("Number 7: ", df[df["amount"] > 10000 ])
    countrygpsm = df.groupby("country")["amount"].sum()
    print("Number 8: ", countrygpsm)
    custom = df.groupby("customer_id")
    print("Number 9: ", custom)
    df["is_high_value"] = df["amount"] > 10000
    print(df[["transaction_id", "amount", "is_high_value"]])
    
    #overall tansactions percntahge
    print(f"Number 11:  {((df['status'] == 'SUCCESS').sum()/len(df)) * 100:.2f}")
    # gp =  df.groupby("country")
    # ar = np.array(gp
    print(f"'Number 12:' " )
    df["success_rate"] = df["status"] == "SUCCESS"
    country_success = df.groupby("country")["success_rate"].mean() *100
    print("\n Success")
    print(country_success)
    # print("Number 10: ", high)
    print(f"'Number 13:' " )
    filtered_df = df[df["status"] == "SUCCESS"]
    country_success = filtered_df.groupby("country")["amount"].mean()
    print("\n average success trnasactions")
    print(country_success)
    
    



if __name__ == "__main__" :
    excercise()