from pathlib import Path
import pandas as pd

RADAR_PATH = Path(r"C:\Users\MSI\Desktop\project\Depth_Estimation\data\V3\radar_csv\20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FC_objlist.csv")

df = pd.read_csv(RADAR_PATH, sep=",")
print("=== All Columns ===")
for i, col in enumerate(df.columns):
    print(f"{i}: {col}")

print(f"\n=== First Row ===")
print(df.iloc[0].to_dict())
