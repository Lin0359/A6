import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

registration_path = r"C:\Users\hl667\Desktop\data490\Registration Data (combined)-20260504T171519Z-3-001\Registration Data (combined)\Registration_Combined.xlsx"
race_path = r"C:\Users\hl667\Desktop\data490\Racial Participation (2020 & 2024)-20260504T171520Z-3-001\Racial Participation (2020 & 2024)\General_Race_Combined.xlsx"

output_dir = Path(r"C:\Users\hl667\Desktop\data490\charts")
output_dir.mkdir(exist_ok=True)

reg = pd.read_excel(registration_path)
race = pd.read_excel(race_path)

race = race.rename(columns={"Year": "year"})

reg_2024 = reg[reg["year"] == 2024].copy()
reg_2024["inactive_rate"] = reg_2024["inactive_total"] / reg_2024["total_active_inactive"]

merged_all = pd.merge(race, reg, on=["year", "county"], how="inner")
merged_2024 = merged_all[merged_all["year"] == 2024].copy()
merged_2024["turnout_rate"] = merged_2024["total_ballots_cast"] / merged_2024["active_total"]

polling_places = {
    "BALDWIN": 37,
    "CLARKE": 23,
    "CONECUH": 14,
    "ESCAMBIA": 27,
    "MOBILE": 73,
    "MONROE": 26,
    "WASHINGTON": 14
}

merged_2024["polling_places"] = merged_2024["county"].map(polling_places)
merged_2024["access_ratio"] = merged_2024["polling_places"] / merged_2024["active_total"]

df = reg_2024.sort_values("inactive_rate", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(df["county"], df["inactive_rate"])
plt.title("Inactive Voter Rate by County 2024")
plt.xlabel("County")
plt.ylabel("Inactive Rate")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "inactive_by_county.png", dpi=300)
plt.close()

df = merged_2024.sort_values("turnout_rate", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(df["county"], df["turnout_rate"])
plt.title("Voter Turnout Rate by County 2024")
plt.xlabel("County")
plt.ylabel("Turnout Rate")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "turnout_by_county.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(merged_2024["access_ratio"], merged_2024["turnout_rate"])


z = np.polyfit(merged_2024["access_ratio"], merged_2024["turnout_rate"], 1)
p = np.poly1d(z)
plt.plot(merged_2024["access_ratio"], p(merged_2024["access_ratio"]))


for _, row in merged_2024.iterrows():
    plt.text(row["access_ratio"], row["turnout_rate"], row["county"], fontsize=8)

plt.title("Polling Access vs Voter Turnout (2024)")
plt.xlabel("Polling Places per Active Voter")
plt.ylabel("Turnout Rate")
plt.tight_layout()
plt.savefig(output_dir / "access_vs_turnout.png", dpi=300)
plt.close()

race_cols = ["white", "black", "hispanic", "asian", "american_indian", "other"]

rows = []
for r in race_cols:
    active_col = "active_" + r
    if active_col in merged_all.columns:
        temp = merged_all.copy()
        temp["race"] = r
        temp["turnout_rate"] = temp[r] / temp[active_col]
        rows.append(temp[["year", "race", "turnout_rate"]])

turnout_df = pd.concat(rows)
summary = turnout_df.groupby(["year", "race"], as_index=False)["turnout_rate"].mean()

pivot = summary.pivot(index="race", columns="year", values="turnout_rate")
order = ["white", "black", "hispanic", "asian", "american_indian", "other"]
pivot = pivot.reindex(order)

pivot.plot(kind="bar", figsize=(10, 6))
plt.title("Average Turnout Rate by Race (2020 vs 2024)")
plt.xlabel("Race")
plt.ylabel("Turnout Rate")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "turnout_by_race.png", dpi=300)
plt.close()

rows = []
for r in race_cols:
    active_col = "active_" + r
    inactive_col = "inactive_" + r
    if active_col in reg_2024.columns:
        temp = reg_2024.copy()
        temp["race"] = r
        temp["inactive_rate"] = temp[inactive_col] / (temp[active_col] + temp[inactive_col])
        rows.append(temp[["race", "inactive_rate"]])

df = pd.concat(rows)
summary = df.groupby("race", as_index=False)["inactive_rate"].mean()
summary = summary.sort_values("inactive_rate", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(summary["race"], summary["inactive_rate"])
plt.title("Average Inactive Rate by Race (2024)")
plt.xlabel("Race")
plt.ylabel("Inactive Rate")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "inactive_by_race.png", dpi=300)
plt.close()

pivot["change"] = pivot[2024] - pivot[2020]
df = pivot.sort_values("change")

plt.figure(figsize=(10, 6))
plt.bar(df.index, df["change"])
plt.axhline(0)
plt.title("Turnout Change by Race (2024 vs 2020)")
plt.xlabel("Race")
plt.ylabel("Change")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "turnout_change.png", dpi=300)
plt.close()

poll_df = pd.DataFrame(list(polling_places.items()), columns=["county", "polling_places"])
poll_df = poll_df.sort_values("polling_places", ascending=False)

plt.figure(figsize=(10, 6))
plt.bar(poll_df["county"], poll_df["polling_places"])
plt.title("Polling Places by County (2024)")
plt.xlabel("County")
plt.ylabel("Polling Places")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(output_dir / "polling_places.png", dpi=300)
plt.close()

print("All charts generated in:", output_dir)