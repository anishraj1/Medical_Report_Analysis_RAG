import re
import json
from pathlib import Path
import os


INPUT_FOLDER = "extracted_text"
OUTPUT_FOLDER = "parsed_reports"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# Reference ranges
NORMAL_RANGES = {

    # CBC
    "Hemoglobin": (13.0, 17.0),
    "RBC": (4.5, 6.0),
    "WBC": (4000, 11000),
    "Platelets": (150000, 450000),

    # Lipid
    "Total Cholesterol": (0, 200),
    "LDL": (0, 100),
    "HDL": (40, 100),
    "Triglycerides": (0, 150),

    # Diabetes
    "HbA1c": (0, 5.7),
    "Estimated Avg Glucose": (70, 140),

    # Thyroid
    "TSH": (0.4, 4.0),
    "T3": (0.8, 2.0),
    "T4": (4.5, 12.0),

    # Liver
    "ALT": (7, 56),
    "AST": (10, 40),
    "Bilirubin": (0.2, 1.2),
    "Albumin": (3.5, 5.0),

    # Kidney
    "Creatinine": (0.6, 1.3),
    "Urea": (15, 45),
    "eGFR": (90, 150)
}


def get_status(test_name, value):

    if test_name not in NORMAL_RANGES:
        return "Unknown"

    low, high = NORMAL_RANGES[test_name]

    if value < low:
        return "Low"

    if value > high:
        return "High"

    return "Normal"


def parse_report(text):

    results = {}

    pattern = re.compile(
        r"([A-Za-z][A-Za-z0-9\s]+)\s*:\s*([\d\.]+)\s*([A-Za-z/%\-]+)?"
    )

    matches = pattern.findall(text)

    for match in matches:

        test_name = match[0].strip()
        value = float(match[1])

        unit = match[2].strip() if match[2] else ""

        status = get_status(test_name, value)

        results[test_name] = {
            "value": value,
            "unit": unit,
            "status": status
        }

    return results


def process_file(txt_file):

    with open(txt_file, "r", encoding="utf-8") as f:
        text = f.read()

    parsed_data = parse_report(text)

    output_file = (
        Path(OUTPUT_FOLDER)
        / f"{txt_file.stem}.json"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            parsed_data,
            f,
            indent=4
        )

    print(f"Saved: {output_file}")

    return parsed_data


def main():

    txt_files = list(
        Path(INPUT_FOLDER).glob("*.txt")
    )

    if not txt_files:
        print("No text files found.")
        return

    print(f"Found {len(txt_files)} reports\n")

    for txt_file in txt_files:
        process_file(txt_file)

    print("\nAll reports parsed successfully.")


if __name__ == "__main__":
    main()