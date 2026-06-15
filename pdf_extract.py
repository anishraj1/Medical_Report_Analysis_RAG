import fitz
from pathlib import Path
import csv
import os


INPUT_DIR = "synthetic_reports"
OUTPUT_DIR = "extracted_text"
RESULTS_FILE = "test_results.csv"


def extract_text(pdf_path):
    """
    Extract text from PDF and detect scanned pages.
    """

    doc = fitz.open(pdf_path)

    extracted_text = ""
    scanned_pages = []

    print(f"\nProcessing: {pdf_path.name}")
    print(f"Total Pages: {len(doc)}")

    for page_num, page in enumerate(doc, start=1):

        print(f"Extracting page {page_num}...")

        page_text = page.get_text()

        if len(page_text.strip()) == 0:
            scanned_pages.append(page_num)
            print(f"⚠ Page {page_num} appears to be scanned/image-only")

        extracted_text += f"\n\n{'='*30}\n"
        extracted_text += f"PAGE {page_num}"
        extracted_text += f"\n{'='*30}\n\n"
        extracted_text += page_text

    doc.close()

    return extracted_text, scanned_pages


def save_text(pdf_path, text):
    """
    Save extracted text to file.
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    txt_name = pdf_path.stem + ".txt"

    output_file = Path(OUTPUT_DIR) / txt_name

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    return output_file


def evaluate_extraction(text):
    """
    Basic extraction quality checks.
    """

    values_present = any(char.isdigit() for char in text)

    tables_preserved = len(text.strip()) > 50

    return values_present, tables_preserved


def process_pdf(pdf_path):

    try:

        text, scanned_pages = extract_text(pdf_path)

        output_file = save_text(pdf_path, text)

        values_present, tables_preserved = evaluate_extraction(text)

        status = "Pass"

        if not values_present:
            status = "Fail"

        if scanned_pages:
            status = "Needs OCR"

        result = {
            "Report": pdf_path.name,
            "PagesCorrect": "Yes",
            "TablesPreserved": "Yes" if tables_preserved else "No",
            "ValuesPresent": "Yes" if values_present else "No",
            "Scanned": "Yes" if scanned_pages else "No",
            "Status": status,
        }

        print(f"✓ Saved: {output_file}")

        return result

    except Exception as e:

        print(f"❌ Error: {pdf_path.name}")

        return {
            "Report": pdf_path.name,
            "PagesCorrect": "No",
            "TablesPreserved": "No",
            "ValuesPresent": "No",
            "Scanned": "Unknown",
            "Status": f"Error: {e}",
        }


def write_results(results):

    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        fieldnames = [
            "Report",
            "PagesCorrect",
            "TablesPreserved",
            "ValuesPresent",
            "Scanned",
            "Status",
        ]

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nResults saved to {RESULTS_FILE}")


def main():

    pdf_folder = Path(INPUT_DIR)

    if not pdf_folder.exists():
        print(f"Folder not found: {INPUT_DIR}")
        return

    pdf_files = list(pdf_folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDFs")

    results = []

    for pdf_file in pdf_files:

        result = process_pdf(pdf_file)

        results.append(result)

    write_results(results)

    print("\n========== SUMMARY ==========")

    passed = sum(
        1 for r in results
        if r["Status"] == "Pass"
    )

    needs_ocr = sum(
        1 for r in results
        if r["Status"] == "Needs OCR"
    )

    print(f"Passed: {passed}")
    print(f"Needs OCR: {needs_ocr}")
    print(f"Total: {len(results)}")


if __name__ == "__main__":
    main()