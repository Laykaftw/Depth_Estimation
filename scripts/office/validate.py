import re
import sys
import zipfile
from pathlib import Path


def fail(msg):
    print(f"VALIDATION FAILED: {msg}")
    sys.exit(1)


def ok(msg):
    print(msg)


def main():
    if len(sys.argv) < 2:
        fail("Usage: python scripts/office/validate.py <docx_path>")

    docx_path = Path(sys.argv[1])
    if not docx_path.exists():
        fail(f"File does not exist: {docx_path}")
    if docx_path.stat().st_size <= 0:
        fail(f"File is zero bytes: {docx_path}")

    with zipfile.ZipFile(docx_path, "r") as zf:
        names = set(zf.namelist())
        required = ["word/document.xml", "word/styles.xml"]
        for req in required:
            if req not in names:
                fail(f"Missing {req}")

        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        styles_xml = zf.read("word/styles.xml").decode("utf-8", errors="ignore")

        footer_xml = ""
        for name in names:
            if name.startswith("word/footer") and name.endswith(".xml"):
                footer_xml += zf.read(name).decode("utf-8", errors="ignore")

        chapter_titles = [
            "1. Introduction",
            "2. V1 - Depth Estimation Pipeline (City Run)",
            "3. V2 - Pedestrian Depth Validation",
            "4. V3 - Radar-Camera Validation Pipeline",
            "5. Depth Method Comparison Study",
            "6. Conclusions and Future Work",
        ]
        for title in chapter_titles:
            if title not in doc_xml:
                fail(f"Missing chapter title: {title}")

        if "Table of Contents" not in doc_xml:
            fail("Missing Table of Contents heading")

        if "Arial" not in styles_xml:
            fail("Arial font not found in styles.xml")

        if 'w:pgSz w:w="11906" w:h="16838"' not in doc_xml:
            fail("A4 page size not found")

        if 'w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"' not in doc_xml:
            fail("1-inch margins not found")

        if "PAGE" not in footer_xml:
            fail("Page numbering field not found in footer")

        if "2E75B6" not in doc_xml:
            fail("Blue table/header color 2E75B6 not found")

        # Check placeholders are present.
        placeholders = [
            "[Figure 2.1: Screenshot",
            "[Figure 3.1: Screenshot",
            "[Figure 4.4: Screenshot",
            "[Figure 4.5: Screenshot",
            "[Figure 5.6: Screenshot",
        ]
        for ph in placeholders:
            if ph not in doc_xml:
                fail(f"Missing placeholder: {ph}")

        # Verify embedded images count >= 8 and png media present.
        media = [n for n in names if n.startswith("word/media/")]
        png_media = [n for n in media if n.lower().endswith(".png")]
        if len(png_media) < 8:
            fail(f"Expected at least 8 embedded PNG images, found {len(png_media)}")

        table_count = len(re.findall(r"<w:tbl", doc_xml))
        if table_count < 10:
            fail(f"Expected many tables, found {table_count}")

    ok("VALIDATION PASSED")
    ok(f"File: {docx_path}")
    ok(f"Size: {docx_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
