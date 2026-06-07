from docx import Document
from pathlib import Path

SRC = Path('outputs/report/TM02HRO_Technical_Report.docx')
OUT = Path('outputs/report/TM02HRO_Technical_Report_repaired.docx')

if not SRC.exists():
    print('SOURCE_MISSING')
    raise SystemExit(2)

print('Loading source docx...')
doc = Document(SRC)
print('Loaded paragraphs:', len(doc.paragraphs))
# Attempt to preserve images: python-docx will keep images when saving
print('Saving repaired docx...')
doc.save(OUT)
print('Saved repaired:', OUT)
print('Size bytes:', OUT.stat().st_size)
