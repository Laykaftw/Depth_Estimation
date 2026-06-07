import zipfile
import sys
from pathlib import Path
from lxml import etree

DOCX = Path("outputs/report/TM02HRO_Technical_Report.docx")
if not DOCX.exists():
    print("MISSING_FILE")
    sys.exit(2)

errors = []
with zipfile.ZipFile(DOCX, 'r') as zf:
    names = zf.namelist()
    print(f"Entries in docx: {len(names)} files")
    if 'word/document.xml' not in names:
        errors.append('Missing word/document.xml')
    else:
        data = zf.read('word/document.xml')
        try:
            etree.fromstring(data)
            print('word/document.xml: OK')
        except Exception as e:
            errors.append(f'document.xml parse error: {e}')

    # check relationships
    rels = 'word/_rels/document.xml.rels'
    if rels in names:
        data = zf.read(rels)
        try:
            root = etree.fromstring(data)
            targets = [el.get('Target') for el in root.findall('.//{http://schemas.openxmlformats.org/package/2006/relationships}Relationship')]
            print(f'document.xml.rels: {len(targets)} relationships')
            missing_targets = [t for t in targets if t and t.startswith('media/') and ('word/' + t) not in names and ('word/' + t) not in names]
            if missing_targets:
                errors.append(f'Missing media targets referenced: {missing_targets[:5]}')
        except Exception as e:
            errors.append(f'document.xml.rels parse error: {e}')
    else:
        errors.append('Missing document.xml.rels')

    # check media files referenced by drawing/blip
    doc_xml = zf.read('word/document.xml')
    if b'word/media/' in doc_xml:
        print('document references word/media/')
    else:
        print('No word/media/ references found in document.xml')

    media_files = [n for n in names if n.startswith('word/media/')]
    print(f'Found media files: {len(media_files)}')
    for m in media_files[:20]:
        print(' -', m)

if errors:
    print('DIAGNOSTIC ERRORS:')
    for e in errors:
        print(' -', e)
    sys.exit(1)

print('DIAGNOSTIC OK')
sys.exit(0)
