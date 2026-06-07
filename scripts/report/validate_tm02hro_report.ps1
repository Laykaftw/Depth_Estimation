param(
    [string]$DocxPath = "c:\Users\MSI\Desktop\project\Depth_Estimation\outputs\report\TM02HRO_Technical_Report.docx"
)

$errors = @()

if (-not (Test-Path -LiteralPath $DocxPath)) {
    $errors += "File does not exist: $DocxPath"
} else {
    $file = Get-Item -LiteralPath $DocxPath
    if ($file.Length -le 0) {
        $errors += "File is zero bytes: $DocxPath"
    }
}

if ($errors.Count -eq 0) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [System.IO.Compression.ZipFile]::OpenRead($DocxPath)
    try {
        $entries = @{}
        foreach ($entry in $zip.Entries) {
            $entries[$entry.FullName] = $entry
        }

        if (-not $entries.ContainsKey("word/document.xml")) {
            $errors += "Missing word/document.xml"
        }
        if (-not $entries.ContainsKey("word/styles.xml")) {
            $errors += "Missing word/styles.xml"
        }

        $docXml = ""
        $stylesXml = ""
        $footerXml = ""

        if ($entries.ContainsKey("word/document.xml")) {
            $stream = $entries["word/document.xml"].Open()
            $reader = New-Object System.IO.StreamReader($stream)
            $docXml = $reader.ReadToEnd()
            $reader.Close()
            $stream.Close()
        }

        if ($entries.ContainsKey("word/styles.xml")) {
            $stream = $entries["word/styles.xml"].Open()
            $reader = New-Object System.IO.StreamReader($stream)
            $stylesXml = $reader.ReadToEnd()
            $reader.Close()
            $stream.Close()
        }

        if ($entries.ContainsKey("word/footer1.xml")) {
            $stream = $entries["word/footer1.xml"].Open()
            $reader = New-Object System.IO.StreamReader($stream)
            $footerXml = $reader.ReadToEnd()
            $reader.Close()
            $stream.Close()
        }

        $requiredChapters = @(
            "CHAPTER 1 - Introduction",
            "CHAPTER 2 - V1: Depth Estimation Pipeline (City Run)",
            "CHAPTER 3 - V2: Pedestrian Depth Validation",
            "CHAPTER 4 - V3: Radar-Camera Validation Pipeline",
            "CHAPTER 5 - Depth Method Comparison Study",
            "CHAPTER 6 - Conclusions and Future Work"
        )

        foreach ($chapter in $requiredChapters) {
            if (-not $docXml.Contains($chapter)) {
                $errors += "Missing chapter heading in document.xml: $chapter"
            }
        }

        if (-not ($docXml -match "TOC")) {
            $errors += "TOC field not found"
        }

        $tblCount = ([regex]::Matches($docXml, '<w:tbl( |>).*?')).Count
        if ($tblCount -lt 3) {
            $errors += "Expected at least 3 tables, found $tblCount"
        }

        if (-not ($docXml -match "2E75B6")) {
            $errors += "Table header shading color 2E75B6 not found"
        }

        if (-not ($stylesXml -match "Arial")) {
            $errors += "Arial font not found in styles.xml"
        }

        if (-not ($docXml -match 'w:pgSz w:w="11906" w:h="16838"')) {
            $errors += "A4 page size (11906 x 16838) not found"
        }

        if (-not ($docXml -match 'w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"')) {
            $errors += "1 inch margins (1440) not found"
        }

        if (-not ($footerXml -match "PAGE")) {
            $errors += "Page number field not found"
        }
    }
    finally {
        $zip.Dispose()
    }
}

if ($errors.Count -gt 0) {
    Write-Host "VALIDATION FAILED" -ForegroundColor Red
    $errors | ForEach-Object { Write-Host " - $_" -ForegroundColor Red }
    exit 1
}

Write-Host "VALIDATION PASSED" -ForegroundColor Green
Write-Host "File: $DocxPath"
Write-Host "Size: $((Get-Item -LiteralPath $DocxPath).Length) bytes"
exit 0
