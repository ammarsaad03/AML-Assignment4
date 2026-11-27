# Updates the table of contents / page fields of the Word report and exports a PDF (uses the installed Microsoft Word).
# Run after scripts/make_report.py:  powershell -ExecutionPolicy Bypass -File scripts\export_report.ps1
$src = Join-Path $PSScriptRoot "..\report\AML_Assignment4_Report.docx" | Resolve-Path
$pdf = [System.IO.Path]::ChangeExtension($src, ".pdf")
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open([string]$src)
    foreach ($id in -20, -21) {   # wdStyleTOC1, wdStyleTOC2 (locale-independent ids): compact contents lines
        $s = $d.Styles.Item($id)
        $s.ParagraphFormat.SpaceAfter = 2
        $s.ParagraphFormat.SpaceBefore = 0
        $s.ParagraphFormat.LineSpacingRule = 0   # single
    }
    [void]$d.Fields.Update()
    foreach ($t in $d.TablesOfContents) { $t.Update() }
    $d.Save()
    $d.ExportAsFixedFormat([string]$pdf, 17)   # wdExportFormatPDF
    "pages: " + $d.ComputeStatistics(2)
    $d.Close()
} finally {
    $w.Quit()
}
