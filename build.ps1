$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$BuildDir = Join-Path $ProjectRoot '_build'
$Name = 'Coursework_Sabelfeld_Class_Imbalance'
$null = New-Item -ItemType Directory -Path $BuildDir -Force

Push-Location $ProjectRoot
try {
    $EngineArgs = @(
        '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
        '-no-shell-escape', "-output-directory=$BuildDir", "-jobname=$Name", 'main.tex'
    )
    & xelatex @EngineArgs
    if ($LASTEXITCODE -ne 0) { throw 'The initial XeLaTeX pass failed.' }
    & biber --input-directory $BuildDir --output-directory $BuildDir $Name
    if ($LASTEXITCODE -ne 0) { throw 'Biber failed.' }
    foreach ($Pass in 2, 3) {
        & xelatex @EngineArgs
        if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass $Pass failed." }
    }
    $Log = Join-Path $BuildDir "$Name.log"
    $Unexpected = Select-String -Path $Log -Pattern @(
        'undefined references', 'undefined citations', 'Citation .* undefined',
        'Reference .* undefined', 'Please \(re\)run Biber',
        'Label\(s\) may have changed', 'Missing character', 'Overfull \\[hv]box'
    )
    if ($Unexpected) { throw "Document validation warnings in $Log" }
    Copy-Item -LiteralPath (Join-Path $BuildDir "$Name.pdf") -Destination $ProjectRoot -Force
} finally {
    Pop-Location
}
