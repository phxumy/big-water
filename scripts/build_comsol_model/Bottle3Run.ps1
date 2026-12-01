param(
    [string]$ComsolRoot = 'D:\COMSOL Multiphysics 5.4',
    [ValidateSet('flat','dome','petal','petal_refined')][string[]]$Geometry = @('flat','dome','petal')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$scratch = Join-Path $env:TEMP ("water_residence_3d_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
$prefs = Join-Path $scratch 'prefs'
New-Item -ItemType Directory -Path $prefs | Out-Null
Set-Content (Join-Path $prefs 'comsol.prefs') -Encoding ASCII -Value @(
    'security.external.filepermission=full',
    'tempfiles.recovery.autosave=off'
)
$source = Get-Content (Join-Path $PSScriptRoot 'Bottle3Diffusion.java') -Raw
$kindFile = Join-Path $scratch 'kind.txt'
$encodedRoot = -join ($root.Replace('\','/').ToCharArray() | ForEach-Object { if ([int]$_ -gt 127) { '\u{0:x4}' -f [int]$_ } else { $_ } })
$source = $source.Replace('__PROJECT_DIR__', $encodedRoot).Replace('__KIND_FILE__', $kindFile.Replace('\','/'))
Set-Content (Join-Path $scratch 'Bottle3Diffusion.java') -Encoding ASCII -Value $source
Push-Location $scratch
try {
    & (Join-Path $ComsolRoot 'bin/win64/comsolcompile.exe') 'Bottle3Diffusion.java'
    if ($LASTEXITCODE -ne 0 -or !(Test-Path 'Bottle3Diffusion.class')) { throw '3D Java compilation failed' }
    foreach ($kind in $Geometry) {
        Set-Content $kindFile -Encoding ASCII -Value $kind
        $log = Join-Path $root "logs/geo3_$kind.log"
        $started = Get-Date
        & (Join-Path $ComsolRoot 'bin/win64/comsolbatch.exe') -inputfile (Join-Path $scratch 'Bottle3Diffusion.class') -np 2 -prefsdir $prefs -autosave off -nosave -batchlog $log
        $output = Get-Item (Join-Path $root "models/3D/${kind}_diffusion.mph") -ErrorAction SilentlyContinue
        if ($LASTEXITCODE -ne 0 -or !$output -or $output.LastWriteTime -lt $started) { throw "3D batch failed for $kind. See $log" }
    }
} finally { Pop-Location }
