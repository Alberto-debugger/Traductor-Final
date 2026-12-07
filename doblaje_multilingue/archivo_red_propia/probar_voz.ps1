# Graba unos segundos del micrófono y los transcribe con wav2vec2, el reconocedor principal.
# Con -Comparar también muestra lo que escribe nuestra red con su modelo de lenguaje.
# Uso: .\probar_voz.ps1                 (6 segundos)
#      .\probar_voz.ps1 -Segundos 8
#      .\probar_voz.ps1 -Comparar
#      .\probar_voz.ps1 -Comparar -PesoLm 0.3   (otro peso para el modelo de lenguaje de nuestra red)
param(
    [int]$Segundos = 6,
    [string]$Modelo = 'actualizacion\modelo\best.pt',
    [string]$Lm = 'runs_asr\lm_train_kn3.json',
    [double]$PesoLm,
    [double]$Premio,
    [switch]$Comparar
)

$python = 'C:\Users\monte\venvs\asr_es\Scripts\python.exe'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force grabaciones | Out-Null
$archivo = "grabaciones\voz_$(Get-Date -Format 'yyyyMMdd_HHmmss').wav"
# Leer la salida de Python en UTF-8 para que acentos y ñ se vean bien.
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'

function Transcribir([string[]]$extra) {
    $salida = & $python -m asr_es transcribe $archivo @extra
    if ($LASTEXITCODE -ne 0 -and -not $salida) { return $null }
    return ($salida -join "`n") | ConvertFrom-Json
}

$opcionesRed = @('--checkpoint', $Modelo, '--beam-width', '16', '--lm', $Lm)
if ($PSBoundParameters.ContainsKey('PesoLm')) { $opcionesRed += @('--lm-weight', "$PesoLm") }
if ($PSBoundParameters.ContainsKey('Premio')) { $opcionesRed += @('--word-bonus', "$Premio") }

Write-Host ''
Write-Host 'Di una frase en español, clara y a ritmo normal.'
Write-Host 'Por ejemplo: "mañana voy a ir al cine con mis amigos"'
Read-Host "Presiona Enter y ESPERA el aviso 'Habla ahora' (se grabarán $Segundos segundos)"
# Mostrar solo el aviso de inicio; el micrófono tarda un momento en arrancar.
& $python -m asr_es record $archivo --seconds $Segundos | Where-Object { $_ -match 'Habla ahora' } | ForEach-Object { Write-Host ">>> $_" -ForegroundColor Green }

Write-Host ''
Write-Host 'Transcribiendo...'
$principal = Transcribir @()

Write-Host ''
if (-not $principal -or -not $principal.texto) {
    Write-Host "No se reconoció voz ($($principal.estado)). Habla más cerca del micrófono y vuelve a intentarlo."
} else {
    Write-Host "Reconocido:  $($principal.texto)" -ForegroundColor Green
    if ($Comparar) {
        $red = Transcribir $opcionesRed
        Write-Host "Nuestra red: $($red.texto)"
    }
}
Write-Host ''
Write-Host "La grabación quedó en $archivo"
