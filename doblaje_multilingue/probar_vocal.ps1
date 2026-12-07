# Graba una vocal sostenida y dice cuál es, con el clasificador de la etapa 1.
# Uso: .\probar_vocal.ps1              (2 segundos)
#      .\probar_vocal.ps1 -Segundos 3
param(
    [double]$Segundos = 2,
    [string]$Modelo = 'actualizacion\modelo\vocales.npz'
)

$python = 'C:\Users\monte\venvs\asr_es\Scripts\python.exe'
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'

Write-Host ''
Write-Host 'Di una vocal (a, e, i, o, u), a volumen normal.'
Read-Host "Presiona Enter y ESPERA el aviso 'Habla ahora' (se grabarán $Segundos segundos)"
New-Item -ItemType Directory -Force grabaciones | Out-Null
$archivo = "grabaciones\vocal_$(Get-Date -Format 'yyyyMMdd_HHmmss').wav"
# Mostrar solo el aviso de inicio; el micrófono tarda un momento en arrancar.
& $python -m asr_es record $archivo --seconds $Segundos | Where-Object { $_ -match 'Habla ahora' } | ForEach-Object { Write-Host ">>> $_" -ForegroundColor Green }
$salida = & $python -m asr_es vowels-predict $archivo --model $Modelo
if (-not $salida) {
    Write-Host 'No se pudo reconocer la vocal; revisa el error de arriba.' -ForegroundColor Red
    exit 1
}
$resultado = ($salida -join "`n") | ConvertFrom-Json

Write-Host ''
Write-Host "Vocal reconocida:  $($resultado.vocal.ToUpper())" -ForegroundColor Green
Write-Host ''
Write-Host "La grabación quedó en $($resultado.archivo)"
