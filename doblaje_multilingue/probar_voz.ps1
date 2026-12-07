# Graba del micrófono hasta que dejas de hablar y lo transcribe con wav2vec2.
# La grabación se corta sola tras 1.5 s de silencio (máximo 30 s; si en 10 s no hablas, se detiene).
# Uso: .\probar_voz.ps1
#      .\probar_voz.ps1 -Silencio 3
param(
    [double]$Silencio = 1.5
)

$python = 'C:\Users\monte\venvs\asr_es\Scripts\python.exe'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force grabaciones | Out-Null
$archivo = "grabaciones\voz_$(Get-Date -Format 'yyyyMMdd_HHmmss').wav"
# Leer la salida de Python en UTF-8 para que acentos y ñ se vean bien.
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'

Write-Host ''
Write-Host 'Di una frase en español, clara y a ritmo normal.'
Write-Host 'Por ejemplo: "mañana voy a ir al cine con mis amigos"'
Read-Host "Presiona Enter y ESPERA el aviso 'Habla ahora' (se corta sola tras $Silencio s de silencio)"
# Punto decimal siempre, aunque Windows esté configurado con coma.
$silencioTexto = $Silencio.ToString([System.Globalization.CultureInfo]::InvariantCulture)
# Mostrar solo el aviso de inicio; el micrófono tarda un momento en arrancar.
& $python -m asr_es record $archivo --until-silence $silencioTexto | Where-Object { $_ -match 'Habla ahora' } | ForEach-Object { Write-Host ">>> $_" -ForegroundColor Green }

Write-Host ''
Write-Host 'Transcribiendo...'
$salida = & $python -m asr_es transcribe $archivo
$resultado = if ($salida) { ($salida -join "`n") | ConvertFrom-Json }

Write-Host ''
if (-not $resultado -or -not $resultado.texto) {
    Write-Host "No se reconoció voz ($($resultado.estado)). Habla más cerca del micrófono y vuelve a intentarlo."
} else {
    Write-Host "Reconocido:  $($resultado.texto)" -ForegroundColor Green
}
Write-Host ''
Write-Host "La grabación quedó en $archivo"
