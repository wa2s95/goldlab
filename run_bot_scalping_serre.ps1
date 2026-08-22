# Lanceur du bot XAUUSD — scalping SERRÉ, tenue < 1h (config expérimentale)
#
# ATTENTION : cette configuration a une espérance NÉGATIVE mesurée sur le
# segment TEST (-0.0095 R) et sur les deux régimes hors échantillon
# (-0.17 à -0.22 R). Voir SCALPING.md §6bis pour le détail complet.
# Elle existe parce que demandée explicitement, pas parce que recommandée.
#
# La config recommandée (espérance positive sur TEST, +0.087 R) est dans
# run_bot_scalping.ps1 — détention médiane 3h45, time-stop 8h.
#
# Usage:
#   .\run_bot_scalping_serre.ps1                 # paper-trading (par défaut)
#   .\run_bot_scalping_serre.ps1 -LiveOrders     # ordres RÉELS sur le démo

param(
    [switch]$LiveOrders,
    [int]$MaxHoldBars = 4,
    [double]$SlCapAtr = 1.5,
    [double]$MaxSpreadRatio = 0.08,
    [double]$RiskPct = 0.005,
    [int]$NBars = 5000
)

Set-Location $PSScriptRoot

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$journal = "live_signals_serre_$timestamp.jsonl"

Write-Host ""
Write-Host "=============================================================" -ForegroundColor Red
Write-Host "Bot XAUUSD — SCALPING SERRÉ ($(if ($LiveOrders) { 'ORDRES RÉELS' } else { 'paper-trading' }))" -ForegroundColor Red
Write-Host "=============================================================" -ForegroundColor Red
Write-Host ""
Write-Host "⚠️  ESPÉRANCE NÉGATIVE MESURÉE : -0.0095 R (TEST), -0.17 à -0.22 R (hors régime)" -ForegroundColor Yellow
Write-Host "    Détail : SCALPING.md, section 6bis" -ForegroundColor Yellow
Write-Host ""
Write-Host "Stratégie    : k=3 fib_hi=0.786 rr=3"
Write-Host "Barrières    : Fibonacci plafonné à $SlCapAtr ATR"
Write-Host "Time-stop    : $MaxHoldBars barres de decision M15 ($($MaxHoldBars * 15 / 60)h)"
Write-Host "Spread max   : $($MaxSpreadRatio * 100)% du risque"
Write-Host "Positions    : max 1 ouverte simultanément"
Write-Host "Risque/trade : $($RiskPct * 100)% du solde"
Write-Host ""
Write-Host "Journal      : $journal"
Write-Host "Mode         : $(if ($LiveOrders) { '🔴 ORDRES RÉELS (démo seulement)' } else { '🟢 paper-trading (simulation)' })"
Write-Host ""
Write-Host "Prérequis    : MT5 lancé et connecté au compte"
Write-Host "Arrêt        : Ctrl+C"
Write-Host "=============================================================" -ForegroundColor Red
Write-Host ""

$args_list = @(
    "-m", "goldlab.live",
    "--journal", $journal,
    "--n-bars", $NBars,
    "--risk-pct", $RiskPct,
    "--daily-loss-limit", "-2.0",
    "--exit-model", "fib_cap",
    "--sl-cap-atr", $SlCapAtr,
    "--max-hold-bars", $MaxHoldBars,
    "--max-spread-ratio", $MaxSpreadRatio
)

if ($LiveOrders) {
    Write-Host "⚠️  ATTENTION : --live-orders activé. Les ordres seront envoyés au broker." -ForegroundColor Yellow
    Write-Host "    Seul un compte DÉMO est accepté (garde-fou non contournable)." -ForegroundColor Yellow
    Write-Host ""
    $args_list += "--live-orders"
}

try {
    & python @args_list
}
catch {
    Write-Host ""
    Write-Host "❌ ERREUR : le bot s'est arrêté anormalement." -ForegroundColor Red
    Write-Host "   Vérifiez que MT5 est lancé et connecté." -ForegroundColor Red
    Write-Host ""
    Read-Host "Appuyez sur Entrée pour fermer"
    exit 1
}

Write-Host ""
Write-Host "✓ Bot arrêté normalement." -ForegroundColor Green
Write-Host "Journal : $journal" -ForegroundColor Green
Read-Host "Appuyez sur Entrée pour fermer"
exit 0
