# Lanceur du bot XAUUSD en mode scalping — paper-trading (aucun ordre réel)
# Configuration: k=3, rr=3, fib_hi=0.786, fib_cap 3 ATR, time-stop 8h
#
# Usage:
#   .\run_bot_scalping.ps1                    # paper-trading (par défaut)
#   .\run_bot_scalping.ps1 -LiveOrders        # ordres RÉELS sur le démo (avec garde-fou)
#   .\run_bot_scalping.ps1 -MaxHoldBars 16   # time-stop 4h au lieu de 8h
#   .\run_bot_scalping.ps1 -Confirmation rsi # second avis d'elan (voir MACRO.md)
#   .\run_bot_scalping.ps1 -NoMacroFilter    # autoriser les entrees sur NFP/FOMC
#
# Le filtre calendrier macro est ACTIF par defaut : aucune entree dans les
# 30 minutes qui encadrent le NFP ou le FOMC. Ce n'est pas une regle
# d'esperance (elle est mesuree nulle, MACRO.md) mais d'execution.
#
# La confirmation d'elan est INACTIVE par defaut : mesuree, elle ne bat pas
# la reference hors echantillon et divise le nombre de trades par 2,5.

param(
    [switch]$LiveOrders,
    [int]$MaxHoldBars = 32,
    [double]$MaxSpreadRatio = 0.08,
    [double]$RiskPct = 0.005,
    [int]$NBars = 5000,
    [ValidateSet("none", "rsi", "macd", "both")]
    [string]$Confirmation = "none",
    [switch]$ConfirmStrict,
    [double]$RsiBand = 55.0,
    [ValidateSet("slope", "cross")]
    [string]$MacdMode = "slope",
    [switch]$NoMacroFilter,
    [int]$MacroBefore = 30,
    [int]$MacroAfter = 30,
    # Reserve aux lancements automatises (watchdog_bot.ps1, tache planifiee) :
    # saute les "Appuyez sur Entree pour fermer" qui, sans terminal interactif
    # pour les recevoir, bloqueraient le processus indefiniment — meme en
    # sortie normale. Chaque crash aurait laisse une coquille PowerShell
    # fantome, invisible mais jamais liberee.
    [switch]$NonInteractive
)

Set-Location $PSScriptRoot

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$journal = "live_signals_scalp_$timestamp.jsonl"

Write-Host ""
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "Bot XAUUSD — Scalping ($(if ($LiveOrders) { 'ORDRES RÉELS' } else { 'paper-trading' }))" -ForegroundColor Cyan
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "Stratégie    : k=3 fib_hi=0.786 rr=3"
Write-Host "Barrières    : Fibonacci plafonné à 3 ATR"
Write-Host "Time-stop    : $MaxHoldBars barres de decision M15 ($($MaxHoldBars * 15 / 60)h)"
Write-Host "Spread max   : $($MaxSpreadRatio * 100)% du risque"
Write-Host "Positions    : max 1 ouverte simultanément"
Write-Host "Risque/trade : $($RiskPct * 100)% du solde"
Write-Host "Confirmation : $Confirmation$(if ($Confirmation -ne 'none') { " (RSI<$RsiBand, MACD $MacdMode, $(if ($ConfirmStrict) { 'setup abandonné' } else { 'attente dans la zone' }))" })"
Write-Host "Filtre macro : $(if ($NoMacroFilter) { 'désactivé' } else { "-$MacroBefore/+$MacroAfter min autour de NFP et FOMC" })"
Write-Host ""
Write-Host "Journal      : $journal"
Write-Host "Mode         : $(if ($LiveOrders) { '🔴 ORDRES RÉELS (démo seulement)' } else { '🟢 paper-trading (simulation)' })"
Write-Host ""
Write-Host "Prérequis    : MT5 lancé et connecté au compte"
Write-Host "Arrêt        : Ctrl+C"
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host ""

$args_list = @(
    "-m", "goldlab.live",
    "--journal", $journal,
    "--n-bars", $NBars,
    "--risk-pct", $RiskPct,
    "--daily-loss-limit", "-2.0",
    "--max-hold-bars", $MaxHoldBars,
    "--max-spread-ratio", $MaxSpreadRatio,
    "--confirm", $Confirmation,
    "--rsi-band", $RsiBand,
    "--macd-mode", $MacdMode,
    "--macro-before", $MacroBefore,
    "--macro-after", $MacroAfter
)

if ($ConfirmStrict) { $args_list += "--confirm-strict" }
if ($NoMacroFilter) { $args_list += "--no-macro-filter" }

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
    if (-not $NonInteractive) { Read-Host "Appuyez sur Entrée pour fermer" }
    exit 1
}

Write-Host ""
Write-Host "✓ Bot arrêté normalement." -ForegroundColor Green
Write-Host "Journal : $journal" -ForegroundColor Green
if (-not $NonInteractive) { Read-Host "Appuyez sur Entrée pour fermer" }
exit 0
