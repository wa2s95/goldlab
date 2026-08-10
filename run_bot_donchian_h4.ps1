# Lanceur du bot XAUUSD — Donchian H4, PAPER-TRADING uniquement
#
# Ce script est un INSTRUMENT DE MESURE, pas une source de revenu. Il sert a
# verifier que l'execution live reproduit le backtest — c'est precisement ce
# qui avait echoue lors de la campagne precedente (85 rejets « Invalid stops »,
# un seul ordre passe en deux mois et demi).
#
# Ce que les donnees disent de cette configuration (RESULTATS_STRATEGIES.md §9) :
#   - seule famille positive sur les 4 cases H1/H4 x train/TEST ;
#   - MAIS 8 annees positives sur 14, trois annees negatives consecutives
#     (2022, 2023, 2024) a l'interieur meme du TEST, et le resultat tient a
#     2025-2026 — une tendance haussiere massive, que suit un suiveur de
#     tendance. Deflated Sharpe Ratio = 0,000.
#   - a ~56 trades/an, quelques semaines de demo ne diront RIEN sur la
#     rentabilite. Elles diront si le live et le backtest coincident.
#
# Il n'y a volontairement PAS de commutateur -LiveOrders ici. Aucun resultat
# ne justifie d'envoyer des ordres avec cette configuration, meme sur un demo.
#
# Usage:
#   .\run_bot_donchian_h4.ps1
#   .\run_bot_donchian_h4.ps1 -N 96          # canal de 96 barres H4 (16 jours)

param(
    [int]$N = 48,                  # canal Donchian, en barres H4 (48 = 8 jours)
    [double]$MinAdx = 0.0,
    [double]$SlAtr = 1.0,          # SL = 1 x ATR(14)
    [double]$Rr = 3.0,             # TP = 3 R
    [int]$MaxHoldBars = 6,         # time-stop : 6 barres H4 = 24 h
    [double]$MaxSpreadRatio = 0.08,
    [double]$RiskPct = 0.005,
    [int]$NBars = 1000             # barres H4 rechargees a chaque iteration
)

Set-Location $PSScriptRoot

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$journal = "live_signals_donchian_h4_$timestamp.jsonl"

Write-Host ""
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "Bot XAUUSD — Donchian H4 (PAPER-TRADING)" -ForegroundColor Cyan
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host "Strategie    : cassure du canal de $N barres H4 ($($N * 4 / 24) jours)"
Write-Host "Barrieres    : SL = $SlAtr x ATR, TP = $Rr R"
Write-Host "Time-stop    : $MaxHoldBars barres H4 ($($MaxHoldBars * 4)h)"
Write-Host "Spread max   : $($MaxSpreadRatio * 100)% du risque"
Write-Host "Risque/trade : $($RiskPct * 100)% du solde (theorique, aucun ordre envoye)"
Write-Host ""
Write-Host "Journal      : $journal"
Write-Host "Mode         : PAPER — aucun ordre n'est envoye au broker" -ForegroundColor Green
Write-Host ""
Write-Host "Cadence      : reveil toutes les 4h, a la cloture de chaque bougie H4"
Write-Host "Frequence    : ~56 trades/an en backtest, soit ~1 par semaine."
Write-Host "               Ne soyez pas surpris par de longues periodes sans signal." -ForegroundColor Yellow
Write-Host ""
Write-Host "Prerequis    : MT5 lance et connecte au compte demo"
Write-Host "Arret        : Ctrl+C"
Write-Host "=============================================================" -ForegroundColor Cyan
Write-Host ""

$args_list = @(
    "-m", "goldlab.live",
    "--strategy", "donchian",
    "--timeframe", "H4",
    "--strat-param", "n=$N",
    "--strat-param", "min_adx=$MinAdx",
    "--exit-model", "atr",
    "--sl-atr", $SlAtr,
    "--rr", $Rr,
    "--journal", $journal,
    "--n-bars", $NBars,
    "--risk-pct", $RiskPct,
    "--daily-loss-limit", "-2.0",
    "--max-hold-bars", $MaxHoldBars,
    "--max-spread-ratio", $MaxSpreadRatio
)

python @args_list
