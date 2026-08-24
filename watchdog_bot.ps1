# Watchdog du bot XAUUSD — verifie que le bot tourne, le relance sinon.
#
# Usage:
#   .\watchdog_bot.ps1            # une seule verification, puis sortie
#   .\watchdog_bot.ps1 -Boucle    # verifie toutes les 5 min, indefiniment
#
# POURQUOI UN MODE BOUCLE. Le plan initial etait une tache planifiee Windows
# qui reveille ce script toutes les 5 minutes. Mais le compte de cette machine
# n'est pas administrateur et le magasin de taches refuse l'ecriture (Acces
# refuse, y compris sur une tache minimale, sans qu'aucune strategie de groupe
# soit en cause). Le dossier Demarrage, lui, est accessible en ecriture : le
# script y est donc lance une fois a l'ouverture de session, en mode -Boucle,
# et se reveille lui-meme. Meme resultat, sans privileges.
#
# Un declencheur "au demarrage" SEUL n'aurait de toute facon pas suffi : il ne
# relance qu'un nombre limite de fois apres un echec, puis abandonne. Un bot
# mort un dimanche soir serait reste mort jusqu'a la prochaine session.
#
# Redemarrer ne cree jamais de doublons ni de rafale de signaux historiques :
# generate_signals() est stateless (relit l'historique broker a chaque fois)
# et live.run_iteration ne retient que la DERNIERE barre close au demarrage
# (progress={"last_bar": None}) — voir goldlab/live.py. Un nouveau fichier
# journal horodate est simplement cree a chaque relance, ce qui est deja le
# comportement normal de run_bot_scalping.ps1.
#
# ORDRES REELS (-LiveOrders)
# --------------------------
# Par defaut ce script demarre le PAPER-TRADING : aucun ordre n'est envoye au
# broker. Le commutateur -LiveOrders le fait relancer le bot en mode ordres
# reels, et le watchdog conserve alors ce mode a chaque relance automatique.
#
# Ce mode reste protege par `live.enforce_demo_account()`, verifie au demarrage
# ET apres chaque reconnexion : si le terminal pointe sur un compte NON demo,
# le bot refuse de demarrer et s'arrete. Teste le 2026-08-24 : un compte reel
# simule (trade_mode=2) est bien refuse. Le watchdog relancerait alors un bot
# qui mourrait aussitot — bruyant dans watchdog.log, jamais dangereux.

param(
    [switch]$Boucle,
    [switch]$LiveOrders,
    [int]$IntervalleSecondes = 300
)

Set-Location $PSScriptRoot

$logFile = Join-Path $PSScriptRoot "watchdog.log"

function Write-Log($msg) {
    $ligne = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $logFile -Value $ligne
}

function Test-EtRelancer {
    # Le bot tourne-t-il deja ? On identifie le processus par sa ligne de
    # commande (module goldlab.live), pas juste "python.exe" — sinon n'importe
    # quel autre script Python lance sur la machine ferait croire le bot vivant.
    $dejaLance = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match "goldlab\.live" }

    if ($dejaLance) {
        Write-Log "OK : bot deja actif (PID $($dejaLance.ProcessId -join ', '))"
        return
    }

    Write-Log "ABSENT : aucun processus goldlab.live detecte -> relance"

    try {
        # -NonInteractive : sans lui, run_bot_scalping.ps1 se termine sur un
        # Read-Host qui, ici, ne recevra jamais d'entree — le processus resterait
        # fantome en memoire indefiniment a chaque crash.
        $arguments = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                       (Join-Path $PSScriptRoot "run_bot_scalping.ps1"), "-NonInteractive")
        if ($LiveOrders) { $arguments += "-LiveOrders" }

        Start-Process -FilePath "powershell.exe" -ArgumentList $arguments -WindowStyle Hidden
        $mode = if ($LiveOrders) { "ORDRES REELS (compte demo)" } else { "paper-trading" }
        Write-Log "Relance envoyee (run_bot_scalping.ps1, $mode)"
    }
    catch {
        Write-Log "ECHEC de la relance : $($_.Exception.Message)"
    }
}

if (-not $Boucle) {
    Test-EtRelancer
    exit 0
}

# Mode boucle : un seul watchdog a la fois, sinon chaque ouverture de session
# en empilerait un de plus et ils se marcheraient dessus.
$moi = $PID
$autres = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" |
    Where-Object { $_.CommandLine -match "watchdog_bot\.ps1" -and $_.CommandLine -match "-Boucle" -and $_.ProcessId -ne $moi }
if ($autres) {
    Write-Log "DEJA EN BOUCLE (PID $($autres.ProcessId -join ', ')) -> ce watchdog s'arrete"
    exit 0
}

$modeDemarrage = if ($LiveOrders) { "ORDRES REELS (compte demo)" } else { "paper-trading" }
Write-Log "=== watchdog demarre en mode boucle — $modeDemarrage (toutes les $IntervalleSecondes s, PID $moi) ==="
while ($true) {
    Test-EtRelancer
    Start-Sleep -Seconds $IntervalleSecondes
}
