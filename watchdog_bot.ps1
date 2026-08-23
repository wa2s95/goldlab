# Watchdog du bot XAUUSD — verifie que le bot tourne, le relance sinon.
#
# Pourquoi un watchdog et pas juste un declencheur "au demarrage" dans le
# Planificateur de taches : ce dernier ne relance qu'un nombre limite de fois
# apres un echec (typiquement 3 tentatives), puis abandonne. Un processus qui
# meurt un dimanche soir resterait mort jusqu'a la prochaine ouverture de
# session Windows. Ce script, lui, est reveille par le Planificateur toutes
# les 5 minutes indefiniment : si le bot n'est pas la, il repart, point final.
#
# Redemarrer ne cree jamais de doublons ni de rafale de signaux historiques :
# generate_signals() est stateless (relit l'historique broker a chaque fois)
# et live.run_iteration ne retient que la DERNIERE barre close au demarrage
# (progress={"last_bar": None}) — voir goldlab/live.py. Un nouveau fichier
# journal horodate est simplement cree a chaque relance, ce qui est deja le
# comportement normal de run_bot_scalping.ps1.
#
# Ce script ne fait QUE demarrer le paper-trading (run_bot_scalping.ps1 sans
# -LiveOrders). Il n'active jamais d'ordres reels de lui-meme.

Set-Location $PSScriptRoot

$logFile = Join-Path $PSScriptRoot "watchdog.log"

function Write-Log($msg) {
    $ligne = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg"
    Add-Content -Path $logFile -Value $ligne
}

# Le bot tourne-t-il deja ? On identifie le processus par sa ligne de
# commande (module goldlab.live), pas juste "python.exe" — sinon n'importe
# quel autre script Python lance sur la machine ferait croire le bot vivant.
$dejaLance = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match "goldlab\.live" }

if ($dejaLance) {
    Write-Log "OK : bot deja actif (PID $($dejaLance.ProcessId -join ', '))"
    exit 0
}

Write-Log "ABSENT : aucun processus goldlab.live detecte -> relance"

try {
    # -NonInteractive : sans lui, run_bot_scalping.ps1 se termine sur un
    # Read-Host qui, ici, ne recevra jamais d'entree — le processus resterait
    # fantome en memoire indefiniment a chaque crash.
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", `
                      (Join-Path $PSScriptRoot "run_bot_scalping.ps1"), "-NonInteractive" `
        -WindowStyle Hidden
    Write-Log "Relance envoyee (run_bot_scalping.ps1, paper-trading)"
}
catch {
    Write-Log "ECHEC de la relance : $($_.Exception.Message)"
}
