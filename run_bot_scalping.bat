@echo off
REM Lanceur du bot XAUUSD en mode scalping — paper-trading (aucun ordre réel)
REM Configuration: k=3, rr=3, fib_hi=0.786, fib_cap 3 ATR, time-stop 8h
REM
REM Usage: double-cliquer sur ce fichier, ou lancer depuis PowerShell/CMD :
REM   .\run_bot_scalping.bat
REM
REM Le bot tourne en boucle infinie jusqu'à Ctrl+C. Chaque signal est
REM journalisé dans live_signals_scalp_YYYYMMDD_HHMMSS.jsonl
REM
REM Pour passer des ordres RÉELS sur le démo : ajouter --live-orders
REM (mais jamais sur un compte réel, un garde-fou le refuse).

cd /d "%~dp0"

REM Horodatage pour le journal
for /f "tokens=2-4 delims=/ " %%a in ('date /t') do (set mydate=%%c%%a%%b)
for /f "tokens=1-2 delims=/:" %%a in ('time /t') do (set mytime=%%a%%b)
set timestamp=%mydate%_%mytime%

set journal=live_signals_scalp_%timestamp%.jsonl

echo.
echo ===============================================================
echo Bot XAUUSD — Scalping (paper-trading)
echo ===============================================================
echo Strategie    : k=3 fib_hi=0.786 rr=3
echo Barrieres    : Fibonacci plafonne a 3 ATR
echo Time-stop    : 32 barres M15 (8 heures)
echo Spread max   : 8%% du risque
echo Positions    : max 1 ouverte simultanement
echo.
echo Journal      : %journal%
echo Mode         : PAPER-TRADING (aucun ordre envoye, simulé seulement)
echo.
echo À VENIR : connectez MT5 et lancez manuellement si vous voulez.
echo Sinon Ctrl+C pour arrêter.
echo.
echo ===============================================================
echo.

REM Lancement du bot
REM Les défauts de live.py incluent déjà la config scalping, donc on peut
REM se contenter de :
python -m goldlab.live ^
  --journal "%journal%" ^
  --n-bars 5000 ^
  --risk-pct 0.005 ^
  --daily-loss-limit -2.0 ^
  --max-hold-bars 32 ^
  --max-spread-ratio 0.08

if errorlevel 1 (
  echo.
  echo ERREUR : le bot s'est arrête anormalement.
  echo Verifiez que MT5 est lance (même en démo, même en lecture seule).
  echo.
  pause
  exit /b 1
)

echo.
echo Bot arrêté.
pause
exit /b 0
