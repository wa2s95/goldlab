"""Les lanceurs .ps1 doivent rester lisibles par Windows PowerShell 5.1.

PowerShell 5.1 decode un .ps1 sans BOM en ANSI (cp1252 en France), pas en
UTF-8. Un tiret cadratin « — » (E2 80 94) devient alors « â€” », dont le
dernier caractere est U+201D — un guillemet fermant courbe, que PowerShell
accepte comme delimiteur de chaine. La chaine se ferme au milieu d'un
Write-Host et le fichier entier part en erreurs de syntaxe, signalees a des
lignes qui n'ont rien a se reprocher.

Un simple BOM UTF-8 suffit a lever l'ambiguite. Ce test existe parce que le
defaut est invisible a la lecture : le fichier s'affiche parfaitement dans
tout editeur moderne, et ne casse que chez l'interpreteur.
"""
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
BOM = b"\xef\xbb\xbf"


def _lanceurs():
    return sorted(RACINE.glob("*.ps1"))


def test_il_y_a_bien_des_lanceurs_a_verifier():
    """Garde-fou du garde-fou : un glob vide ferait passer ce module pour vert."""
    assert _lanceurs(), "aucun .ps1 trouve a la racine du depot"


@pytest.mark.parametrize("script", _lanceurs(), ids=lambda p: p.name)
def test_utf8_avec_bom_ou_ascii_pur(script: Path):
    raw = script.read_bytes()
    if raw.startswith(BOM):
        return                                   # cas nominal
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as exc:
        pytest.fail(
            f"{script.name} contient de l'UTF-8 sans BOM (octet {exc.start}). "
            f"PowerShell 5.1 le lira en cp1252. Ajouter un BOM UTF-8 ou "
            f"n'ecrire que de l'ASCII.")


@pytest.mark.parametrize("script", _lanceurs(), ids=lambda p: p.name)
def test_aucun_guillemet_courbe(script: Path):
    """Meme avec un BOM, un guillemet courbe reste un delimiteur de chaine.

    En coller un dans un commentaire ou un message casserait le script aussi
    surement que le mojibake — et de facon encore plus difficile a voir.
    """
    texte = script.read_bytes().decode("utf-8-sig")
    for interdit in "“”‘’":
        assert interdit not in texte, (
            f"{script.name} contient {interdit!r}, que PowerShell traite comme "
            f"un delimiteur de chaine")
