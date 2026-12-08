"""Mise en forme française des nombres et des dates (mêmes rendus que l'ancienne interface JS)."""
import math
import time
from datetime import datetime
from decimal import Decimal

from templates import family

MONTHS = ['janv.', 'févr.', 'mars', 'avr.', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.']
THIN = ' '  # espace fine insécable des milliers (fr-FR)


def num(value, digits=4):
    """Comme Number(v).toLocaleString('fr-FR', {maximumSignificantDigits}) : jamais de notation scientifique."""
    if value is None or isinstance(value, bool):
        return '—'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return '—'
    if value == 0:
        return '0'
    text = format(Decimal(f'{value:.{digits}g}'), 'f')
    sign = '-' if text.startswith('-') else ''
    whole, _, fraction = text.lstrip('-').partition('.')
    fraction = fraction.rstrip('0')
    groups = []
    while len(whole) > 3:  # fr-FR : 1 234 (groupes dès 4 chiffres)
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    return sign + THIN.join([whole] + groups) + (',' + fraction if fraction else '')


def sci(value, digits=3):
    """Valeurs très grandes ou très petites : 1,23 × 10⁻⁵ (comparateur)."""
    if value is None or not math.isfinite(value):
        return '—'
    if value == 0:
        return '0'
    if 1e-3 <= abs(value) < 1e5:
        return num(value, digits + 1)
    mantissa, exponent = f'{value:.{digits - 1}e}'.split('e')
    sup = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    return mantissa.replace('.', ',') + ' × 10' + str(int(exponent)).translate(sup)


def bound(value):
    """Borne d'hyperparamètre : 0,01 ou 10⁻⁸ (formatBound)."""
    if 1e-3 <= value < 1e6:
        return num(value, 4)
    exponent = round(math.log10(value))
    mantissa = value / 10 ** exponent
    sup = str(exponent).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return ('' if abs(mantissa - 1) < 1e-9 else num(mantissa, 3) + '·') + '10' + sup


def percent(value, digits=1):
    if value is None or not math.isfinite(value):
        return '—'
    return f'{value:.{digits}f}'.replace('.', ',') + ' %'


def cell(value, digits=6):
    """Cellule de tableau : nombre arrondi, texte tel quel, vide -> tiret."""
    if value is None:
        return '—'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return num(value, digits)
    return str(value)


def short_date(seconds):
    """7 déc., 16:35 (bibliothèque)."""
    moment = datetime.fromtimestamp(seconds or time.time())
    return f'{moment.day} {MONTHS[moment.month - 1]}, {moment:%H:%M}'


def long_date(iso):
    """07/12/2026 16:35:12 (historique des ajouts)."""
    try:
        return datetime.fromisoformat(iso).strftime('%d/%m/%Y %H:%M:%S')
    except (TypeError, ValueError):
        return str(iso or '—')


def template_label(name):
    """« GP · RBF (ARD) », « KRR (RBF ARD) » : la famille reste visible."""
    if not name:
        return '—'
    return 'GP · ' + name if family(name) == 'GP' else name


def duration(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds} s' if seconds < 60 else f'{seconds // 60} min {seconds % 60} s'
