"""Tolérances par sortie, feux vert/orange/rouge et verdict de la courbe d'apprentissage."""
import math

from .fmt import num, template_label

LIGHT_LABELS = {'green': 'Fiable', 'orange': 'À vérifier', 'red': 'Relancer un calcul EF'}


def parse_number(text):
    """Nombre saisi (virgule ou point) ; None si vide ou invalide."""
    try:
        value = float(str(text).strip().replace(',', '.'))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def tolerance(tolerances, name):
    t = tolerances.get(name)
    return t if t and t.get('value') and t['value'] > 0 else None


def light(tolerances, output, prediction, outside=False):
    """Feu d'une prédiction : vert si l'intervalle à 95 % tient dans la tolérance, orange jusqu'à 2 fois, rouge au-delà."""
    t = tolerance(tolerances, output['target'])
    if not t:
        return None
    if output.get('type') == 'categorical':
        probabilities = list(prediction['probabilities'].values())
        best, threshold = max(probabilities), t['value'] / 100
        middle = (threshold + 1 / len(probabilities)) / 2
        level = 'green' if best >= threshold else 'orange' if best >= middle else 'red'
        detail = f'Probabilité de la classe prédite : {num(best * 100, 3)} % · seuil : {num(t["value"], 3)} %'
    elif prediction.get('std') is None:  # KRR / SVR livrée : pas d'intervalle à comparer
        return dict(level=None, detail=f'Modèle sans incertitude ({template_label(output.get("kernel"))}) : pas de feu de tolérance.')
    else:
        limit = t['value'] / 100 * abs(prediction['mean']) if t['mode'] == 'rel' else t['value']
        half = 1.96 * prediction['std']
        level = 'green' if half <= limit else 'orange' if half <= 2 * limit else 'red'
        detail = f'Intervalle à 95 % : ±{num(half, 4)} · tolérance : ±{num(limit, 4)}'
    if outside and level == 'green':
        level, detail = 'orange', detail + ' · extrapolation'
    return dict(level=level, label=LIGHT_LABELS[level], detail=detail)


def set_tolerance(tolerances, name, categorical, text, mode):
    value = parse_number(text) if str(text).strip() else None
    if value is not None and value > 0 and (not categorical or value < 100):
        tolerances[name] = dict(mode='prob' if categorical else mode, value=value)
        return True
    tolerances.pop(name, None)
    return not str(text).strip()


def set_accuracy(tolerances, r, text):
    """« Je veux me tromper d'au plus x % » : règle aussi la tolérance de l'onglet Prédire."""
    value = parse_number(text) if str(text).strip() else None
    valid = value is not None and 0 < value < 100
    if valid:
        tolerances[r['target']] = dict(mode='prob', value=100 - value) if r['type'] == 'categorical' else dict(mode='rel', value=value)
    elif not str(text).strip() or (tolerances.get(r['target']) or {}).get('mode') != 'abs':
        tolerances.pop(r['target'], None)
    return valid or not str(text).strip()


def accuracy_value(tolerances, r):
    current = tolerances.get(r['target'])
    if not current:
        return ''
    if r['type'] == 'categorical':
        return num(100 - current['value'], 6).replace(' ', '')
    return num(current['value'], 6).replace(' ', '') if current['mode'] == 'rel' else ''


def power_fit(points):
    """Loi de puissance erreur ≈ a · n^(−b), ajustée en log-log par moindres carrés."""
    usable = [p for p in points if p['mean'] > 0 and p['n'] > 0]
    if len(usable) < 3:
        return None
    x = [math.log(p['n']) for p in usable]
    y = [math.log(p['mean']) for p in usable]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if not sxx:
        return None
    slope = sum((v - mx) * (w - my) for v, w in zip(x, y)) / sxx
    return dict(a=math.exp(my - slope * mx), b=-slope)


def typical_value(r):
    """Valeur typique d'une sortie numérique : moyenne des |valeurs| observées."""
    y = [abs(float(v)) for v in r['data']['y'] if v is not None and math.isfinite(float(v))]
    return sum(y) / len(y) if y else 0


def curve_target(tolerances, r):
    t = tolerance(tolerances, r['target'])
    if not t:
        return None
    if r['type'] == 'categorical':
        return dict(value=1 - t['value'] / 100, label=f'Taux d’erreur visé ({num(100 - t["value"], 3)} %)')
    scale = typical_value(r) * t['value'] / 100 if t['mode'] == 'rel' else t['value']
    return dict(value=scale / 1.96, label='RMSE visée ≈ tolérance / 1,96')


def analysis(tolerances, r):
    curve = r.get('learning_curve')
    if not curve:
        return None
    points = curve['points']
    fit, target = power_fit(points), curve_target(tolerances, r)
    model_count = r.get('model_count') or r['train_count']
    needed = (fit['a'] / target['value']) ** (1 / fit['b']) if fit and target and fit['b'] > .05 else None
    return dict(curve=curve, points=points, fit=fit, target=target, current=points[-1], model_count=model_count, needed=needed)


def verdict(tolerances, r, a):
    """(niveau, titre, lignes) : assez de points, ou combien en faut-il encore."""
    categorical = r['type'] == 'categorical'
    if not tolerance(tolerances, r['target']):
        return 'empty', 'Indiquez l’erreur acceptable ci-dessus.', ['Le site vous dira si le modèle a assez de points ou combien de calculs éléments finis il faudrait encore.']
    if not a:
        return 'empty', 'Estimation indisponible.', ['Ce modèle a été entraîné avec une version précédente. Relancez l’analyse pour la calculer.']
    fit, target, current, model_count, needed = a['fit'], a['target'], a['current'], a['model_count'], a['needed']
    typical = 1 if categorical else typical_value(r)
    if not categorical and not typical > 0:
        return 'empty', 'Estimation impossible en pourcentage.', ['Toutes les valeurs de la sortie sont nulles.']

    def as_percent(error):
        return 100 * error if categorical else 100 * 1.96 * error / typical

    unit = ' % de prédictions fausses' if categorical else ' %'

    def fmt(v):
        return ('' if categorical else '±') + num(v, 2) + unit

    wanted = as_percent(target['value'])
    now = f'Aujourd’hui (mesuré sur le test réservé) : {fmt(as_percent(current["mean"]))}' + ('' if categorical else ' dans 95 % des cas') + '.'
    share = None
    if not categorical:
        p, limit = r['parity'], 1.96 * target['value']
        inside = sum(abs(actual - predicted) <= limit for actual, predicted in zip(p['actual'], p['predicted']))
        share = f'{num(100 * inside / len(p["actual"]), 3)} % des points de test sont déjà à moins de {num(wanted, 3)} % près.'
    lines = lambda *extra: [line for line in (now, share, *extra) if line]
    if current['mean'] <= target['value']:
        return 'green', f'Oui, le modèle a assez de points pour {fmt(wanted)}.', lines(
            'Inutile de lancer de nouveaux calculs pour cette précision ; les feux de l’onglet Prédire signalent les rares zones moins sûres.')
    if not fit:
        return 'orange', f'Pas encore : l’objectif de {fmt(wanted)} n’est pas atteint.', lines('Pas assez de données pour estimer combien de points il faudrait.')

    def achievable(factor):
        return fmt(as_percent(fit['a'] * (factor * model_count) ** -fit['b']))

    if fit['b'] <= .05:
        return 'red', 'Non, et ajouter des points n’y changera presque rien.', lines(
            'L’erreur ne diminue plus quand on ajoute des données : revoir plutôt les entrées choisies, le noyau ou le bruit numérique des calculs.')
    if needed <= model_count:
        return 'green', f'Probablement oui pour {fmt(wanted)}.', lines(
            f'Le modèle livré est réentraîné sur {model_count} points, ce qui devrait suffire (≈ {math.ceil(needed)} nécessaires d’après la tendance). '
            'Non vérifié sur un test indépendant : ajoutez quelques résultats pour le confirmer.')
    if needed > 20 * model_count:
        return 'red', f'Non : {fmt(wanted)} semble hors de portée.', lines(
            f'Il faudrait plus de 20 fois les {model_count} points actuels. À titre indicatif, avec 2 fois plus de points on peut espérer '
            f'{achievable(2)}, avec 5 fois plus {achievable(5)}.')
    more = max(1, math.ceil(needed - model_count))
    return 'orange', f'Pas encore : il faut environ {more} calcul{"s" if more > 1 else ""} éléments finis de plus.', lines(
        f'Pour {fmt(wanted)}, il faudrait environ {math.ceil(needed)} points au total ; le modèle en a {model_count}. '
        'Ordre de grandeur : ajoutez-les par lots avec « Ajouter des résultats » pour vérifier que l’estimation tient.')


def estimate(a):
    if not a:
        return ''
    fit, target, current, model_count, needed = a['fit'], a['target'], a['current'], a['model_count'], a['needed']
    if not fit:
        return 'Pas assez de points pour estimer la tendance de l’erreur.'
    if fit['b'] <= .05:
        return f'L’erreur ne diminue presque plus quand on ajoute des points (pente {num(fit["b"], 2)}).'
    text = f'Tendance : erreur ∝ n^−{num(fit["b"], 2)} ; doubler le nombre de points divise l’erreur par environ {num(2 ** fit["b"], 3)}.'
    if target:
        text += f' Erreur visée (RMSE) : {num(target["value"], 4)} ; mesurée : {num(current["mean"], 4)}'
        text += f' ; points nécessaires estimés : ≈ {math.ceil(needed)} (modèle actuel : {model_count}).' if needed else '.'
    return text
