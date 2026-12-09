# Processus-Gaussiens

## Démarrer

Depuis la racine du projet :

```bash
./start.sh
```

Ouvrir **http://127.0.0.1:8000**. Le serveur écoute seulement sur la boucle locale.
Le premier démarrage crée `website/.venv` et installe `requirements.txt` (Internet nécessaire à l’installation uniquement).
Pour mettre les dépendances à jour :

```bash
uv pip install --python website/.venv/bin/python -r website/requirements.txt
```

Sans uv, utiliser `website/.venv/bin/python -m pip install -r website/requirements.txt`.
Sous Windows : créer un environnement Python 3.11 ou supérieur, installer les mêmes dépendances, puis lancer `.venv\Scripts\python app.py` dans `website`.

## Choisir les variables et les sorties

Importer un CSV ou un XLSX (première feuille, première ligne = titres). Limites : 20 Mo et 10 000 observations (réglable avec la variable d’environnement `GP_MAX_POINTS`). Au-delà de 2 000 points d’apprentissage, le choix du noyau et des hyperparamètres se fait sur un sous-échantillon de 2 000 points. Cette taille se règle dans **Réglages de l’analyse → Sous-échantillon de recherche** (entre 100 et 10 000 points ; valeur par défaut modifiable avec `GP_SEARCH_POINTS`). Elle est conservée dans le fichier du modèle et réutilisée par **Ajouter des résultats**. Le coût de la recherche croît comme n³ : passer de 2 000 à 1 000 points la rend environ 8 fois plus rapide ; les modèles évalué et livré sont ensuite ajustés sur tous les points avec ces hyperparamètres fixés, ce qui reste un GP exact. Le nombre de processus parallèles est réduit si la mémoire manque (un ajustement à n points demande quelques matrices n × n, soit environ 3 Go à 10 000 points). L’application recalcule la factorisation de Cholesky à l’ouverture d’un modèle. Il n’y a plus de limite fixe à 3 ou 20 entrées ni à 50 colonnes : toutes les colonnes importées peuvent être sélectionnées. La mémoire et le temps du GP exact restent des limites pratiques. L’encodage dense des entrées est limité à 256 Mo.

Chaque ligne de la liste de variables contient un rôle **Ignorer / Entrée / Sortie** et un type **Numérique / Catégorie**. La recherche et les commandes de sélection des entrées facilitent les fichiers larges. Une colonne ne peut pas être simultanément entrée et sortie. Les identifiants reconnus sont ignorés par défaut.

On peut sélectionner plusieurs sorties et mélanger régression et classification. Les catégories codées par des nombres doivent être explicitement déclarées « Catégorie ». Les types automatiques sont des suggestions. Les lignes incomplètes pour l’ensemble des variables choisies sont exclues et comptées. Minimum : 10 lignes complètes et 8 configurations distinctes. Une classe doit être suffisamment représentée pour être apprise dans les plis.

Un modèle indépendant est entraîné pour chaque sortie. Les corrélations entre sorties ne sont pas modélisées. Les entrées catégorielles sont encodées en indicatrices (one-hot) apprises sur l’apprentissage de chaque pli, puis les colonnes sont standardisées. Chaque sortie numérique est normalisée séparément. Une classe de sortie est traitée par un **GaussianProcessClassifier**, approximation de Laplace et intégration logistique par quadrature de Gauss-Hermite à 32 points. En multiclasse : un contre tous, probabilités normalisées. Une catégorie inconnue dans un pli/test est encodée par un vecteur nul ; les modalités inédites dans le test sont signalées. Une nouvelle prédiction refuse les modalités inconnues de son apprentissage.

## Entraîner et explorer

Le partage par configurations est de 80 % pour l’apprentissage et 20 % pour le test. Les doublons restent ensemble, y compris dans la validation croisée. La graine de départ est 2025. Si nécessaire, le partage est adapté pour conserver les classes dans les jeux d’apprentissage ; la graine retenue est affichée. Les statistiques d’encodage et de normalisation sont apprises dans chaque pli, sans utiliser le test.

Le mode rapide utilise 3 plis et 0 relance par pli, le mode complet 5 plis et 2 relances par pli. Tous les ajustements (sortie × noyau × pli, courbe d’apprentissage, réentraînement) sont répartis sur les cœurs CPU avec joblib (`GP_WORKERS` pour limiter le nombre de processus ; quand il y a moins de tâches que de cœurs, chaque processus reçoit plusieurs fils BLAS, et le modèle final est réentraîné seul avec tous les cœurs ; en fin de lot, les cœurs libérés sont redonnés aux ajustements encore en cours, dans la limite de `GP_BLAS_THREADS` fils, par défaut la moitié des cœurs, car au-delà OpenBLAS ralentit sur les processeurs hybrides P/E) ; en CUDA, le GPU traite les tâches une à une, épaulé par des processus CPU sur la même file (voir la section GPU). L’ajustement final ne part plus de points aléatoires : il démarre depuis les hyperparamètres trouvés dans chaque pli et garde la meilleure vraisemblance marginale. La banque simple contient RBF ARD, Matérn 3/2, Matérn 5/2 et RationalQuadratic. La banque élargie ajoute linéaire, quadratique, linéaire + Matérn et deux échelles RBF, sur CPU uniquement. Les bornes des hyperparamètres ne se saisissent plus à la main : quand un paramètre appris touche une borne, l’onglet **Noyaux** liste les avertissements et propose de réentraîner le modèle avec les bornes concernées élargies d’un facteur 100 (dans la limite 10⁻¹² – 10¹²).

Le choix du noyau se fait indépendamment pour chaque sortie, par RMSE moyenne en régression et log-loss moyenne en classification. Le modèle ajusté sur les 80 % d’apprentissage est évalué sur le test réservé ; le modèle livré (prédictions, Excel, plan d’expériences, sauvegarde) est ensuite réentraîné sur 100 % des points, en partant de ses hyperparamètres. Les métriques affichées restent celles du test réservé. Le test affiche RMSE/MAE/couverture à 95 % ou exactitude/F1 macro/log-loss/matrice de confusion. Les intervalles et probabilités ne garantissent pas une couverture ou une calibration parfaite.

**Modèles candidats** (Réglages de l’analyse) : cochez les modèles à mettre en concurrence. Ce sont les noyaux GP (banque simple, et banque élargie sur CPU), KRR à noyau RBF ARD, KRR à noyau Matérn 3/2 ARD et SVR à noyau RBF ARD. Par défaut : les 4 noyaux GP simples, les deux KRR et la SVR. Tous sont évalués sur les mêmes plis ; **le meilleur score de validation croisée est livré, quelle que soit sa famille**. L’onglet **Noyaux** affiche le classement complet.

KRR et SVR ne font que de la régression : une sortie catégorielle demande au moins un noyau GP coché. Elles **ne fournissent pas d’incertitude**. Quand l’une d’elles est livrée pour une sortie :
- pas d’intervalle à 95 % (coupes, prédictions de test, formulaire **Prédire**), pas de couverture ni de feu de tolérance ;
- le CSV de test ne contient que la valeur prédite ;
- le plan d’expériences ignore cette sortie dans le critère d’incertitude (distance et diversité seulement) ;
- le fichier ONNX n’a que la sortie `mean` ;
- **Ajouter des résultats** réajuste le modèle avec les mêmes hyperparamètres.

Comme le GP, KRR et SVR apprennent une longueur par entrée. La KRR minimise l’erreur « laisser une configuration de côté » (formule exacte, L-BFGS-B avec gradient analytique) sur au plus 1 000 points, puis est ajustée sur tous les points. La SVR reprend les longueurs de la KRR RBF et optimise C et ε par validation croisée interne sur au plus 300 points, en partant de l’équivalent KRR (C ≈ 1/(2α)) ; chaque SVR est ajustée sur au plus 2 000 points avec un nombre d’itérations borné. Sur un jeu de 6 000 points, KRR et SVR ajoutent environ 30 s à l’étude.

Le sélecteur **Sortie à explorer** change les métriques et les graphiques. Les coupes fixent les autres entrées à leur médiane numérique ou leur modalité la plus fréquente. Les axes du graphique des données permettent de choisir n’importe quelle entrée. La matrice représente les variables numériques et catégorielles (histogrammes, effectifs et nuages de points). Le tableau affiche toutes les lignes en défilement virtualisé.

Dans la vue **Prédire**, le formulaire **Prédire un nouveau point** calcule toutes les sorties simultanément, sans fit. Les catégories utilisent des listes de modalités connues. Les valeurs numériques hors plage d’apprentissage sont signalées. Les prédictions de test sont exportables en CSV.

Sans sélection, la page d’accueil propose d’**importer des données** ou d’**ouvrir un modèle** ; les boutons **+** à côté de **Modèles** et **Jeux de données**, dans la bibliothèque, font de même à tout moment. Un jeu de données sélectionné affiche ses données et la configuration du modèle à entraîner. Un modèle sélectionné affiche **Résultats**, **Prédire**, **Plan d’expériences** et **Configuration** : le plan d’expériences est une propriété du modèle (plan LHS sur ses entrées, ou enrichissement par le modèle). **Fermer** revient à l’accueil ; le modèle reste dans la bibliothèque. Les études restent en mémoire (10 imports et 10 analyses) jusqu’à l’arrêt du serveur. Un seul entraînement est exécuté à la fois.

## Bibliothèque

La barre latérale gauche liste les **modèles** et les **jeux de données** enregistrés sur le serveur ; un clic ouvre l’élément (les jeux de données repassent à la configuration, les modèles s’ouvrent sans nouvel entraînement). L’enregistrement est automatique : chaque fichier importé (un même fichier n’est gardé qu’une fois), chaque analyse terminée, chaque version issue de **Ajouter des résultats** et chaque modèle ouvert depuis un fichier. Un modèle à plusieurs sorties donne une entrée par sortie ; toutes sont surlignées quand l’analyse est affichée. Les boutons ✎ et × renomment ou suppriment un élément.

Chaque jeu de données garde les résultats des modèles entraînés dessus : l’onglet **Résultats enregistrés** les classe sortie par sortie selon leur erreur sur leur test réservé. Pour une sortie numérique avec au moins deux modèles, **Comparer deux modèles** ouvre la comparaison point par point (adaptée de `comparateur/`) : indicateurs, prédit vs réel, erreur selon une colonne, distribution des erreurs, RMSE par groupe et détail des lignes. Deux jeux de points : **Test commun** (lignes réservées au test par les deux modèles, prédites par les modèles qui ne les ont pas vues ; comparaison juste) et **Tout le jeu** (modèles livrés, réajustés sur toutes les données ; la colonne « Jeu de test » indique le rôle de chaque ligne).

Les fichiers sont dans le dossier `library/` du projet (ou celui indiqué par la variable d’environnement `GP_LIBRARY`) : `datasets/` contient les fichiers importés tels quels, `models/` un fichier `.onnx.zst` par sortie (les entrées `.gpmodel` antérieures restent lisibles), chacun avec une petite description JSON. Le dossier est ignoré par git. La bibliothèque est commune à tous les navigateurs connectés au même serveur.

## Plan d’expériences

Cette vue appartient au modèle sélectionné (entraîné ou rouvert) : **Créer un plan LHS** répartit des points sur ses entrées, **Enrichir avec le modèle entraîné** recherche des configurations complémentaires.

- Pour chaque entrée numérique : bornes, valeurs entières éventuelles, loi uniforme, normale tronquée aux bornes (moyenne/écart-type) ou log-uniforme (bornes positives).
- Pour une catégorie : modalités autorisées et poids relatifs, normalisés automatiquement.
- Contraintes d’intervalle inclus/exclu, de catégories autorisées/interdites, de somme pondérée avec budget (égalité avec tolérance), et d’écart absolu entre deux valeurs. Comparaisons entre deux entrées ou avec une constante : `<`, `<=`, `>`, `>=`, `==`, `!=`. Toutes sont appliquées ensemble. Pour les catégories : égal/différent. Aucun texte Python n’est exécuté.
- Taille du plan et graine réglables. Les contraintes impossibles ou trop restrictives sont signalées. Une égalité exacte entre variables continues a une probabilité nulle par rejet ; utiliser une variable fixe ou un domaine adapté.

Le graphique de préparation affiche les points d’apprentissage, le test réservé et, après génération, les nouveaux points sur les mêmes axes.

Le LHS tire des quantiles indépendants par marge puis applique les quantiles inverses des lois choisies. Le plan initial renvoie jusqu’à 3 000 points distincts. La recherche par rejet est bornée à 50 000 tirages ou 64 lots. Elle peut renvoyer moins de points quand le domaine ne permet pas le nombre demandé.

L’enrichissement utilise un réservoir de 4 096 candidats par défaut (réglable jusqu’à 32 768), exclut toutes les configurations connues et propose 1 à 200 points. La priorité combine distance au plus proche voisin et incertitude, puis diversifie le lot. Les distances utilisent les entrées encodées et standardisées sur les observations connues. L’incertitude est l’écart-type latent (bruit d’observation soustrait) pour une régression, l’entropie pour une classification. Pour plusieurs sorties, on moyenne les rangs d’incertitude à poids égaux. Un filtre peut viser une plage ou une classe **prédite**, sans garantie sur la future mesure.

**Contraintes, exclusion, discrétisation et sélection peuvent modifier les strates LHS et les proportions marginales finales.** Les lois décrivent le tirage initial, pas une distribution garantie du lot retenu. Les contraintes ne définissent pas une loi jointe corrélée. Le bilan précise les tirages et rejets. Le CSV contient les entrées et toutes les sorties laissées vides pour les nouvelles mesures. Les estimations du modèle ne sont jamais ajoutées aux observations d’apprentissage.

## Précision, tolérance et nouveaux résultats

L’onglet **Précision & tolérance** pose une seule question : « Je veux me tromper d’au plus x % » (en classification : « la classe prédite est fausse au plus x % du temps »). Le x % s’entend dans 95 % des cas et par rapport à la valeur typique de la sortie (moyenne des |valeurs|). Le site répond si le modèle a déjà assez de points, ou combien de calculs éléments finis il faudrait encore, ou que l’objectif est hors de portée. Le menu **Détails** montre la courbe d’apprentissage (erreur sur le test réservé pour des sous-échantillons de 20 % à 100 % de l’apprentissage, tendance en loi de puissance).

Les feux s’affichent aussi dans **Prédire** : vert si l’intervalle à 95 % tient dans la tolérance, orange jusqu’à 2 fois (ou en extrapolation), rouge au-delà, auquel cas il faut relancer un calcul éléments finis. Les tolérances restent dans le navigateur.

**Ajouter des résultats** importe un CSV/XLSX avec les mêmes colonnes. Le modèle actuel prédit d’abord ces points : l’erreur avant intégration est un test réellement indépendant, placé sur la courbe d’apprentissage. Les points sont ensuite ajoutés et chaque sortie est réajustée avec le même noyau, en démarrant à chaud. Le noyau n’est pas resélectionné : pour cela, relancer une analyse complète. Le résultat est une nouvelle version du modèle, à sauvegarder.

## Sauvegarder, rouvrir, prédire dans Excel

**Sauvegarder le modèle** télécharge un fichier `.onnx.zst` **par sortie** (`<fichier>-<sortie>.onnx.zst`) : un modèle ONNX autonome compressé en zstd. **Ouvrir un modèle** (accueil ou **+** de la bibliothèque) le reconstitue sur CPU sans nouvel entraînement ; il accepte aussi un `.onnx` non compressé et les anciennes sauvegardes `.gpmodel` (une ancienne sauvegarde à plusieurs sorties est découpée en autant d’entrées de bibliothèque). Maximum 100 Mo envoyés à l’ouverture.

Utilisation hors de l’application (ONNX Runtime en Python, C++, C#, Java…) : décompresser avec zstd (`zstd -d modele.onnx.zst`, ou `zstandard` en Python), puis donner une entrée par variable, nommée comme la colonne, de forme `[N, 1]` : `double` pour une variable numérique, chaîne pour une catégorie (une modalité inconnue donne des indicatrices nulles). Le graphe applique l’encodage, la standardisation, le noyau appris et le posterior du GP (opset 17 et `ai.onnx.ml` 3).
- Régression : `mean` (moyenne prédite) et `std` (écart-type prédictif, bruit compris, dans l’unité de la sortie). `std` demande une matrice n × n : il n’est exporté que jusqu’à 3 000 points d’apprentissage (variable `GP_ONNX_STD_POINTS`).
- Classification : `probabilities` `[N, classes]` (approximation de Laplace et quadrature de Gauss-Hermite, comme l’application) et `label`. Au-delà du même budget (une matrice n × n par classe), les probabilités sont prises au mode latent : même classe prédite en binaire, probabilités moins nuancées.

```python
import numpy as np, onnxruntime as ort, zstandard
raw = zstandard.ZstdDecompressor().stream_reader(open('essais-Force.onnx.zst', 'rb')).read()
session = ort.InferenceSession(raw)
mean, std = session.run(None, {'X': np.array([[0.3]]), 'Matiere': np.array([['acier']])})
```

Les propriétés personnalisées ONNX (`metadata_props`) décrivent le modèle en JSON : `gp.inputs` (variables, modalités, plages), `gp.outputs`, `gp.classes`, `gp.model` (noyau, normalisation), `gp.study` (réglages, partage apprentissage/test, résultats et graphiques de cette sortie, avec les seules colonnes utilisées) et `gp.predictions_csv` (prédictions de test). L’application ne lance jamais le graphe à l’ouverture : elle relit les tableaux du posterior et les contrôle. Le dernier plan généré est conservé dans la session serveur pour le rapport, pas dans la sauvegarde du modèle ; conserver son CSV séparément.

**Prédire depuis un fichier Excel** permet de choisir une feuille, les titres, les colonnes d’entrée et une colonne de destination pour chaque sortie. On peut créer plusieurs colonnes à la suite du tableau. Les résultats comprennent nombres et étiquettes de classe. Les cellules remplies sont conservées par défaut, individuellement par sortie. Les entrées incomplètes, nombres non finis ou modalités inconnues font ignorer la ligne, avec bilan des cellules écrites et numéros concernés. Limites : 20 Mo, 10 000 lignes par traitement et limites de colonnes Excel.

L’original reste intact. Les cellules choisies sont modifiées dans l’OOXML d’une copie ; les autres feuilles, styles et formules sont conservés. Une formule d’entrée doit avoir une valeur calculée enregistrée par Excel. Les sorties fusionnées sont refusées. Une nouvelle colonne n’étend pas automatiquement une table structurée Excel.

## Rapport PDF complet

Le bouton unique **Exporter le rapport complet (PDF)** exporte l’étude indépendamment de l’onglet affiché :

- sommaire cliquable avec numéros de pages et signets ;
- configuration, distributions et toutes les paires distinctes d’entrées ;
- toutes les sorties, métriques, prédictions de test et probabilités, coupes 1D, classements et paramètres ;
- dernier plan généré, lois, contraintes, configurations et estimations éventuelles ;
- diagnostics et annexe de toutes les données importées, réparties en groupes de colonnes si nécessaire.

Le plan seul peut aussi être exporté avant entraînement. Le rapport A4 paysage est construit sur le serveur avec graphiques vectoriels et tableaux, sans capture des vues ouvertes ni Chrome. Il peut devenir volumineux avec beaucoup de colonnes ou de lignes. Les PNG Plotly et CSV restent disponibles. L’ancien endpoint d’assemblage d’images reste accessible pour compatibilité, mais les boutons PDF individuels ont été retirés du site.

## GPU et accès SSH

Le CPU fonctionne sans PyTorch. CUDA accélère uniquement les régressions de la banque simple ; la classification et la banque élargie utilisent le CPU. Pour une étude mixte en mode CUDA, les sorties numériques utilisent le GPU et les sorties catégorielles le CPU, explicitement indiqués par sortie.

Dans **Réglages de l’analyse**, le diagnostic affiche la machine, le Python, la version PyTorch, sa version CUDA et le motif précis d’indisponibilité. Il vérifie un vrai calcul GP float64 : Cholesky, gradient et prédiction. On peut l’actualiser sans redémarrer. Aucun repli GPU vers CPU n’est caché. Les distances GPU sont calculées avec des matrices 2D pour éviter le tenseur mémoire en `n × n × nombre_d’entrées`.

Accélérations du mode CUDA (mesurées sur une RTX A4000, dont le float64 est ~30 fois plus lent que le float32) :

- **Gradient analytique** de la vraisemblance (½ Σ (K⁻¹ − ααᵀ) ∘ ∂K/∂θ) au lieu de la rétropropagation de Cholesky : 2 à 2,4 fois plus rapide par évaluation, résultat identique à scikit-learn (testé).
- **Précision mixte** : la recherche des hyperparamètres (toutes les relances) se fait en float32 avec une petite stabilisation de la diagonale, puis le meilleur point est affiné en float64 ; factorisation finale et prédictions en float64. Même optimum qu’en float64 pur. `precision="float64"` dans `TorchGaussianProcessRegressor` désactive ce mode.
- **GPU + CPU ensemble** : le GPU prend les tâches par le début de la file, des processus CPU par la fin ; un processus CPU ne démarre une tâche que s’il doit la finir avant que le GPU ait vidé la file. `GP_GPU_ONLY=1` réserve tout au GPU.

Étude d’essai (6 000 points, sous-échantillon de recherche à 4 000, mode rapide) : 304 s avant ces changements, 115 s maintenant, contre 209 s sur les 24 cœurs CPU. 1 500 points, 2 sorties, mode complet : 139 s en CUDA contre 260 s en CPU.

Sur la machine SSH, installer une distribution PyTorch adaptée au pilote dans **le Python qui lance le serveur**, selon [l’installateur officiel PyTorch](https://pytorch.org/get-started/locally/). PyTorch n’est pas installé automatiquement dans les dépendances CPU. Tester depuis la racine :

```bash
website/.venv/bin/python website/tools/diagnose_gpu.py
```

Vérifier aussi `nvidia-smi`, l’allocation GPU (si ordonnanceur ou conteneur) et `CUDA_VISIBLE_DEVICES`. Pour accéder depuis un PC sans GPU, ouvrir un tunnel, par exemple :

```bash
ssh -L 8000:127.0.0.1:8000 utilisateur@serveur
```

Puis lancer le serveur sur la machine distante et ouvrir `http://127.0.0.1:8000` sur le PC client. Le GPU du PC client n’est pas utilisé. Le calcul sur une vraie carte CUDA ne peut être validé depuis une machine dépourvue de GPU ; les tests matériels sont conditionnels.

## Page d’explication et fichiers Python

**Comment ça fonctionne ?** ouvre `/static/fonctionnement.html` dans un nouvel onglet. Le schéma illustre types de sortie, nombre de modèles, plis et banque de noyaux. La page détaille encodage, régression/classification, sauvegarde, GPU/SSH, lois et contraintes LHS, acquisition et rapport PDF complet. La galerie présente huit exemples de régression 1D, pas des exemples de classification.

| Module | Fonction |
| --- | --- |
| `study.py` | Études à plusieurs sorties, types, partitions et validation croisée. |
| `typed_models.py` | Encodage, classification GP et regroupement des modèles indépendants. |
| `models.py`, `gpu_model.py` | Noyaux et régression GP CPU/CUDA. |
| `hardware.py` | Diagnostic matériel du serveur. |
| `design.py`, `acquisition.py` | Tirages, contraintes et sélection des prochaines simulations. |
| `model_io.py`, `bundle_io.py` | Archives portables v1/v2 sans code exécutable. |
| `report_export.py`, `excel_prediction.py` | Rapport complet et écriture des sorties dans Excel. |
| `api.py`, `app.py` | Import, calcul en arrière-plan, endpoints et serveur local. |
| `web/` | Interface web : état de chaque navigateur, pages HTML (`web/views/`), graphiques Plotly et formules préparés sur le serveur. |

### Interface (Datastar)

L’interface est rendue par le serveur avec [Datastar](https://data-star.dev) 1.0.5, livré dans `static/vendor/datastar` (licence MIT) pour fonctionner hors ligne. Le serveur garde l’état de chaque navigateur (cookie `gp_ui`, en mémoire) : chaque clic ou saisie envoie une requête `/ui/...`, le serveur met l’état à jour et renvoie le HTML de la page ; Datastar ne remplace que ce qui a changé. Le suivi d’un calcul est un flux SSE (`/ui/progress`). Les figures Plotly sont construites en Python (`web/charts.py`) et `static/ui.js` se contente de les dessiner, avec les formules KaTeX, le glisser-déposer et l’indicateur de chargement. Les endpoints JSON `/api/...` restent disponibles pour les scripts et les tests. Un redémarrage du serveur efface l’état des navigateurs (pas les fichiers ni les modèles de la bibliothèque) : la page revient à l’import.

## Modifier le calcul Python

Le site n’exécute pas les fichiers `.ipynb`. Il importe directement les modules Python de `website` ; modifier un notebook ne change donc pas le site automatiquement.

| Fichier | Rôle / modifications |
| --- | --- |
| `models.py` → `noyaux_candidats(n_dim)` | Liste des noyaux, valeurs initiales et bornes de leurs hyperparamètres. Supprimer une entrée du dictionnaire `signaux` retire un candidat ; en ajouter une ajoute un candidat. Garder au moins un candidat. |
| `models.py` → `GPRWrapper` | Normalisation des entrées / sorties, choix CPU / CUDA, ajustement et prédiction dans les unités originales. |
| `study.py` → `prepare_study` / `run_study` | Partage apprentissage-test, nombre de plis, relances d’optimisation, métriques et données des graphiques. |
| `gpu_model.py` | Calcul matriciel PyTorch du notebook GPU. À adapter si un nouveau type de noyau doit fonctionner sur CUDA. |
| `api.py` | Import des fichiers, lancement des analyses, conservation des modèles et prédiction des nouveaux points. |

Exemple : dans `noyaux_candidats`, remplacer la ligne du RBF par ceci pour rechercher chaque longueur de corrélation entre 0,1 et 100 :

```python
"RBF (ARD)": RBF(
    length_scale=np.ones(n_dim),
    length_scale_bounds=(1e-1, 1e2),
),
```

Pour les Matérn, modifier leur deuxième argument `(1e-2, 1e3)`, ou utiliser également le mot-clé `length_scale_bounds`. Une paire de bornes s’applique à toutes les colonnes encodées ; une matrice `(n_dim, 2)` permet des bornes différentes pour chaque entrée, dans l’ordre des variables sélectionnées sur le site. Choisir des bornes strictement positives et une valeur initiale à l’intérieur.

Les entrées sont standardisées avant l’ajustement : ces ℓᵢ sont exprimés dans l’espace normalisé, pas dans les unités originales des Xᵢ. Dans ce code, RBF et Matérn sont anisotropes (une longueur par entrée), tandis que RationalQuadratic utilise une seule longueur commune. `ConstantKernel` règle l’amplitude et `WhiteKernel` le bruit ; leurs valeurs initiales et bornes sont à la fin de `noyaux_candidats`.

Après une modification Python : arrêter le serveur avec `Ctrl+C`, puis relancer `./website/start.sh` depuis la racine du projet. Actualiser la page, réimporter les données et réentraîner le modèle. Le serveur n’active pas le rechargement automatique ; ses anciens modèles en mémoire ne changent pas quand un fichier est modifié. Les modifications HTML/CSS/JS ne nécessitent qu’une actualisation du navigateur.

Le CPU utilise les noyaux scikit-learn. Le backend CUDA actuel accepte uniquement `ConstantKernel * (RBF / Matérn ν=1,5 ou 2,5 / RationalQuadratic) + WhiteKernel` : l’ajout d’un autre noyau demande aussi une implémentation dans `gpu_model.py`, ou l’utilisation du CPU.


## Vérifications

```bash
cd website
.venv/bin/python -m unittest discover -s tests -v
```

Les notebooks et `main.py` ne sont pas modifiés. Les modules du site sont autonomes. Une modification Python ou d’un gabarit `web/views/*.html` nécessite un redémarrage ; une modification CSS/JS nécessite une actualisation du navigateur.

Les formules du noyau retenu sont rendues en LaTeX avec [KaTeX](https://katex.org/docs/api), livré dans `static/vendor/katex` (licence MIT) pour fonctionner hors ligne. Les couleurs et le survol du tableau relient les symboles aux paramètres ; en classification multiclasse, un sélecteur affiche les paramètres de chaque classifieur un contre tous.
