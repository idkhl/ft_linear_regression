# Spec — ft_linear_regression

*24 septembre 2026*

Documents liés : [plan.md](plan.md) · [sujet.md](sujet.md) · [grille_evaluation.md](grille_evaluation.md)

## 1. Contexte, but et intérêt

Le projet demande deux programmes : le premier apprend, à partir d'un fichier de voitures (kilométrage, prix), la droite qui relie le kilométrage au prix ; le second utilise cette droite pour estimer le prix d'une voiture à partir de son kilométrage.

**Pourquoi ce projet.** C'est le « hello world » du machine learning. Il contient en miniature toute la mécanique des modèles plus complexes, réseaux de neurones compris : un modèle avec des paramètres (ici θ0 et θ1), une mesure de l'erreur, et un algorithme, la descente de gradient, qui ajuste les paramètres pas à pas pour réduire cette erreur.

**Ce qu'il faut en retenir.**

- La séparation entre **entraînement** (on calcule les paramètres, une fois) et **prédiction** (on les utilise, autant de fois qu'on veut).
- Un programme qui « apprend » ne contient aucune règle écrite à la main : il fait baisser une erreur mesurée sur des exemples.
- En pratique, la mise à l'échelle des données (normalisation) décide si l'apprentissage marche ou non.

**Ce qui est évalué.** Pas la précision au centime. Le correcteur vérifie que tu as implémenté toi-même les formules du sujet, que θ0 et θ1 sont mis à jour simultanément, que les deux programmes communiquent par un fichier, et que tu sais expliquer ton code. Un seul crash pendant la soutenance donne 0.

## 2. Les notions à comprendre

Tout le projet repose sur sept idées : une hypothèse (la droite), une erreur (le coût), une méthode pour réduire l'erreur (le gradient), un réglage (le learning rate), une astuce indispensable (la normalisation), une règle de mise à jour (la simultanéité) et un risque à savoir nommer (l'overfitting).

### 2.1 Régression linéaire

Une **régression** prédit une valeur numérique continue (un prix) à partir d'une ou plusieurs variables d'entrée, appelées *features*. Ici il n'y en a qu'une : le kilométrage. **Linéaire** signifie que la relation cherchée est une droite. Intuition : plus une voiture a roulé, moins elle vaut ; on cherche la droite qui passe « au mieux » au milieu du nuage de points (km, prix).

### 2.2 L'hypothèse (le modèle)

$$
estimatePrice(x) = \theta_0 + \theta_1 \cdot x
$$

θ0 est l'ordonnée à l'origine : le prix estimé d'une voiture à 0 km. θ1 est la pente : la variation de prix par kilomètre, négative ici (par exemple −0,02 € par km, soit −2 000 € tous les 100 000 km). Entraîner le modèle, c'est trouver θ0 et θ1. Avant l'entraînement les deux valent 0, donc toute prédiction vaut 0.

### 2.3 L'erreur et la fonction de coût

Pour chaque voiture i, l'erreur (le *résidu*) vaut estimatePrice(km_i) − prix_i. On résume toutes les erreurs en un seul nombre, la **fonction de coût**, ici l'erreur quadratique moyenne divisée par 2 :

$$
J(\theta_0, \theta_1) = \frac{1}{2m} \sum_{i=0}^{m-1} \left( estimatePrice(km_i) - prix_i \right)^2
$$

- **m** est le nombre de lignes du dataset : c'est la réponse au « I let you guess what m is ».
- On élève au carré pour que les erreurs positives et négatives ne s'annulent pas, et pour pénaliser davantage les grosses erreurs.
- Le 1/2 sert seulement à simplifier la dérivée (le 2 de l'exposant s'annule).

Le meilleur modèle est celui dont les θ rendent J minimal. Le sujet n'impose pas de coder J, mais l'afficher pendant l'entraînement est ton meilleur outil de debug : il doit baisser à chaque itération.

### 2.4 La descente de gradient

Image : tu es sur une colline dans le brouillard et tu veux atteindre le point le plus bas. Tu sens la pente sous tes pieds, tu fais un pas vers le bas, et tu recommences. La colline, c'est la surface J(θ0, θ1). Pour une régression linéaire, cette surface est un bol avec un seul fond, donc la descente y arrive forcément si les pas sont bien réglés.

La pente dans chaque direction est donnée par les dérivées partielles de J, qui forment le **gradient** :

$$
\frac{\partial J}{\partial \theta_0} = \frac{1}{m} \sum_{i=0}^{m-1} \left( estimatePrice(km_i) - prix_i \right)
$$

$$
\frac{\partial J}{\partial \theta_1} = \frac{1}{m} \sum_{i=0}^{m-1} \left( estimatePrice(km_i) - prix_i \right) \cdot km_i
$$

Ce sont exactement les formules du sujet, multipliées par le learning rate. tmpθ0 et tmpθ1 sont donc la **taille du pas** dans chaque direction. Le sujet ne l'écrit pas, mais il faut les **soustraire** pour descendre : θ0 ← θ0 − tmpθ0 et θ1 ← θ1 − tmpθ1. Si tu les ajoutes, tu montes la colline et les valeurs explosent.

### 2.5 Le learning rate

C'est la longueur du pas. Trop petit, la convergence prend une éternité. Trop grand, on saute par-dessus le fond du bol : le coût augmente à chaque tour et les θ finissent en inf ou NaN. Sur des données normalisées, une valeur entre 0,01 et 1 fonctionne, avec quelques centaines à quelques milliers d'itérations.

### 2.6 La normalisation, piège n°1

Les kilométrages montent jusqu'à environ 240 000. Dans la formule de tmpθ1, l'erreur est multipliée par le kilométrage : le pas sur θ1 est environ 100 000 fois plus grand que celui sur θ0. Un learning rate unique ne peut pas convenir aux deux. S'il est assez petit pour que θ1 n'explose pas (de l'ordre de 10⁻¹⁰), θ0 n'avance presque plus.

La solution : entraîner sur des kilométrages ramenés à une petite échelle, puis convertir les θ obtenus pour qu'ils s'appliquent aux kilométrages réels. La **standardisation** (z-score) est recommandée :

$$
x' = \frac{x - \mu}{\sigma}
$$

μ est la moyenne des kilométrages et σ leur écart-type. L'entraînement sur x' donne deux valeurs a et b telles que prix ≈ a + b × x'. On revient aux kilométrages réels avec :

$$
\theta_1 = \frac{b}{\sigma} \qquad \theta_0 = a - \frac{b \cdot \mu}{\sigma}
$$

Alternative min-max : x' = (x − min) / (max − min), puis θ1 = b / (max − min) et θ0 = a − b × min / (max − min). Elle converge plus lentement mais fonctionne. Dans les deux cas, on sauvegarde les θ déjà convertis : le programme de prédiction applique alors la formule brute θ0 + θ1 × x, exactement ce que vérifie la grille.

### 2.7 La mise à jour simultanée

À chaque itération, tmpθ0 et tmpθ1 doivent être calculés avec les **mêmes** anciennes valeurs de θ0 et θ1.

- Faux : calculer tmpθ0, mettre à jour θ0, puis calculer tmpθ1 avec le nouveau θ0.
- Juste : calculer tmpθ0 et tmpθ1 dans deux variables temporaires, puis seulement affecter θ0 et θ1.

La grille vérifie ce point explicitement en cherchant ces variables temporaires dans ton code.

### 2.8 Overfitting et underfitting

L'**overfitting** (sur-apprentissage) : le modèle colle tellement aux données d'entraînement qu'il apprend aussi leur bruit. Il prédit parfaitement les points connus mais mal les nouveaux, typiquement avec un modèle trop flexible (un polynôme de degré 23 qui passe par les 24 points). L'**underfitting** est l'inverse : un modèle trop simple pour capturer la tendance.

Une droite à 2 paramètres sur 24 points ne peut pas vraiment overfitter : ses prédictions s'écartent forcément des prix du CSV. Si un programme renvoie exactement les prix du CSV, c'est suspect. La grille accorde un point bonus si tu sais l'expliquer.

## 3. Périmètre

Deux programmes obligatoires reliés par un fichier de paramètres, plus des bonus évalués seulement si la partie obligatoire est parfaite.

**Obligatoire**

- Programme de prédiction : demande un kilométrage, affiche le prix estimé avec θ0 + θ1 × km.
- Programme d'entraînement : lit le CSV, applique la descente de gradient avec les formules du sujet, sauvegarde θ0 et θ1.
- Un fichier de paramètres écrit par l'entraînement et lu par la prédiction.

**Bonus** (détaillés en section 8) : graphique des données, droite de régression sur le même graphique, programme de précision.

**Hors périmètre** : plusieurs features (régression multivariée), autres modèles, interface graphique, recherche automatique du meilleur learning rate.

**Contraintes**

- Langage libre. Cette spec suppose **Python 3** : le sujet conseille un langage qui facilite la visualisation, et matplotlib couvre les bonus.
- Aucune bibliothèque qui fait la régression à ta place. Interdits : numpy.polyfit, numpy.linalg.lstsq, scipy.stats.linregress, sklearn LinearRegression, statsmodels. La grille demande de stopper l'évaluation avec le flag triche (−42) dans ce cas.
- Autorisés : le module csv pour lire le fichier, json pour les paramètres, matplotlib pour les graphiques. Le dataset fait 24 lignes : du Python pur suffit et laisse chaque calcul visible pour le correcteur.
- Le chapitre IA du sujet exige que tu puisses expliquer et défendre chaque ligne. La grille vérifie que tu connais ton sujet et ton code.

## 4. Architecture du dépôt et formats

Deux scripts d'entrée et un module partagé ; les θ passent par un fichier JSON créé par l'entraînement et **jamais commité**.

```
ft_linear_regression/
├── predict.py        # programme 1 : prédiction
├── train.py          # programme 2 : entraînement
├── model.py          # estimate_price(), lecture/écriture des θ, lecture du CSV
├── data.csv          # dataset fourni avec le sujet
├── bonus/
│   ├── plot.py       # nuage de points + droite de régression
│   └── precision.py  # métriques de précision
├── README.md         # usage, choix (normalisation, learning rate)
└── .gitignore        # contient thetas.json
```

`estimate_price` est définie une seule fois dans model.py et utilisée par les deux programmes : c'est ce que le sujet veut dire par « the estimatePrice is the same as in our first program ».

| Fichier | Contenu | Écrit par | Lu par |
| --- | --- | --- | --- |
| data.csv | En-tête `km,price` puis 24 lignes d'entiers | fourni | train.py, bonus |
| thetas.json | `{"theta0": 8499.6, "theta1": -0.021449}` (θ déjà convertis pour des km réels) | train.py | predict.py, bonus |

Extrait du data.csv standard du projet (à vérifier sur ton fichier, il n'était pas joint) :

```csv
km,price
240000,3650
139800,3800
150500,4400
```

**Piège** : si thetas.json est présent dans le dépôt, le premier test de la grille (« la prédiction affiche 0 avant l'entraînement ») échoue. Mets-le dans .gitignore et teste toujours sur un `git clone` neuf.

## 5. Programme de prédiction (predict.py)

Il lit θ0 et θ1 (0 et 0 si aucun fichier), demande un kilométrage et affiche θ0 + θ1 × km.

**Comportement**

1. Charger thetas.json. S'il est absent, θ0 = θ1 = 0 : c'est le cas normal avant entraînement, pas une erreur. S'il est illisible ou incomplet, afficher « paramètres invalides, relancez train.py » et quitter avec le code 1.
2. Afficher l'invite `Entrez un kilométrage : `.
3. Valider la saisie : un nombre fini et ≥ 0. Sinon, message explicite et nouvelle demande.
4. Calculer `estimate_price(theta0, theta1, km)` et afficher le résultat, par exemple `Prix estimé pour 50000 km : 7427 €`.
5. Si le prix calculé est négatif (au-delà d'environ 396 000 km avec les θ attendus), afficher la valeur quand même, suivie d'un avertissement : le modèle n'a pas de sens loin de la plage des données. On ne tronque pas à 0, pour que la formule reste lisible par le correcteur.

**Résultats attendus** avec le data.csv standard (θ0 ≈ 8 499,6 ; θ1 ≈ −0,021449) :

| Saisie | Avant entraînement | Après entraînement | Prix dans le CSV |
| --- | --- | --- | --- |
| 50000 | 0 | ≈ 7 427 | absent |
| 22899 | 0 | ≈ 8 008 | 7 990 |
| 240000 | 0 | ≈ 3 352 | 3 650 |
| 0 | 0 | ≈ 8 500 | absent |

L'écart avec le CSV est normal : une droite ne passe pas par tous les points.

## 6. Programme d'entraînement (train.py)

Il lit data.csv, standardise les kilométrages, fait 1 000 itérations de descente de gradient (learning rate 0,1) avec mise à jour simultanée, reconvertit les θ pour des km réels et les sauvegarde.

```mermaid
flowchart LR
    A[Lire data.csv] --> B[Standardiser les km<br/>μ, σ]
    B --> C[θ = 0, 0]
    C --> D[Itération :<br/>tmpθ0, tmpθ1]
    D --> E[θ0, θ1 mis à jour<br/>ensemble]
    E -->|N fois| D
    E --> F[Reconvertir<br/>pour km réels]
    F --> G[Écrire thetas.json]
```

La boucle D → E est la descente de gradient ; tout le reste est de la préparation ou de la sauvegarde.

**Algorithme (pseudo-code)**

```
lire (km[i], prix[i]) depuis data.csv ; m = nombre de lignes
mu = moyenne(km) ; sigma = écart-type(km)
x[i] = (km[i] - mu) / sigma

theta0 = 0 ; theta1 = 0
répéter N fois :
    somme0 = 0 ; somme1 = 0
    pour i de 0 à m-1 :
        erreur = estimate_price(theta0, theta1, x[i]) - prix[i]
        somme0 += erreur
        somme1 += erreur * x[i]
    tmp_theta0 = learning_rate * somme0 / m      # formule du sujet
    tmp_theta1 = learning_rate * somme1 / m      # formule du sujet
    theta0 = theta0 - tmp_theta0                 # mise à jour simultanée :
    theta1 = theta1 - tmp_theta1                 # après les DEUX calculs
    (optionnel) coût J, arrêt si inf/NaN

theta1_final = theta1 / sigma
theta0_final = theta0 - theta1 * mu / sigma
écrire {theta0: theta0_final, theta1: theta1_final} dans thetas.json
```

**Paramètres**

| Paramètre | Défaut | Option CLI | Validation |
| --- | --- | --- | --- |
| Fichier de données | data.csv | `--data` | existe, lisible |
| Learning rate | 0,1 | `--lr` | nombre > 0 |
| Itérations | 1 000 | `--iterations` | entier > 0 |

Avec la standardisation et un learning rate de 0,1, 200 itérations suffisent déjà à atteindre θ0 = 8 499,60 et θ1 = −0,021449 ; 1 000 laisse de la marge. En min-max, il en faut environ 5 000 au même learning rate (à 1 000, θ0 plafonne vers 8 477).

**Pourquoi la normalisation n'est pas optionnelle en pratique.** Sans elle, un learning rate de 10⁻⁹ fait exploser les θ vers 10⁵². Un learning rate de 10⁻¹⁰ reste stable mais donne après 1 000 itérations θ0 ≈ 0,0002 et θ1 ≈ +0,045 : une pente positive, donc un modèle où les voitures prennent de la valeur en roulant.

**Sortie console** : θ0, θ1, nombre d'itérations et coût final, par exemple `Entraînement terminé : theta0 = 8499.60, theta1 = -0.021449 (1000 itérations)`.

## 7. Robustesse et gestion des erreurs

Toute terminaison non contrôlée pendant la soutenance vaut 0 ; en Python, un traceback affiché compte comme tel. Chaque cas ci-dessous doit produire un message clair et une sortie propre.

| Situation | Programme | Comportement attendu |
| --- | --- | --- |
| thetas.json absent | predict | θ = 0, affiche 0 (cas normal) |
| thetas.json corrompu, clé manquante, valeur non numérique | predict | message « relancez train.py », code 1 |
| Saisie vide, lettres, négative, `inf`, `nan` | predict | message, nouvelle demande |
| Ctrl-D (EOF) ou Ctrl-C | les deux | message court, sortie sans traceback |
| data.csv absent ou sans droit de lecture | train | message avec le chemin, code 1 |
| CSV vide, en-tête seul, ligne malformée, valeur non numérique | train | message avec le numéro de ligne, code 1 |
| Kilométrages tous identiques (σ = 0) | train | message, code 1 (sinon division par zéro) |
| Moins de 2 lignes de données | train | message, code 1 |
| Divergence : θ ou coût en inf/NaN | train | message « learning rate trop grand », rien n'est sauvegardé |
| Écriture de thetas.json impossible | train | message, code 1 |
| Option CLI invalide (`--lr -1`, `--iterations abc`) | train | message d'usage, code 2 |

Piège Python : `float("nan")` et `float("inf")` sont acceptés sans erreur, il faut les rejeter explicitement avec `math.isfinite`. Préfère des vérifications ciblées à un grand `try/except` global qui masquerait les vrais bugs ; seul le Ctrl-C mérite un attrapage au niveau du `main`.

## 8. Bonus

Trois bonus attendus, notés sur 5 par la grille, et seulement si toute la partie obligatoire passe.

**Graphique (bonus/plot.py)**

- Nuage de points km / prix issus de data.csv, axes titrés avec leurs unités.
- Sur le même graphique, la droite θ0 + θ1 × x lue dans thetas.json. Deux points suffisent pour la tracer : km minimum et km maximum.
- Sans thetas.json : afficher le nuage seul et un message « lancez train.py pour voir la droite ».
- Sans écran (session SSH) : enregistrer un PNG au lieu d'ouvrir une fenêtre.

**Programme de précision (bonus/precision.py)** : compare les prédictions aux prix du CSV et affiche trois métriques.

| Métrique | Définition | Lecture | Valeur attendue |
| --- | --- | --- | --- |
| MAE | moyenne des \|erreur\| | erreur moyenne, en € | ≈ 558 € |
| RMSE | racine de la moyenne des erreurs² | comme la MAE mais pénalise les grosses erreurs, en € | ≈ 668 € |
| R² | 1 − SS_res / SS_tot | part des variations de prix expliquée par le km ; 1 = parfait, 0 = pas mieux que la moyenne | ≈ 0,733 |

$$
R^2 = 1 - \frac{\sum_i (prix_i - estimatePrice(km_i))^2}{\sum_i (prix_i - \overline{prix})^2}
$$

Un R² de 0,73 signifie que le kilométrage explique environ 73 % des écarts de prix ; le reste vient de ce que le modèle ignore (modèle, état, options).

**Autres bonus possibles** (la grille laisse « ... ») : courbe du coût J en fonction des itérations, animation de la droite pendant l'entraînement, options CLI documentées.

## 9. Plan de test et soutenance

Avant chaque soutenance, rejoue la grille toi-même, dans son ordre, sur un `git clone` neuf dans un dossier vide.

| Étape de la grille | Ce que tu fais | Critère de réussite |
| --- | --- | --- |
| Préliminaires | `git clone` dans un dossier vide ; chercher polyfit, lstsq, linregress, sklearn dans le code | 2 programmes présents, aucune lib interdite, pas de thetas.json |
| Prédiction avant entraînement | `python3 predict.py`, saisir 50000 | affiche 0 ; formule θ0 + θ1 × x visible dans le code |
| Phase d'entraînement | `python3 train.py`, montrer la boucle | formules du sujet reconnaissables, thetas.json écrit |
| Lecture du CSV | montrer la fonction de lecture | les données viennent de data.csv, rien n'est codé en dur |
| Mise à jour simultanée | montrer tmp_theta0 et tmp_theta1 | les deux calculés avant toute affectation de θ |
| Prédiction après entraînement | `python3 predict.py`, saisir 50000 puis des km du CSV | ≈ 7 427 ; prix proches du CSV sans être identiques |
| Robustesse | rejouer les cas de la section 7 | aucun traceback, aucun blocage |
| Bonus | lancer plot.py et precision.py | graphique lisible, métriques cohérentes |

**Vérifier ton résultat.** Il existe une formule exacte (moindres carrés) : θ1 = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)² et θ0 = ȳ − θ1 × x̄. Sers-t'en pour contrôler tes θ dans un tableur ou un script jetable, mais ne la mets pas dans train.py : le correcteur doit y voir la descente de gradient.

**Questions probables en soutenance**

1. Que vaut m ? Le nombre de lignes de données, 24 ici.
2. Pourquoi soustraire tmpθ ? Le gradient indique la direction de la montée ; on va à l'opposé pour réduire l'erreur.
3. D'où viennent les formules ? Ce sont les dérivées partielles de la fonction de coût J (section 2.4).
4. Pourquoi normaliser, et comment reviens-tu aux km réels ? Section 2.6 : échelles trop différentes entre θ0 et θ1, puis θ1 = b / σ et θ0 = a − b × μ / σ.
5. Pourquoi la mise à jour simultanée ? Sinon le second gradient est calculé sur un point qui n'est plus celui du premier : ce n'est plus la descente de gradient définie par le sujet.
6. Learning rate trop grand ou trop petit ? Divergence vers inf/NaN d'un côté, convergence interminable de l'autre.
7. Comment sais-tu que ça a convergé ? Le coût ne baisse plus et les θ ne bougent plus d'une itération à l'autre.
8. Qu'est-ce que l'overfitting ? Section 2.8, point bonus à la clé.
