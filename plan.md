# Plan d'implémentation étape par étape

*24 septembre 2026*

Documents liés : [spec.md](spec.md) · [sujet.md](sujet.md) · [grille_evaluation.md](grille_evaluation.md)

## Vue d'ensemble

Quatorze étapes en six phases : on construit d'abord la prédiction (le plus simple), puis l'entraînement testé sur un jeu jouet avant les vraies données, puis la robustesse, les bonus et la soutenance.

```mermaid
flowchart LR
    A[1. Préparer<br/>étapes 0-1] --> B[2. Prédire<br/>étapes 2-4]
    B --> C[3. Entraîner<br/>étapes 5-8]
    C --> D[4. Finaliser<br/>étapes 9-10]
    D --> E[5. Bonus<br/>étapes 11-12]
    E --> F[6. Soutenance<br/>étape 13]
```

À la fin de chaque phase, le projet fonctionne et peut être commité : tu n'as jamais un gros bloc de code non testé.

**Pourquoi cet ordre**

- **La prédiction d'abord** : c'est une seule formule, elle fait passer le premier point de la grille (« affiche 0 avant l'entraînement ») et elle crée le module partagé que l'entraînement réutilisera.
- **Un jeu jouet avant les vraies données** : sur des points dont tu connais la droite exacte, un mauvais résultat ne peut venir que d'un bug dans ton algorithme. Sur data.csv, il pourrait aussi venir de l'échelle des données, et tu ne saurais pas lequel des deux corriger.
- **Rater volontairement sans normalisation** : voir l'échec de tes propres yeux est la meilleure préparation à la question « pourquoi normalises-tu ? ».
- **La robustesse avant les bonus** : les bonus ne sont évalués que si la partie obligatoire est parfaite, et un seul crash donne 0.

**Structure de chaque étape** : *Objectif* (ce que tu obtiens), *Explications* (ce qu'il faut comprendre), *À faire* (les actions), *Vérifier* (le test qui prouve que c'est fini). Les numéros de section (2.4, 7…) renvoient à [spec.md](spec.md).

## Phase 1 — Préparer

### Étape 0 — Mettre en place le dépôt

**Objectif** : un dépôt git propre, la structure de fichiers de la spec (section 4) et un Python qui tourne.

**Explications**

- Le correcteur fait un `git clone` dans un dossier vide : seul ce qui est commité existe. Un fichier présent chez toi mais absent du dépôt (data.csv oublié) fait échouer la soutenance.
- thetas.json est un **produit** de l'entraînement, pas une source. S'il est commité, la prédiction affichera un prix dès le premier lancement et le premier test de la grille échoue. D'où le .gitignore.
- La partie obligatoire doit tourner avec la seule bibliothèque standard de Python. matplotlib ne sert qu'aux bonus : si elle manque sur la machine du correcteur, seuls les bonus sont touchés.

**À faire**

1. Créer le dépôt et les fichiers vides : predict.py, train.py, model.py, README.md, dossier bonus/.
2. Copier data.csv (fourni en pièce jointe du sujet sur l'intra) à la racine.
3. Écrire le .gitignore : `thetas.json`, `__pycache__/`, `*.png` (graphiques générés), `.venv/`.
4. Vérifier la version : `python3 --version` (3.8 ou plus).
5. Premier commit.

**Vérifier** : `git clone <ton dépôt> /tmp/test && ls /tmp/test` montre data.csv et les scripts, et aucun thetas.json.

### Étape 1 — Explorer les données à la main

**Objectif** : connaître la forme des données avant d'écrire une ligne d'algorithme, et avoir une estimation des θ attendus.

**Explications**

- 24 voitures. Kilométrage de 22 899 à 240 000 (moyenne ≈ 101 066, écart-type ≈ 51 565). Prix de 3 650 à 8 290.
- Dans la formule de tmpθ1, l'erreur est multipliée par le kilométrage (~100 000), alors que dans tmpθ0 elle est multipliée par 1 : c'est l'origine du problème d'échelle traité à l'étape 7.
- Autour de 60 000 à 70 000 km, les prix vont de 6 390 à 8 290 : aucune droite ne peut passer par tous les points. Une erreur résiduelle est donc normale, et c'est même la preuve qu'il n'y a pas d'overfitting.
- **Estimation à l'œil** : à 0 km la tendance donne environ 8 500 €, à 240 000 km environ 3 350 €. Pente ≈ (3 350 − 8 500) / 240 000 ≈ −0,021. Tu sais donc d'avance que tu dois trouver θ0 ≈ 8 500 et θ1 ≈ −0,02 : tout résultat très différent signale un bug.

**À faire**

1. Ouvrir data.csv dans un éditeur : nom exact des colonnes (`km`, `price`), séparateur, présence d'un en-tête, type des valeurs (entiers).
2. Dans un shell Python, calculer min, max et moyenne de chaque colonne.
3. Optionnel mais conseillé par le sujet : un nuage de points rapide avec matplotlib. Il deviendra le bonus de l'étape 11.

**Vérifier** : tu sais répondre sans regarder à « combien de lignes ? », « dans quel sens va la tendance ? », « pourquoi une droite ne passe pas par tous les points ? » et « quel ordre de grandeur pour θ0 et θ1 ? ».

## Phase 2 — Prédire

### Étape 2 — La fonction estimate_price (model.py)

**Objectif** : la formule de l'hypothèse, écrite une seule fois et partagée par les deux programmes.

**Explications**

- Signature conseillée : `estimate_price(theta0, theta1, mileage)` qui renvoie `theta0 + theta1 * mileage`.
- Les θ sont passés en **paramètres**, pas lus dans des variables globales. L'entraînement l'appelle à chaque itération avec les θ du moment : c'est le sens de « uses your temporary, most recently computed theta0 and theta1 ».
- C'est une fonction **pure** : pas d'affichage, pas de fichier, même entrée donc même sortie. Elle se teste en une ligne et se réutilise partout.
- L'entraînement l'appellera avec des kilométrages normalisés (étape 8) : la formule est la même, seule l'échelle de x change.

**À faire** : écrire la fonction dans model.py, avec une docstring qui rappelle la formule du sujet.

**Vérifier** (dans un shell Python) : `estimate_price(0, 0, 50000)` vaut 0 ; `estimate_price(8500, -0.02, 100000)` vaut 6500 ; `estimate_price(1, 2, 3)` vaut 7.

### Étape 3 — Sauvegarder et charger les θ (model.py)

**Objectif** : deux fonctions, `save_thetas(path, theta0, theta1)` et `load_thetas(path)`.

**Explications**

- **Pourquoi un fichier** : train.py et predict.py sont deux processus séparés, sans mémoire commune. Le fichier est le canal le plus simple. En machine learning réel, c'est la *persistance du modèle* : on entraîne une fois, on enregistre, et le programme de production recharge.
- **Pourquoi JSON** : lisible à l'œil (le correcteur peut l'ouvrir), géré par la bibliothèque standard, aucun parseur à écrire.
- **Les trois cas du chargement** :
    - fichier absent : renvoyer (0.0, 0.0), c'est le cas normal avant entraînement ;
    - fichier valide : renvoyer les deux valeurs ;
    - fichier présent mais invalide : signaler une erreur. Renvoyer 0 en silence serait trompeur, on croirait le modèle simplement non entraîné.
- **Validation** : un objet JSON, les deux clés présentes, des nombres, finis. Deux pièges Python : `json.load` accepte `NaN` et `Infinity` par défaut, et `True` passe pour un entier (bool hérite de int).
- **Qui affiche l'erreur** : model.py lève une exception dédiée (par exemple `ThetaFileError`) ; c'est predict.py qui choisit le message et le code de sortie. Le module reste réutilisable.

**À faire** : implémenter les deux fonctions et l'exception.

**Vérifier**

- Aller-retour : sauvegarder (8499.6, -0.021449), recharger, retrouver les mêmes valeurs.
- Supprimer le fichier : on obtient (0.0, 0.0).
- Écrire à la main des fichiers invalides, chacun doit donner une erreur claire et aucun traceback : `{`, `{}`, `[]`, `{"theta0": "a", "theta1": 1}`, `{"theta0": NaN, "theta1": 0}`.
- Remplacer thetas.json par un dossier du même nom : erreur claire aussi.

### Étape 4 — Le programme predict.py

**Objectif** : le programme 1 complet. Le premier point de la grille passe.

**Explications**

- Déroulé : charger les θ, demander un kilométrage, valider, calculer, afficher.
- `input()` lève `EOFError` sur Ctrl-D et `KeyboardInterrupt` sur Ctrl-C. Les deux doivent être attrapés pour sortir proprement, sinon Python affiche un traceback, ce qui vaut 0.
- `float()` lève `ValueError` sur `abc` ou une saisie vide, mais accepte `nan`, `inf` et `1e400` (qui devient inf). Il faut donc rejeter explicitement les valeurs non finies avec `math.isfinite`, puis les négatives.
- Redemander en cas de saisie invalide est plus agréable que quitter. La boucle ne risque pas de tourner à l'infini : un Ctrl-D lève `EOFError` et fait sortir.
- Prix négatif : l'afficher avec un avertissement (spec section 5), sans le tronquer à 0.
- Mettre le code dans une fonction `main()` appelée sous `if __name__ == "__main__":`, pour pouvoir importer le fichier sans le lancer.

**À faire** : implémenter predict.py en s'appuyant sur `load_thetas` et `estimate_price`.

**Vérifier**

1. Sans thetas.json, saisir 50000 : affiche 0. C'est le test « Prediction before training » de la grille.
2. Écrire à la main un thetas.json `{"theta0": 8500, "theta1": -0.02}`, saisir 100000 : affiche 6500. Puis supprimer ce fichier.
3. Saisies invalides : vide, `abc`, `-5`, `nan`, `inf`, `1e400`, `50 000`. Chacune donne un message puis une nouvelle demande.
4. Ctrl-D puis Ctrl-C à l'invite : sortie propre, sans traceback.
5. Commit.

## Phase 3 — Entraîner

### Étape 5 — Lire le CSV (model.py)

**Objectif** : `load_dataset(path)` renvoie deux listes de floats, les kilométrages et les prix.

**Explications**

- Utilise le module `csv`, et de préférence `csv.DictReader` : il lit l'en-tête et te donne chaque ligne sous forme de dictionnaire, donc tu retrouves les colonnes par leur nom (`km`, `price`) et non par leur position.
- Rien n'est codé en dur : la grille vérifie que l'entraînement lit bien le fichier, et le sujet précise que l'algorithme doit marcher sur n'importe quel dataset.
- **Erreurs à couvrir** : fichier absent, sans droit de lecture, dossier à la place du fichier, en-tête sans `km` ou `price`, valeur non numérique ou non finie, moins de 2 lignes. Les lignes entièrement vides (retour à la ligne final) sont ignorées sans erreur.
- Donne le **numéro de ligne** dans les messages : avec `enumerate(reader, start=2)`, puisque la ligne 1 est l'en-tête.
- Comme à l'étape 3, lève une exception dédiée (`DatasetError`) et laisse train.py afficher le message.

**À faire** : implémenter `load_dataset` et l'exception.

**Vérifier**

- Sur data.csv : 24 valeurs dans chaque liste, la première paire vaut (240000.0, 3650.0).
- Fichiers de test fabriqués à la main : absent, vide, en-tête seul, une ligne `abc,100`, une ligne `100` sans prix, une ligne `nan,100`. Chacun donne un message avec le numéro de ligne quand il y en a un.

### Étape 6 — La descente de gradient, validée sur un jeu jouet (train.py)

**Objectif** : `gradient_descent(xs, ys, learning_rate, iterations)` qui renvoie (theta0, theta1), prouvée juste sur des données dont on connaît la réponse.

**Explications**

- **Le jeu jouet** : x = [0, 1, 2, 3, 4] et y = [1, 3, 5, 7, 9]. Ces points sont exactement sur la droite y = 1 + 2x : l'algorithme doit trouver θ0 = 1 et θ1 = 2.
- **Une itération à la main**, avec learning rate 0,1 et θ0 = θ1 = 0 au départ :
    - toutes les estimations valent 0, donc les erreurs (estimation − prix) valent −1, −3, −5, −7, −9 ;
    - somme des erreurs = −25, donc tmpθ0 = 0,1 × (−25) / 5 = −0,5 ;
    - somme des erreurs × x = 0 − 3 − 10 − 21 − 36 = −70, donc tmpθ1 = 0,1 × (−70) / 5 = −1,4 ;
    - θ0 = 0 − (−0,5) = 0,5 et θ1 = 0 − (−1,4) = 1,4.
- **Lire les signes** : les erreurs sont négatives parce que le modèle sous-estime. Les tmp sont donc négatifs, et les soustraire fait monter les θ, donc les estimations. Le gradient corrige toujours dans le bon sens.
- **La mise à jour simultanée** se voit dans la structure de la boucle : d'abord les deux sommes et les deux tmp, calculés avec les mêmes θ ; ensuite seulement les deux affectations. Nomme les variables `tmp_theta0` et `tmp_theta1` comme dans le sujet : c'est ce que le correcteur cherche.
- **Une fonction de coût pour déboguer** : `compute_cost(xs, ys, theta0, theta1)` = somme des erreurs² / (2m). Affiche-la toutes les 100 itérations : elle doit baisser à chaque fois. Ici elle passe de 16,5 au départ à 1,805 après la première itération.
- **Voir une divergence** : avec un learning rate de 0,3 sur ce même jeu, le coût monte dès la première itération (16,5 puis 16,8) et atteint 132 après 100 itérations. Les pas sont trop grands : on saute d'un bord du bol à l'autre en montant à chaque fois.

**À faire** : écrire `gradient_descent` et `compute_cost` dans train.py, avec un `main` provisoire qui tourne sur le jeu jouet.

**Vérifier**

- Après 1 itération : θ0 = 0,5 et θ1 = 1,4, comme le calcul à la main.
- Le coût baisse à chaque affichage.
- Après 1 000 itérations avec learning rate 0,1 : θ0 = 1,000000 et θ1 = 2,000000.
- Avec learning rate 0,3 : le coût augmente. Ajoute une détection (θ ou coût non fini, ou coût qui augmente) pour arrêter proprement ; elle resservira à l'étape 9.

### Étape 7 — Constater l'échec sans normalisation

**Objectif** : lancer ta descente de gradient sur les kilométrages bruts de data.csv, voir qu'elle échoue et comprendre pourquoi. Rien de cette étape ne reste dans le code.

**Explications**

- Learning rate 0,1 : les θ sont multipliés par environ un milliard à chaque itération et deviennent inf puis nan en une trentaine d'itérations.
- Learning rate 10⁻⁹ : les θ atteignent 10⁵² en 50 itérations.
- Learning rate 10⁻¹⁰ : c'est stable, mais après 1 000 itérations θ0 ≈ 0,0002 et θ1 ≈ +0,045. Une pente positive : le modèle dit que les voitures prennent de la valeur en roulant.
- **Pourquoi** : le pas sur θ1 est multiplié par des kilométrages de l'ordre de 100 000, celui sur θ0 par 1. Imagine une vallée très étroite dans une direction et très longue dans l'autre. Un pas assez court pour ne pas rebondir d'une paroi à l'autre de la partie étroite (θ1) est ridicule pour parcourir la longueur (θ0). θ1 trouve vite la meilleure pente pour une droite qui passe par l'origine, et θ0 ne bouge presque pas.

**À faire** : faire les trois essais, noter les résultats dans le README (excellent matériau pour la soutenance).

**Vérifier** : tu sais expliquer en deux phrases pourquoi un seul learning rate ne peut pas convenir aux deux θ sur ces données.

### Étape 8 — Ajouter la standardisation

**Objectif** : entraîner sur data.csv et obtenir θ0 ≈ 8 499,60 et θ1 ≈ −0,021449, utilisables tels quels par predict.py.

**Explications**

- μ = moyenne des kilométrages ; σ = racine de la moyenne des (km − μ)². Écris ces deux calculs toi-même, ils tiennent en trois lignes.
- x' = (km − μ) / σ a une moyenne de 0 et un écart-type de 1. Les deux directions du bol ont alors une courbure comparable et un learning rate de 0,1 converge en environ 200 itérations.
- On appelle **la même** `gradient_descent` qu'à l'étape 6, sans la modifier, sur (x', prix). C'est pour ça qu'on l'a validée sur le jeu jouet : si le résultat est faux maintenant, le bug est dans la normalisation, pas dans l'algorithme.
- L'entraînement renvoie a et b tels que prix ≈ a + b × x'. Pour revenir aux kilométrages réels, on remplace x' par sa définition et on regroupe :

$$
prix = a + b \cdot \frac{km - \mu}{\sigma} = \underbrace{\left(a - \frac{b \cdot \mu}{\sigma}\right)}_{\theta_0} + \underbrace{\frac{b}{\sigma}}_{\theta_1} \cdot km
$$

- On sauvegarde θ0 et θ1 déjà convertis. predict.py n'a pas besoin de savoir que la normalisation existe : il applique θ0 + θ1 × km.
- Les prix n'ont pas besoin d'être normalisés : le problème venait uniquement du multiplicateur de θ1.
- **En soutenance** : les formules du sujet sont appliquées telles quelles ; seule l'échelle des données d'entrée change pendant l'entraînement, et la conversion finale est exacte.

**À faire** : fonctions de moyenne, d'écart-type, de normalisation et de conversion ; brancher le tout dans le `main` de train.py à la place du jeu jouet ; appeler `save_thetas`.

**Vérifier**

- θ0 = 8 499,60 et θ1 = −0,021449, cohérents avec ton estimation à l'œil de l'étape 1.
- `python3 predict.py` puis 50000 : ≈ 7 427.
- Contrôle facultatif avec la formule exacte des moindres carrés (spec section 9), dans un script jetable non commité.
- Commit.

## Phase 4 — Finaliser

### Étape 9 — Rendre train.py robuste

**Objectif** : la version finale de train.py, avec options en ligne de commande et une réponse propre à chaque erreur de la spec (section 7).

**Explications**

- **Options** : `argparse` gère `--data`, `--lr` et `--iterations` avec leurs valeurs par défaut (data.csv, 0,1, 1 000). Sur un type invalide, argparse affiche l'usage et quitte avec le code 2 : c'est une sortie contrôlée, donc acceptable. Ajoute tes propres vérifications pour learning rate > 0 et fini, itérations > 0.
- **Avant l'entraînement** : si tous les kilométrages sont identiques, σ = 0 et la normalisation diviserait par zéro. On le teste et on s'arrête avec un message.
- **Pendant l'entraînement** : si un θ ou le coût devient non fini, on s'arrête avec « learning rate trop grand » et **on ne sauvegarde rien**. Un bon thetas.json existant ne doit jamais être écrasé par des valeurs absurdes.
- **À la sauvegarde** : attraper `OSError` (dossier en lecture seule, disque plein). Option propre : écrire dans un fichier temporaire puis le renommer avec `os.replace`, pour qu'une interruption ne laisse jamais un fichier à moitié écrit.
- **Ctrl-C** : attrapé dans le `main`, message « entraînement interrompu, rien n'a été sauvegardé », code 130 (convention Unix pour une interruption).
- **Piège des chemins** : si data.csv et thetas.json sont cherchés dans le dossier courant, lancer `python3 ft_linear_regression/train.py` depuis un autre dossier les cherche au mauvais endroit, et predict.py pourrait lire un autre thetas.json que celui écrit par train.py. Construis les chemins par défaut à partir du dossier du script (`os.path.dirname(os.path.abspath(__file__))`), dans model.py pour que les deux programmes partagent la même règle.

**À faire** : compléter train.py et model.py ; supprimer le `main` provisoire du jeu jouet (garde le jeu jouet dans un petit script de test si tu veux le montrer en soutenance).

**Vérifier** chaque ligne « train » du tableau de la spec (section 7) :

- `--data nexistepas.csv`, un CSV corrompu, un CSV où tous les km sont égaux : message, code 1.
- `--lr 5` : arrêt pour divergence, et thetas.json inchangé (compare son contenu avant et après).
- `--lr -1`, `--lr abc`, `--iterations 0`, `--iterations abc` : message d'usage.
- Dossier en lecture seule (`chmod -w`) : message d'erreur à la sauvegarde.
- `--iterations 100000000` puis Ctrl-C : sortie propre, rien de sauvegardé.
- Lancer train.py puis predict.py depuis un autre dossier : même résultat.

### Étape 10 — Tester comme le correcteur

**Objectif** : dérouler toute la grille sur un clone neuf, sans rien de ta machine de dev.

**Explications** : le correcteur suit la grille dans l'ordre et part d'un dépôt fraîchement cloné. Un test dans ton dossier de travail peut réussir grâce à un fichier non commité ou un thetas.json oublié. Seul un clone neuf reproduit ses conditions.

**À faire**

1. `rm -rf /tmp/eval && git clone <ton dépôt> /tmp/eval && cd /tmp/eval`
2. `grep -rnE "polyfit|lstsq|linregress|sklearn" .` : aucun résultat.
3. `python3 predict.py` puis 50000 : affiche 0.
4. `python3 train.py` : résumé avec θ0 ≈ 8 499,60 et θ1 ≈ −0,021449.
5. `python3 predict.py` puis 50000 : ≈ 7 427. Puis 22899 : ≈ 8 008 (7 990 dans le CSV). Puis 240000 : ≈ 3 352 (3 650 dans le CSV).
6. Relancer train.py : exactement les mêmes θ. L'algorithme est déterministe, un résultat différent signalerait un bug.
7. Rejouer toutes les saisies invalides de l'étape 4 et les erreurs de l'étape 9.

**Vérifier** : chaque ligne du tableau de la spec (section 9) est au vert. Si un seul point échoue, on le corrige avant de toucher aux bonus, qui ne seraient de toute façon pas évalués.

## Phase 5 — Bonus

### Étape 11 — Le graphique (bonus/plot.py)

**Objectif** : le nuage de points des données et la droite de régression sur le même graphique, soit deux des bonus de la grille.

**Explications**

- Avec `matplotlib.pyplot` : `scatter` pour les points, `plot` pour la droite. Une droite n'a besoin que de deux points : (km minimum, estimation) et (km maximum, estimation).
- Réutilise `load_dataset`, `load_thetas` et `estimate_price` de model.py : le graphique montre alors exactement ce que calcule predict.py. Comme plot.py est dans bonus/, Python ne trouve pas model.py tout seul : ajoute le dossier parent à `sys.path` en haut du script.
- Titre, axes avec unités (« Kilométrage (km) », « Prix (€) »), légende « données » / « régression ».
- Sans thetas.json : le nuage seul, plus un message « lancez train.py pour voir la droite ».
- Si matplotlib n'est pas installé, attrape l'`ImportError` et indique `pip install --user matplotlib`.
- Sans écran (session SSH) : une option `--save graph.png` qui appelle `savefig` au lieu d'ouvrir une fenêtre.
- **Bonus supplémentaire facile** : la courbe du coût J en fonction des itérations. train.py mémorise le coût à chaque itération et une option `--plot-cost` l'affiche. C'est la preuve visuelle que l'apprentissage converge.

**À faire** : écrire plot.py.

**Vérifier** : avant entraînement, le nuage seul s'affiche. Après, la droite descend, traverse le milieu du nuage et coupe l'axe vertical vers 8 500 €.

### Étape 12 — Le programme de précision (bonus/precision.py)

**Objectif** : afficher MAE, RMSE et R² du modèle sauvegardé, calculés sur data.csv (définitions dans la spec, section 8).

**Explications**

- Pour chaque voiture, le résidu vaut prix réel − prix estimé. Les trois métriques résument ces 24 résidus différemment.
- **MAE** (erreur absolue moyenne) : « en moyenne, le modèle se trompe de 558 € ». La plus facile à expliquer.
- **RMSE** (racine de l'erreur quadratique moyenne) : toujours ≥ MAE. Plus l'écart entre les deux est grand, plus quelques grosses erreurs pèsent. Ici 668 € contre 558 €.
- **Lien avec l'entraînement** : la fonction de coût J vaut exactement RMSE² / 2. Minimiser J pendant l'entraînement, c'est donc minimiser le RMSE. Bonne phrase pour la soutenance.
- **R²** compare ton modèle au modèle naïf « toujours prédire le prix moyen » (6 332 €). R² ≈ 0,733 : ta droite supprime 73 % de l'erreur quadratique du modèle naïf.
- **Modèle non entraîné** (θ = 0) : MAE = 6 332 € (on prédit 0 pour tout) et R² ≈ −24. Un R² négatif est valide : il signifie « pire que prédire la moyenne ». Affiche-le avec une note plutôt que de refuser.
- **Division par zéro** : si tous les prix du CSV sont identiques, la somme des écarts à la moyenne vaut 0 et R² n'est pas défini. À tester avant de diviser.
- **Limite honnête** : on mesure la précision sur les données qui ont servi à l'entraînement, ce qui est optimiste. La méthode rigoureuse garde une partie des données de côté (jeu de test). Avec 24 points, c'est peu utile ici, mais le dire en soutenance montre que tu as compris l'overfitting.

**À faire** : écrire precision.py avec trois petites fonctions, une par métrique.

**Vérifier** : MAE ≈ 558 €, RMSE ≈ 668 €, R² ≈ 0,733 après entraînement. Contrôle la MAE à la main sur deux ou trois voitures avec les prédictions de l'étape 10.

## Phase 6 — Soutenance

### Étape 13 — README, relecture et répétition

**Objectif** : pouvoir expliquer chaque ligne de ton code sans notes, et laisser un README qui documente tes choix.

**Explications**

- La grille demande de vérifier que tu connais ton sujet et ton code, et le chapitre IA du sujet exige de pouvoir défendre chaque décision. Il demande aussi d'être transparent sur l'usage de l'IA : si tu t'es aidé d'une IA (y compris pour ce plan), dis-le et précise pour quoi.
- Le correcteur peut te demander de modifier un paramètre en direct. Sache prévoir l'effet d'un changement de learning rate sur des données standardisées (σ calculé en divisant par m) :
    - 0,1 : convergence en environ 200 itérations ;
    - 1 : convergence exacte en **une seule** itération, car après standardisation le bol a la même courbure dans toutes les directions ;
    - 2 : les θ oscillent indéfiniment sans converger ;
    - au-delà de 2 : divergence.
- Du code mort compte : une ligne commentée contenant `polyfit` ou un ancien essai avec `numpy` peut faire douter le correcteur. Supprime-les.

**À faire**

1. Écrire le README : commandes d'utilisation, choix techniques (standardisation et pourquoi, learning rate, nombre d'itérations), résultats obtenus (θ, métriques), observations de l'étape 7, usage de l'IA.
2. Relire chaque fonction à voix haute : ce qu'elle fait, pourquoi elle existe, ce qui se passe en cas d'erreur.
3. Refaire sur papier l'itération à la main de l'étape 6 et la conversion des θ de l'étape 8.
4. Répéter les huit questions probables de la spec (section 9).
5. Retirer les affichages de debug superflus et le code mort.
6. Refaire l'étape 10 sur un clone neuf, juste avant de réserver la soutenance.

**Vérifier**

- Tu montres en moins de dix secondes : la formule dans predict.py, les variables `tmp_theta0` / `tmp_theta1`, la lecture du CSV, la sauvegarde des θ.
- Tu expliques au tableau pourquoi on normalise et comment on revient aux kilométrages réels.
- Un camarade essaie de faire planter tes programmes pendant cinq minutes, sans y parvenir.
