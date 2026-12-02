# Projet Datamining — Sujet 8 : Le Dôme

Projet de fin de module Datamining (B3).

Le Dôme est une salle de spectacle fictive qui accueille près de 100 événements par saison. Deux problèmes reviennent à chaque comité : les files d'attente saturent certains créneaux pendant que d'autres entrées restent vides, et le partenaire restauration commande ses stocks sans savoir ce qui va se passer. La direction nous ouvre ses fichiers et nous pose neuf questions pour arrêter de piloter à l'intuition.

## Équipe

| Membre | Questions |
|---|---|
| Mehdi Tebib | Q1, Q2 |
| Lounes Djenad | Q3, Q4 |
| Moussa Tahtat | Q5, Q6 |
| Aimad Cheurfa | Q7, Q8 |
| Rayane Boukherrouf | Audit, nettoyage, Q9 et synthèse |

## Installation

1. Cloner le dépôt
2. Créer un environnement virtuel : `python -m venv venv`
3. L'activer :
   - Windows : `venv\Scripts\activate`
   - Mac / Linux : `source venv/bin/activate`
4. Installer les dépendances : `pip install -r requirements.txt`

## Organisation du dépôt

- `data/raw/` : fichiers fournis par Le Dôme (`Dome_evenements.csv`, `Dome_billets.csv`), jamais modifiés
- `data/processed/` : fichiers nettoyés, produits par `preprocessing.ipynb`
- `notebooks/` :
  - `eda_evenements.ipynb` : audit du fichier des événements
  - `eda_billets.ipynb` : audit du fichier des billets
  - `preprocessing.ipynb` : nettoyage et enregistrement des fichiers propres
  - `Question1.ipynb` : ce qui fait le remplissage
  - `Question2.ipynb` : effet d'une hausse de prix de 10 %
  - `Question3_4.ipynb` : prévision des ventes trois mois avant, et fiabilité par genre
  - `Question5.ipynb` : prévision de la consommation au bar
  - `Question6.ipynb` : ciblage des 3 000 offres par soirée
  - `Question7_8.ipynb` : types de public et leviers
  - `Question9.ipynb` : concentration en salle, entrées et comportements hors norme
- `docs/figures/` : graphiques exportés des questions 3 et 4
- `slides/` : PDF de la soutenance

## Ordre d'exécution

1. `eda_evenements.ipynb` et `eda_billets.ipynb` (facultatif : ils constatent, ils ne modifient rien)
2. `preprocessing.ipynb` : **obligatoire avant toute analyse**, il produit les fichiers de `data/processed/`
3. Les notebooks des questions, dans n'importe quel ordre : ils partent uniquement des fichiers nettoyés

À la relecture des fichiers nettoyés, la date doit être reconvertie, car le format CSV ne conserve pas les types :

```python
pd.read_csv('../data/processed/evenements_clean.csv', parse_dates=['date'])
```

## Méthodes utilisées

Conformément aux consignes, chaque réponse s'appuie sur une méthode vue en cours : **régression linéaire**, **KNN**, **k-means** et **DBSCAN**, évalués avec les outils du cours (comparaison à une référence simple, validation croisée présentée en moyenne ± écart-type, MAE, R², F1, ROC-AUC, silhouette). Aucun test statistique hors cours n'est utilisé : quand il fallait savoir si un écart est solide, nous avons refait la mesure sur plusieurs découpages des données.

---

## 1. Démarche sur les données

Les fichiers sont livrés tels qu'ils sortent du système de l'entreprise. Nous avons suivi la démarche classique d'un projet de data mining (phases « compréhension des données » puis « préparation des données » du cycle CRISP-DM) :

1. **Audit** de chaque fichier, sans rien modifier : constat chiffré de chaque problème (doublons, valeurs manquantes, valeurs impossibles, unités, cohérence entre colonnes et entre fichiers).
2. **Nettoyage** dans un notebook unique, qui applique les décisions de l'audit et les vérifie par des contrôles automatiques (`assert`).

Chaque décision tient en une phrase et renvoie au constat qui la justifie. Le détail complet se trouve dans les tableaux récapitulatifs à la fin de chaque notebook d'audit.

### 1.1 Audit du fichier des événements (`eda_evenements.ipynb`)

98 lignes, 8 colonnes, conforme au sujet.

| Problème | Constat | Décision | Justification |
|---|---|---|---|
| Doublons | 2 lignes identiques (EV331, EV340) | Supprimer les copies (98 → 96) | Même événement compté deux fois |
| Type de `billets_vendus` | Lu en décimal, toutes les valeurs sont entières | Convertir en entier | Format d'export (valeurs écrites avec « .0 »), aucune perte |
| Notoriété manquante | 2 valeurs (EV362, EV303) | Imputer par la médiane du genre | La médiane est robuste pour une colonne asymétrique |
| 0 billet vendu | 3 événements (EV374, EV303, EV355), tous isolés du reste de la distribution | Reportée, puis résolue par l'audit des billets (voir 1.2) | Il fallait vérifier s'il s'agissait d'annulations |
| Dépassement de capacité | 0 sur 98 | Aucune | Ventes cohérentes avec la jauge |
| Événements complets | 5 événements, dont 4 en configuration 6 500 places | Conserver, signaler | Effet plafond : leurs ventes mesurent la jauge, pas la demande (Q2, Q3) |
| Date / `jour_semaine` | 81 incohérences sur 98, soit le niveau du hasard (≈ 14 concordances attendues, 17 observées) | Retenir `jour_semaine` pour l'analyse par jour | Profil réaliste (samedi dominant, aucun lundi), alors que la date donne une répartition uniforme sur les 7 jours |
| Plage de dates | Du 01/09/2025 au 16/09/2026, aucune date illisible | Aucune | Une saison couverte |
| Prix | De 18 € à 137 €, aucune valeur isolée | Aucune | Valeurs plausibles en euros |
| Capacité | 3 configurations (6 500, 9 800, 15 800 places) | Traiter comme catégorielle | Ce sont des jauges, pas une variable continue |
| Genre, jour | Aucune valeur manquante ni écriture incohérente | Aucune | Colonnes propres |

**Le point le plus important : la date et le jour de la semaine se contredisent.** Seuls 17 événements sur 98 ont un `jour_semaine` qui correspond à leur date, soit à peine plus que le hasard. Calculée à partir de la date, la programmation serait parfaitement uniforme (13 à 15 événements chaque jour, lundi compris), ce qui est peu plausible pour une salle de spectacle. `jour_semaine` présente au contraire un profil réaliste. L'écart de remplissage entre le meilleur et le pire jour est comparable pour les deux colonnes (13,5 et 15,1 points) : il ne permet de départager aucune des deux. La décision repose donc sur la plausibilité, et ce choix est signalé comme une limite.

### 1.2 Audit du fichier des billets (`eda_billets.ipynb`)

820 lignes, 12 colonnes, conforme au sujet.

| Problème | Constat | Décision | Justification |
|---|---|---|---|
| Doublons | 120 lignes identiques sur 820 (≈ 15 %), chacune en double | Supprimer les copies (820 → 700) | Ne pas fausser les statistiques ni surestimer les modèles (une copie en entraînement, l'autre en test) |
| Variables catégorielles | `zone` (4 modalités), `deja_venu` et `revient_saison_suivante` (oui / non) propres | Aucune | Colonnes propres |
| Information postérieure à l'achat | `revient_saison_suivante` n'est connue qu'après la saison | Exclue des variables explicatives de Q5 | Éviter une fuite de données |
| Âge manquant | 19 valeurs (14 billets uniques), réparties dans toutes les zones | Imputer par la médiane, avec un indicateur `age_inconnu` | Conserver les billets sans masquer qu'ils sont imputés |
| Âge de 12 ans | 48 billets à exactement 12 ans contre 9 à 13 ans ; ces « 12 ans » consomment plus au bar que les adultes (9,74 € contre 7,00 €) | Traité comme inconnu, puis imputé | Valeur plancher ou par défaut, pas un âge réel |
| Consommation manquante | 16 valeurs (14 billets uniques), profil proche de celui des consommateurs | Pas d'imputation ; billets exclus de Q5 | Un `NaN` n'est pas un 0, et c'est la cible de Q5 |
| Consommation à 0 € | 83 billets | Conserver | Valeur réelle : le spectateur n'a rien consommé |
| Prix à 0 € | 4 lignes (3 billets uniques), isolées du prix suivant (12 €) | Conserver, indicateur `invitation` | Invitations probables, à exclure des analyses de prix |
| Prix de 12 € | 28 billets empilés sur 12 €, distribution coupée à gauche | Conserver, indicateur `prix_plancher` | Plancher appliqué par le système : la vraie valeur est ≤ 12 € |
| Arrivées négatives | 33 lignes (30 billets uniques), retards de 1 à 20 minutes | Conserver | Retardataires plausibles, utiles pour Q9 |
| Délai d'achat | De 0 à 187 jours, sans rupture | Aucune | Valeurs plausibles |
| Consommation en loge | De 18 à 36 € (moyenne 28 €) contre 5 à 6 € ailleurs | Conserver | Segment réel, prédicteur clé pour Q5 et Q6 |
| Position dans la salle | Anneaux concentriques sans recouvrement (fosse, loge, gradin bas, gradin haut) | Aucune | Positions cohérentes avec les zones et avec des mètres |
| Lien avec les événements | 0 billet orphelin ; 94 événements sur 96 représentés | Aucune | Clé de liaison fiable |
| Événements à 0 billet vendu | EV374, EV303 et EV355 ont 12, 7 et 6 billets dans l'échantillon (moyenne : 8,7) | `billets_vendus` passé à inconnu ; ces événements sont exclus de Q1 à Q4 | Des spectateurs étaient présents : ce ne sont pas des annulations |
| Prix payé contre prix moyen | Rapport moyen 1,00 (de 0,59 à 1,49), sans facteur rond | Aucune | Les deux fichiers concordent |
| Représentativité | L'échantillon représente 0,15 % des ventes et n'est pas proportionnel aux ventes (corrélation 0,07) | Signaler dans les limites | Chaque événement pèse à peu près autant |

**Les deux découvertes principales de cet audit :**
- **Deux colonnes sont plafonnées par le bas** : l'âge s'empile sur 12 ans et le prix sur 12 €. Ce n'est visible qu'en regardant combien de billets tombent exactement sur la valeur minimale, et pas dans les statistiques descriptives.
- **La loge forme un segment à part** : tous les billets consommant plus de 20 € au bar sont en loge.

### 1.3 Nettoyage (`preprocessing.ipynb`)

Le notebook lit les fichiers bruts, applique les décisions dans un ordre précis (les doublons d'abord, pour que tous les calculs portent sur des lignes uniques ; les âges de 12 ans passés à inconnu avant l'imputation, pour ne pas fausser la médiane), vérifie le résultat, puis enregistre les fichiers propres.

**Événements** (`evenements_clean.csv`, 96 lignes, 9 colonnes) :
- suppression des 2 doublons ;
- ventes des 3 événements à 0 billet passées à inconnu ;
- `billets_vendus` converti en entier (`Int64`, qui accepte les valeurs manquantes) ;
- 2 notoriétés imputées par la médiane de leur genre ;
- date convertie ;
- ajout du **taux de remplissage** (billets vendus / capacité), qui va de 23,5 % à 100 % (moyenne 58 %, médiane 56 %).

**Billets** (`billets_clean.csv`, 700 lignes, 15 colonnes) :
- suppression des 120 doublons ;
- 36 âges à 12 ans passés à inconnu, soit 50 âges inconnus au total ;
- indicateur `age_inconnu`, puis imputation par la médiane (35 ans) ;
- indicateurs `prix_plancher` (26 billets) et `invitation` (3 billets) ;
- consommation au bar non modifiée (14 valeurs inconnues, 72 billets à 0 €) ;
- `deja_venu` et `revient_saison_suivante` converties en booléens.

**Vérifications** : une série de contrôles `assert` fait échouer le notebook si le résultat n'est pas celui attendu (nombre de lignes, identifiants uniques, absence d'âge à 12 ans, type numérique de l'âge, consommation non imputée, taux de remplissage ≤ 100 %, billets rattachés à un événement existant).

---

## 2. Les neuf questions

### Q1 — Qu'est-ce qui fait vraiment le remplissage ?

Notebook : `Question1.ipynb`

**Ce que nous avons compris de la question.** La programmation pense que c'est l'artiste qui remplit la salle, l'exploitation pense que c'est le jour de la semaine. Il faut mesurer le poids de chaque facteur à caractéristiques égales, pour départager les deux équipes.

**Méthode.**
1. **Cible** : le taux de remplissage (billets vendus / capacité), pour comparer des salles de tailles différentes. 93 événements (les 3 soirées à ventes inconnues sont exclues).
2. **Régression linéaire** du taux de remplissage sur la notoriété de l'artiste, le prix moyen, le genre, le jour et la capacité (traitée comme une catégorie).
3. **Importance de chaque facteur** : on retire chaque facteur à tour de rôle et on mesure ce que le modèle perd en R² ajusté. Plus la perte est grande, plus le facteur compte.
4. **Comparaison** avec un KNN et avec une simple moyenne, en validation croisée à 5 plis.

**Pourquoi ces choix.** La régression linéaire donne l'effet de chaque facteur « toutes choses égales par ailleurs », ce qui répond directement au débat. Retirer chaque facteur permet de comparer l'artiste et le jour sur la même échelle, alors que leurs coefficients ne sont pas dans la même unité.

**Résultats.**

| Facteur retiré | Perte de R² ajusté | Effet à caractéristiques égales |
|---|---|---|
| Capacité de la salle | **0,410** | −34,5 points pour 15 800 places face à 6 500 (−20,7 pour 9 800) |
| Notoriété de l'artiste | **0,317** | +11 points pour un écart-type de notoriété (28 points) |
| Jour de la semaine | 0,038 | −10 à −12 points du mardi au jeudi face au samedi |
| Prix moyen | 0,020 | −3 points pour un écart-type de prix (28 €) |
| Genre | 0,012 | seul le rap se distingue (−10 points face au concert pop) |

**Vérifications.**
- La régression explique 64 % du remplissage en validation croisée (R² de 0,64 ± 0,18, erreur moyenne de 8,6 points), contre 0,52 ± 0,08 pour le KNN : une relation linéaire suffit.
- Les coefficients de la notoriété et du prix sont presque identiques sans les 5 événements complets, dont le remplissage est plafonné à 100 %.

**Conclusion.** C'est l'artiste qui compte, environ 8 fois plus que le jour : la programmation a raison. Mais le premier facteur est la taille de la salle, qui est un choix de lieu et non une caractéristique de l'événement.

**Recommandation.** Choisir la salle selon la notoriété de l'artiste (les grandes salles pour les artistes les plus connus) et réserver le samedi aux événements dont le remplissage est incertain.

---

### Q2 — Augmenter le prix de 10 % changerait-il les ventes ?

Notebook : `Question2.ipynb`

**Ce que nous avons compris de la question.** La direction voudrait augmenter les prix de 10 % et affirme que cela ne changerait rien aux ventes. La question est de savoir si les données permettent de **soutenir** cette affirmation, pas seulement d'estimer un effet.

**Méthode.**
1. **Modèle** : régression linéaire des billets vendus sur le prix, la notoriété, le genre, le jour et la capacité ; comparée à un KNN et à une simple moyenne en validation croisée à 5 plis.
2. **Simulation** : on augmente le prix de 10 % (+7 € en moyenne) et on compare les ventes prévues avant et après.
3. **Marge d'erreur** : la simulation est refaite sur 50 découpages différents (10 validations croisées à 5 plis), en mesurant à chaque fois l'effet sur les événements mis de côté.
4. **Seuil de chiffre d'affaires** : le chiffre d'affaires baisse seulement si les ventes baissent de plus de 9,1 % (1 − 1 / 1,10).

**Pourquoi ces choix.** Un seul chiffre ne dit pas s'il est stable. Refaire la mesure sur 50 découpages montre si l'effet change de signe d'un découpage à l'autre (on ne pourrait rien conclure) ou s'il est toujours du même côté.

**Résultats.**

| Modèle | R² (validation croisée) | Erreur moyenne |
|---|---|---|
| Régression linéaire | **0,64 ± 0,12** | 805 billets |
| Régression sans le jour | 0,60 ± 0,13 | 852 billets |
| KNN | 0,43 ± 0,27 | 987 billets |
| Simple moyenne | −0,11 ± 0,10 | 1 380 billets |

- Effet de +10 % sur les ventes : **−1,33 % ± 0,30 %**, de −2,1 % à −0,6 % selon le découpage, négatif sur les **50 découpages sur 50**.
- Ventes moyennes : de 5 726 à 5 649 billets par événement, soit 77 de moins.
- Chiffre d'affaires de la billetterie : de **+7,7 % à +9,3 %** selon le découpage (+8,3 % en moyenne), très loin du seuil de −9,1 %.
- Le KNN ne voit aucun effet pour 47 événements sur 93 : une hausse de 10 % ne change pas leurs voisins. Ce n'est pas une absence d'effet, c'est une limite de la méthode : la conclusion repose sur la régression linéaire.

**Conclusion.** Non, les données ne permettent pas de soutenir qu'une hausse de 10 % ne changerait rien : la baisse des ventes est réelle, mais faible. Le chiffre d'affaires augmenterait d'environ 8 %.

**Recommandation.** La hausse est défendable financièrement, mais il ne faut pas l'annoncer comme sans effet. L'appliquer d'abord sur quelques dates, et comparer avec des événements restés au prix actuel.

**Limites.** Les données sont observées : le prix est fixé selon l'artiste et la salle, donc l'effet mesuré n'est pas une cause prouvée. Les soirées complètes cachent une partie de la demande. Pour les événements les plus chers, +10 % dépasse les prix observés (137 € deviennent 151 €) : le modèle extrapole.

---

### Q3 — Combien de billets annoncer au producteur trois mois avant ?

Notebook : `Question3_4.ipynb`

**Ce que nous avons compris de la question.** Trois mois avant la date, il faut annoncer au producteur un nombre de billets. Une annonce sérieuse donne un chiffre **et** sa marge d'erreur, en n'utilisant que ce qui est connu à J-90.

**Méthode.**
1. **Variables connues à J-90** : genre, jour, capacité, prix moyen et notoriété. Les billets déjà vendus sont exclus (fuite de données).
2. **Cible** : le taux de remplissage, ensuite multiplié par la capacité pour obtenir un nombre de billets.
3. **Trois approches comparées** : régression linéaire, KNN et simple moyenne de la saison, en validation croisée à 5 plis répétée 30 fois.
4. **Marge** : les erreurs faites sur des événements que le modèle n'avait pas vus donnent une fourchette qui contient 8 annonces sur 10 (du 10e au 90e centile des erreurs).

**Pourquoi ces choix.** Prédire le taux plutôt que le nombre de billets permet de comparer des salles de tailles différentes. Une marge issue d'erreurs mesurées sur des événements jamais vus dit honnêtement de combien on peut se tromper.

**Résultats.**

| Approche | Erreur moyenne (points de remplissage) |
|---|---|
| Régression linéaire | **8,9** (R² de 0,685 ± 0,014) |
| KNN | 11,0 |
| Simple moyenne de la saison | 16,3 |

- Le mois a été testé et écarté : il n'améliore pas la prévision (erreur de 8,9 à 9,1 points), et il vient d'une date incohérente avec le jour.
- La marge à 80 % va de −14,5 à +14,2 points de remplissage, soit environ **±1 400 billets** pour une salle de 9 800 places.
- Effets lus dans la régression : +34 points pour une salle de 6 500 places face à 15 800, +10 points le samedi face au mardi, +4 points pour 10 points de notoriété en plus.

Annonce pour un samedi en 9 800 places, avec le prix et la notoriété médians de chaque genre :

| Genre | Prix médian | Notoriété médiane | Billets annoncés | Fourchette à 80 % |
|---|---|---|---|---|
| Spectacle | 85 € | 52 | 6 500 | 4 600 – 7 900 |
| Humour | 77 € | 39 | 6 200 | 4 800 – 7 600 |
| Sport | 42 € | 37 | 6 200 | 4 700 – 7 600 |
| Concert pop | 71 € | 34 | 6 000 | 4 600 – 7 400 |
| Rap | 81 € | 41 | 5 200 | 3 800 – 6 600 |
| Rock | 81 € | 25 | 5 200 | 3 800 – 6 600 |

**Conclusion.** On peut annoncer un nombre de billets trois mois avant, mais toujours avec une fourchette : ce qui est connu à J-90 explique environ 68 % du remplissage, le reste se joue après l'annonce.

**Recommandation.** Annoncer au producteur une fourchette, jamais un chiffre seul, et réentraîner le modèle chaque saison avec les nouveaux événements.

---

### Q4 — L'estimation tient-elle pour tous les genres ?

Notebook : `Question3_4.ipynb`

**Ce que nous avons compris de la question.** Y a-t-il des programmations sur lesquelles on se trompe à chaque fois ? Il faut comparer l'erreur et le biais de la prévision genre par genre.

**Méthode.** Les erreurs de la Q3 (réel − prévu, sur des événements jamais vus) sont regroupées par genre, sur les 30 découpages. Pour chaque genre : erreur typique, biais (erreur moyenne signée) et dispersion selon le découpage. On vérifie aussi quelle part de chaque genre la marge commune couvre.

**Résultats.**
- Erreur typique de **7,9 points** (humour) à **10,8 points** (spectacle).
- Aucun biais : pour chaque genre, l'erreur est centrée sur zéro. Aucun genre n'est systématiquement surestimé ou sous-estimé.
- L'erreur du spectacle varie de 9 à 15 points selon le découpage, celle des autres genres de 6 à 11,5 points : les plages se recouvrent. Avec 8 spectacles et 9 soirées d'humour, on ne peut pas affirmer qu'un genre est plus mal prévu.
- La marge commune ne couvre que 71 % des spectacles, au lieu des 80 % visés.

**Conclusion.** La prévision tient pour tous les genres : il n'y a pas de programmation sur laquelle on se trompe à chaque fois.

**Recommandation.** Garder une seule méthode pour tous les genres, avec une marge élargie par prudence pour le spectacle (−19 à +14 points).

**Limites.** 93 événements seulement ; les genres rares (spectacle, humour) reposent sur 8 à 9 événements. Les 5 soirées complètes sont plafonnées à 100 %.

---

### Q5 — Le spectateur consommera-t-il au bar ?

Notebook : `Question5.ipynb`

**Ce que nous avons compris de la question.** Le partenaire restauration veut savoir, dès l'achat du billet, si le spectateur consommera au bar, pour décider quoi stocker et où l'installer. C'est une classification : consommateur ou non.

**Méthode.**
1. **Cible** : consomme ou ne consomme pas (686 billets à consommation connue ; 72 non-consommateurs, soit 10,5 %).
2. **Variables connues à l'achat** : prix payé, délai d'achat, âge, notoriété, zone, genre, jour, capacité, déjà venu, invitation. Exclues : l'heure d'arrivée, le retour la saison suivante et la consommation elle-même, connues trop tard (fuite de données).
3. **KNN** dans un pipeline (standardisation et encodage appris sur l'apprentissage seulement), découpage 80/20 stratifié.
4. **Réglage** du nombre de voisins, de la pondération et du seuil, en validation croisée **groupée par événement** : les billets d'une même soirée ne sont jamais à la fois en apprentissage et en validation.
5. **Évaluation finale** sur le jeu de test, une seule fois, face à la référence « tout le monde consomme ».

**Pourquoi ces choix.** Avec 90 % de consommateurs, une bonne réponse sur deux classes déséquilibrées se mesure avec le F1 macro et la ROC-AUC, pas avec le taux de bonnes réponses. Grouper par événement évite que le modèle reconnaisse une soirée plutôt qu'un comportement.

**Résultats.**

| Sur 138 billets jamais vus | « Tout le monde consomme » | KNN |
|---|---|---|
| Bonnes réponses | 89,9 % | 76,8 % |
| F1 macro | 47,3 % | 46,3 % |
| ROC-AUC (0,5 = hasard) | 0,50 | 0,46 |
| Non-consommateurs repérés | 0 sur 14 | 1 sur 14 |

- Le meilleur réglage (K = 1) colle parfaitement à l'apprentissage (F1 = 1,0) : c'est du surapprentissage, confirmé par le test.
- En revanche, la **zone** fait une vraie différence. Un classement fondé sur le seul taux de consommation de la zone fait mieux que le modèle complet (ROC-AUC de 0,61 ± 0,08 en validation croisée).

| Zone | Consomment | Dépense moyenne | Part du public | Part du chiffre d'affaires du bar |
|---|---|---|---|---|
| Loge | 100 % | 28,23 € | 7 % | 26 % |
| Fosse | 91,7 % | 5,89 € | 28 % | 23 % |
| Gradin bas | 90,0 % | 5,78 € | 35 % | 29 % |
| Gradin haut | 84,5 % | 5,16 € | 30 % | 22 % |

**Conclusion.** On ne peut pas prévoir spectateur par spectateur qui consommera : rien dans le billet ne distingue les 10 % qui ne consomment pas. La consommation se prévoit par zone.

**Recommandation.** Planifier les stocks zone par zone : dépense attendue d'une zone = billets vendus dans la zone × dépense moyenne de la zone. Par exemple, 1 000 billets en gradin bas représentent environ 5 780 € de consommation à prévoir.

**Limites.** Le test ne compte que 14 non-consommateurs : ses scores sont fragiles. La loge repose sur 45 spectateurs. `jour_semaine` est gardé, mais son apport n'est pas prouvé.

---

### Q6 — Quels 3 000 spectateurs cibler par soirée ?

Notebook : `Question6.ipynb`

**Ce que nous avons compris de la question.** On ne peut envoyer qu'une offre à 3 000 spectateurs par soirée, et une offre envoyée à quelqu'un qui ne consomme jamais est perdue. Il faut classer les spectateurs pour toucher le plus de consommateurs possible.

**Méthode.**
1. **Quotas** : les 3 000 offres sont ramenées à la taille de l'échantillon, soirée par soirée, au prorata des billets vendus (375 offres sur 91 soirées). Une soirée de 3 000 spectateurs ou moins : tout le monde est ciblé.
2. **Quatre stratégies comparées**, avec les mêmes quotas : au hasard (référence), KNN complet, KNN sur la zone seule, et taux de consommation de la zone.
3. **Mesure** : la part de consommateurs parmi les personnes ciblées, en validation croisée groupée par événement, **répétée sur 10 découpages**.

**Pourquoi ces choix.** Le taux de la zone revient à un KNN dont les voisins sont tous les spectateurs de la même zone : il prolonge le résultat de la Q5. Les égalités de score sont départagées par une moyenne attendue, pour ne pas favoriser une stratégie par hasard.

**Résultats.**

| Stratégie | Consommateurs parmi les ciblés (10 découpages) | Offres perdues pour 1 000 |
|---|---|---|
| Au hasard | 89,8 % | 102 |
| KNN sur la zone | 90,2 % ± 0,4 | 98 |
| KNN complet | 90,9 % ± 0,5 | 91 |
| **Taux de la zone** | **92,7 % ± 0,2** | **73** |

- Le taux de la zone bat le hasard sur les 10 découpages : environ **29 % d'offres perdues en moins**.
- Le gain est réel mais modeste (+2,9 points), parce que 90 % du public consomme déjà.
- Projection sur une soirée type de 5 650 spectateurs : environ 85 offres perdues évitées sur 3 000. C'est une projection, pas un résultat mesuré.

**Conclusion.** Cibler par zone est la meilleure stratégie, et la plus simple à appliquer.

**Recommandation.** Envoyer les offres dans l'ordre : fosse, gradin bas, puis gradin haut. La loge passe en premier seulement si sa consommation n'est pas déjà incluse dans la prestation loge : à vérifier, car elle consomme toujours (18 à 36 €, jamais 0 €).

**Limites.** Nos données disent qui consomme, pas ce qu'une offre fait dépenser en plus : seul un test avec un groupe témoin mesurera l'effet réel de l'offre.

---

### Q7 — Combien de types de public, et à quoi ressemble chacun ?

Notebook : `Question7_8.ipynb`

**Ce que nous avons compris de la question.** La direction veut connaître son public : combien de types de spectateurs fréquentent le Dôme, et ce qui caractérise chacun. C'est une segmentation, sans réponse connue à l'avance.

**Méthode.**
1. **k-means** sur cinq comportements mesurés : âge, prix payé, délai d'achat, consommation au bar, heure d'arrivée (683 spectateurs, hors invitations et consommations inconnues).
2. **Standardisation** des variables, pour qu'aucune ne domine les distances à cause de son unité.
3. **Choix de k** : méthode du coude (k = 1 à 11) et score de silhouette (k = 2 à 10), puis comparaison avec k = 4.
4. **Vérifications** avec des variables mises de côté (zone, déjà venu, retour la saison suivante) et une relance avec un autre point de départ.

**Pourquoi ces choix.** k-means range chaque spectateur dans un groupe : c'est ce qu'il faut pour décrire des types de public (la Q9, qui cherche l'inhabituel, utilise au contraire DBSCAN). La zone est laissée de côté pour vérifier ensuite si les groupes ont un sens.

**Résultats.**
- Le coude est mou ; la silhouette est la plus haute à k = 5 (0,189), mais basse : les groupes sont des tendances, pas des catégories nettes.
- k = 4 mélange les seniors et les jeunes aux billets chers ; k = 5 les sépare.

| Type de public | Effectif | Ce qui le distingue |
|---|---|---|
| Jeunes aux billets chers | 219 (32 %) | Billet le plus cher (86,2 €), 29 ans, arrivée la plus tardive (27,9 min avant) |
| Seniors | 151 (22 %) | 50,1 ans en moyenne |
| Arrivés très tôt, petits budgets | 142 (21 %) | Arrivée 63,5 min avant, billet le moins cher (52,5 €) |
| Réservataires très anticipés | 127 (19 %) | Achat 91,7 jours avant, plus du double de la moyenne |
| Public de la loge | 44 (6 %) | 28,4 € au bar, 4 à 5 fois les autres groupes |

*Repères sur l'ensemble du public : 35,8 ans, 69,7 €, achat 41,9 jours avant, 7,1 € au bar, arrivée 39,2 min avant.*

**Vérifications.**
- Les 44 spectateurs du groupe « loge » sont tous en loge, alors que l'algorithme ne connaissait pas la zone.
- Relancé avec un autre point de départ, **658 spectateurs sur 683** restent dans le même groupe ; les arrivés très tôt sont les moins stables (88 %).
- Les âges imputés et les prix plancher sont répartis dans les groupes : ils ne forment pas un groupe artificiel.

**Conclusion.** Cinq types de public, chacun repérable à un trait principal. La loge et les achats très anticipés ressortent quelle que soit la valeur de k.

**Limites.** Silhouette basse ; groupe loge de 44 spectateurs ; la zone et le genre ne sont pas dans le calcul.

---

### Q8 — Quel levier pour chaque type de public ?

Notebook : `Question7_8.ipynb`

**Ce que nous avons compris de la question.** Pour chaque type de la Q7, choisir un levier parmi ceux du sujet (abonnement, offre famille, avant-première, ou rien), et dire quel type fait vivre la billetterie.

**Méthode.** Chaque levier est justifié par un chiffre de la Q7 (retour la saison suivante, prix, délai d'achat, consommation). La part des recettes de billetterie de chaque type est comparée à sa part du public.

**Résultats.**

| Type de public | Levier du sujet | Pourquoi | Action complémentaire (accueil, bar) |
|---|---|---|---|
| Jeunes aux billets chers | **Avant-première** | 39,4 % des recettes pour 32 % du public | Offre au bar valable avant une certaine heure, pour les faire arriver plus tôt |
| Seniors | **Abonnement** | Ils reviennent le moins (52 % contre environ 60 %) | Invitation à un autre événement de la saison |
| Réservataires très anticipés | **Abonnement** | Ils achètent déjà 92 jours avant | Préventes, et suivi des ventes précoces transmis au partenaire restauration |
| Public de la loge | **Rien** | Ils reviennent le plus (73 %) et dépensent déjà 28 € au bar | Pré-commande de restauration |
| Arrivés très tôt | **Rien** | Retour dans la moyenne (59 %) ; leur arrivée précoce allège déjà les entrées | Formule d'avant-spectacle au bar à petit prix |

- **Les jeunes aux billets chers font vivre la billetterie** : 32 % du public, 39,4 % des recettes.
- L'offre famille n'est retenue pour aucun type : les données ne disent pas si un spectateur vient en famille.

**Conclusion.** L'avant-première vise le groupe qui fait vivre la billetterie ; l'abonnement vise ceux qui reviennent le moins et ceux qui s'engagent déjà tôt ; la loge et les arrivés très tôt n'appellent rien côté billetterie.

**Limites.** Ces leviers sont déduits de profils moyens : leur effet réel reste à tester avec un groupe témoin. La part des recettes est calculée sur l'échantillon.

---

### Q9 — Où se concentrent les spectateurs, quelles entrées saturent, quels comportements sortent de l'ordinaire ?

Notebook : `Question9.ipynb`

**Ce que nous avons compris de la question.** La question en contient trois : décrire la répartition des spectateurs dans la salle, identifier les entrées et les créneaux qui saturent, et repérer les comportements d'achat ou d'arrivée atypiques. La direction en attend un dispositif d'accueil concret.

#### Q9a — Où se concentrent les spectateurs ?

**Méthode.** Compter les billets par zone ne suffit pas : une zone peut en compter beaucoup simplement parce qu'elle est grande. Nous avons calculé une **densité relative** : la part des spectateurs d'une zone divisée par la part de la surface qu'elle occupe (1 = répartition uniforme). Les surfaces des zones sont estimées à partir des positions des billets, chaque zone formant un anneau autour du centre. Une carte de densité (`hexbin`) complète l'analyse.

**Pourquoi des parts plutôt que des spectateurs par m².** L'échantillon ne compte que 7 à 9 billets par événement : un nombre de spectateurs par m² n'aurait pas de sens, alors que la répartition des spectateurs entre zones, elle, est représentative.

| Zone | Part des spectateurs | Part de la surface | Densité relative |
|---|---|---|---|
| Fosse | 28,3 % | 9,9 % | **2,86** |
| Gradin bas | 34,7 % | 26,5 % | 1,31 |
| Loge | 6,4 % | 5,1 % | 1,25 |
| Gradin haut | 30,6 % | 58,5 % | **0,52** |

**Conclusion.** La fosse est près de 3 fois plus dense que la moyenne de la salle, avec un point chaud au centre ; le gradin haut est deux fois moins dense. Le gradin bas compte le plus de billets, mais c'est la fosse qui concentre le public.

#### Q9b — Quelles entrées saturent ?

**Méthode.**
1. **Définir les entrées.** Les données ne précisent ni le nombre ni l'emplacement des entrées. Hypothèse : la salle étant circulaire, elle compte 4 entrées (Nord, Est, Sud, Ouest), et chaque spectateur entre par celle du secteur de sa place. Le secteur est calculé à partir de l'angle du spectateur autour du centre. Une carte vérifie que le découpage forme bien 4 quartiers.
2. **Mesurer les arrivées** par créneau de 10 minutes et par entrée (tableau croisé, heatmap).
3. **Passer à une vraie soirée** : la part des spectateurs d'une entrée qui arrive pendant son créneau de pointe est rapportée à une soirée type (médiane : 5 639 spectateurs) puis aux trois configurations complètes, pour obtenir un flux en personnes par minute.
4. **En déduire un nombre de portiques**, avec l'hypothèse qu'un portique fait passer 20 personnes par minute.

**Résultats.**
- En volume, les 4 entrées reçoivent chacune environ 25 % des spectateurs : aucune n'est surchargée sur la soirée.
- L'essentiel des arrivées a lieu entre 20 et 60 minutes avant le début ; les retardataires restent marginaux (2 à 6 %).
- Le pic est décalé selon l'entrée : Nord 40-50 minutes avant le début, Ouest et Sud 30-40 minutes, Est 20-30 minutes.
- Au pic, une soirée médiane représente 27 à 31 personnes par minute et par entrée ; une soirée complète en 15 800 places, environ 85 personnes par minute à l'Ouest.

| Configuration | Portiques par entrée au pic |
|---|---|
| Jusqu'à 6 500 spectateurs | 2 |
| Complet 9 800 places | 3 |
| Complet 15 800 places | 5 à l'Ouest et au Sud, 4 au Nord et à l'Est |

**Conclusion.** La saturation est une question d'horaire, pas d'entrée.

#### Q9c — Quels comportements sortent de l'ordinaire ?

**Méthode.**
1. **Variable par variable**, avec la règle de l'écart interquartile (celle des boxplots), qui ne suppose pas de loi normale, ce qui convient au délai d'achat, très asymétrique.
2. **Sur plusieurs variables à la fois**, avec deux méthodes vues en cours, appliquées au délai d'achat, à l'heure d'arrivée et au prix payé, standardisés pour peser autant dans les distances :
   - **KNN** : chaque billet reçoit pour score la distance à son 10e plus proche voisin ; les 2 % les plus isolés sont retenus ;
   - **DBSCAN** (`min_samples = 6`, `eps = 1,0`) : les billets qui ne se rattachent à aucun groupe dense sont classés en bruit. `eps` est lu au coude du graphe des distances au 5e plus proche voisin.

**Pourquoi ces choix.** DBSCAN est la méthode du cours qui isole naturellement les points atypiques, sans imposer de nombre de groupes. Les variables de position ont été exclues : avec elles, les spectateurs du gradin haut, zone peu dense, ressortaient comme atypiques à cause de leur place et non de leur comportement.

**Vérifications.**
- Les deux méthodes isolent le même profil.
- **Test de robustesse** : DBSCAN relancé avec `eps` à 0,8, 1,0 et 1,2.

| eps | Groupes | Anomalies | Achat (jours avant) | Arrivée (min avant) | Prix (€) |
|---|---|---|---|---|---|
| 0,8 | 2 | 22 | 91,5 | 52,8 | 86,7 |
| 1,0 | 1 | 13 | 113,2 | 54,8 | 83,9 |
| 1,2 | 1 | 8 | 148,2 | 41,5 | 71,6 |
| *Reste du public* | | | *40,5* | *38,9* | *69,5* |

**Résultats.**
- Selon la règle de l'écart interquartile, 25 billets ont été achetés anormalement tôt (plus de 112 jours avant) et 3 spectateurs sont arrivés anormalement en avance (plus de 106 minutes) ; aucun retard n'est hors norme.
- DBSCAN ne trouve qu'un seul groupe : le public n'a pas plusieurs façons d'acheter et d'arriver nettement séparées.
- Environ 2 % des spectateurs ressortent comme atypiques. Leur trait robuste est l'**achat très anticipé** : environ 110 jours avant l'événement contre 41 en moyenne, et jusqu'à 5 mois pour les cas les plus extrêmes. Ils ont tendance à payer plus cher et à arriver plus tôt, mais ces deux traits ne se retrouvent pas chez les cas les plus extrêmes.
- Ce ne sont ni des invitations ni des prix plancher.

**Conclusion.** Aucun comportement ne relève de l'erreur ou de la fraude ; le seul profil atypique est celui des spectateurs qui réservent plusieurs mois à l'avance.

#### Recommandations de la question 9

1. **Dimensionner l'accueil selon la configuration de la soirée** : 2 portiques par entrée jusqu'à 6 500 spectateurs, 3 pour un complet en 9 800 places, 4 à 5 pour un complet en 15 800 places.
2. **Décaler l'ouverture des portiques supplémentaires** selon le pic de chaque entrée (Nord en premier, Est en dernier), pour que le même personnel passe d'une entrée à l'autre.
3. **Renforcer le placement et la sécurité en fosse**, où la densité est la plus forte, en particulier au centre.
4. **Cibler les spectateurs qui réservent très tôt** avec des préventes, avant-premières ou abonnements. Aucune mesure de contrôle particulière n'est nécessaire.

#### Limites de la question 9

- Les entrées sont déduites de la position des spectateurs : leur nombre et leur emplacement réels sont à confirmer avec l'exploitation.
- Le débit d'un portique (20 personnes par minute) est une hypothèse à remplacer par la valeur réelle.
- L'échantillon compte environ 175 billets par entrée : la forme générale du pic d'arrivées est solide, le détail entrée par entrée est une tendance.
- La densité est calculée sur une surface au sol, alors que les gradins sont en pente ; les surfaces des zones sont estimées à partir des positions observées.
- Les paramètres de détection sont des choix ; le test de robustesse montre que seul l'achat très anticipé est un trait constant des anomalies.

---

## 3. Synthèse : le plan de saison

| Attente du sujet | Questions | Ce que nous recommandons |
|---|---|---|
| **Prévision de remplissage** | Q1 à Q4 | Annoncer au producteur une fourchette (environ ±1 400 billets en 9 800 places), élargie pour le spectacle. Choisir la salle selon la notoriété de l'artiste. Une hausse de prix de 10 % ferait baisser les ventes d'environ 1,3 % et augmenter le chiffre d'affaires d'environ 8 % : à tester sur quelques dates. |
| **Dispositif d'accueil par créneau** | Q9 | 2 portiques par entrée jusqu'à 6 500 spectateurs, 3 en 9 800 places complètes, 4 à 5 en 15 800 places complètes. Ouverture en décalé : Nord (40-50 min avant), puis Ouest et Sud (30-40 min), puis Est (20-30 min). Renfort au centre de la fosse. |
| **Offres ciblées** | Q6, Q8 | Les 3 000 offres du bar envoyées par zone (fosse, gradin bas, puis gradin haut). Avant-premières pour les jeunes aux billets chers, abonnement pour les seniors et les réservataires anticipés (le même public engagé que les acheteurs très anticipés repérés en Q9). |
| **Gain attendu au bar** | Q5, Q6 | Environ 29 % d'offres perdues en moins (92,7 % de consommateurs parmi les ciblés contre 89,8 % au hasard), soit environ 85 offres par soirée type. Stocks calculés par zone : billets vendus × dépense moyenne (28 € en loge, 5 à 6 € ailleurs). |

**Par où commencer.** Par ce qui ne coûte presque rien : ouvrir les portiques en décalé et annoncer des fourchettes. Puis tester les offres, les avant-premières et la hausse de prix sur quelques dates, avec un groupe témoin, avant de les généraliser.

## 4. Limites générales

- Le fichier des billets est un **échantillon** (700 billets uniques, 0,15 % des ventes), tiré à peu près au même nombre de billets par événement, et non proportionnellement aux ventes : les grandes tendances sont fiables, le détail (par entrée, en loge) reste une tendance.
- Le jour de la semaine retenu (`jour_semaine`) est incohérent avec la date dans 81 cas sur 98 ; il a été choisi sur un critère de plausibilité.
- Plusieurs valeurs sont ramenées à un plancher par le système (âge à 12 ans, prix à 12 €) : la vraie valeur de ces billets est inconnue. Elles sont conservées et signalées.
- Les résultats décrivent des **associations**, pas des causes : ni l'effet du prix ni celui des offres n'ont été testés. C'est pourquoi chaque décision commerciale est accompagnée d'un test avant déploiement.
- Le dispositif d'accueil repose sur deux hypothèses à confirmer avec l'exploitation : 4 entrées, et un débit de 20 personnes par minute et par portique.
