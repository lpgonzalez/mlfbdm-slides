// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 06 Clustering: k-means, choosing k, hierarchical clustering and DBSCAN.
// New topic in 2026. The examples use the habits dataset (Overfit Gym's
// app), made for this topic; every number comes from running the code
// shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author

#show: uc3m-theme.with(
  short-title: [Clustering],
  keywords: ("clustering", "unsupervised learning", "k-means", "silhouette", "hierarchical clustering", "dendrogram", "DBSCAN", "customer segmentation"),
  config-info(
    title: [Clustering],
    subtitle: [Finding groups when there is no target],
    author: cover-author,
    institution: [Universidad Carlos III de Madrid],
    date: datetime(year: 2026, month: 10, day: 1),
  ),
  config-common(datetime-format: "[month repr:long] [year]"),
)

#title-slide()

== Where we are

#course-roadmap(5)

= Learning without a target
No column to predict: only the data.

== Supervised and unsupervised

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Supervised (blocks 2 to 5)])[
    Every instance comes with the *answer* (cancels or stays, the rent).
    The model learns to predict it, and we can measure how often it is
    right.
  ],
  definition(title: [Unsupervised: clustering])[
    There is *no answer*. The algorithm puts similar instances in the same
    *group* (cluster), and we decide what the groups mean.
  ],
)

#v(0.5em)

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  example(title: [Segmentation])[Customers with similar habits, to treat
    each group differently.],
  example(title: [Anomalies])[Instances that fit no group: odd payments,
    a failing machine.],
  example(title: [Organising])[Products, documents or stores that behave
    alike.],
)

== A new dataset: #ds[Overfit Gym]'s app

#data-table(
  ([Member], [Age], [Arrival hour], [Session (min)], [Visits/week], [Class share], [Weekend share]),
  (
    ([#ds[U001]], [20], [20.7], [63], [3.2], [0.80], [0.14]),
    ([#ds[U002]], [52], [19.3], [54], [3.6], [0.50], [0.21]),
    ([#ds[U003]], [18], [14.8], [95], [4.0], [0.36], [0.25]),
  ),
)

#v(0.4em)

- 600 members and *6 habits* from the gym's app: when they come, for how
  long, how often, and what share of visits are group classes or weekends
- *No column says which group* a member belongs to. That is what we want
  to find
- It also has `cancelled`, which we keep *aside*: only to check the groups
  at the end

#tnote[`datasets/habits`, made for this topic. Like the others, synthetic,
with groups hidden on purpose (its README says which, for after the
session).]

== What makes a good cluster

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    - Members of a cluster are *close* to each other
    - Members of different clusters are *far* apart
    - "Close" means a *distance*, as in KNN (topic 02.1): so the *scale*
      of each attribute matters (topic 03.2)
  ],
  [
    #data-table(
      ([], [Not scaled], [Scaled]),
      (
        ([Members in their true segment], [336 of 590], [*589* of 590]),
      ),
      prose: true,
    )
    #small[k-means with 4 clusters. Not scaled, the session minutes and
    the age (big numbers) decide, and 5 odd members take a whole cluster
    for themselves.]
  ],
)

#pitfall[With no answer to check against, a bad clustering looks just as
convincing as a good one. Here we can check only because we made the
data.]

= K-means
The classic: k groups, each one around its centre.

== The k-means algorithm

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  code-file("idea", ```text
  choose k
  pick k starting centres (k members)
  repeat until no member changes cluster:
      assign each member to its nearest centre
      move each centre to the mean of its members
  ```),
  notation(
    ($k$, [number of clusters, chosen *by us*]),
    ($C_j$, [the members of cluster $j$]),
    ($bold(mu)_j$, [*mu*: the centre (centroid) of cluster $j$, the mean of its members]),
  ),
)

#v(0.5em)

- Two steps that take turns: *assign*, then *update*
- The centroid is an "average member": it need not be a real one

== K-means, step by step

#grid(columns: (1.35fr, 1fr), gutter: 1.2em, align: horizon,
  fig(alternatives(
      ..range(1, 5).map(i => image("/figures/out/clu_kmeans_" + str(i) + ".svg", width: 100%)),
    )),
  [
    + Four random members as centres: two in the same group (long
      sessions at 15:00), none around 11:00
    + Each member takes the colour of its nearest centre
    + Each centre moves to the mean of its colour
    + Repeat. After 11 rounds nobody changes: the four groups appear
    #small[Only two habits, so that it can be drawn.]
  ],
)

== What k-means minimises

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    - Each round lowers the *inertia*: the sum of squared distances from
      each member to its centre. It always stops
    - But it may stop in a *local* minimum, depending on the start
    - Remedies in scikit-learn, on by default:
      - *k-means++*: starting centres far from each other
        @arthur2007kmeans
      - `n_init`: run it several times and keep the lowest inertia
  ],
  [
    #notation(
      ($W = sum_j sum_(bold(x) in C_j) norm(bold(x) - bold(mu)_j)^2$, [inertia: how spread the clusters are. Lower is tighter]),
    )
    #v(0.4em)
    #small[20 runs from random starts, 4 clusters: 18 reach an inertia of
    1093, 2 get stuck at 1364 and 1388.]
  ],
)

#tnote[The algorithm is Lloyd's, from 1957 (published in 1982)
@lloyd1982least. Finding the best clustering exactly is far too expensive;
k-means is a fast, good-enough approximation.]

== K-means in scikit-learn

```python
from sklearn.cluster import KMeans
habits = pd.read_csv(url)                            # datasets/habits
X = habits.drop(columns=["member_id", "cancelled"])  # only the habits
model = Pipeline([("scale", StandardScaler()),
                  ("kmeans", KMeans(n_clusters=4, n_init=10, random_state=42))])
labels = model.fit_predict(X)
print(np.bincount(labels))
```

#grid(columns: (1fr, 2.2fr), gutter: 1.2em, align: horizon,
  code-file("output", ```text
  [141 173 180 106]
  ```),
  [
    - `fit_predict`: a cluster number (0 to 3) for each member. The
      numbers are *names*, not an order
    - No train and test: there is nothing to predict and check
  ],
)

= Choosing and reading the clusters
How many, and what they mean.

== Scoring a clustering without answers

No answers to count hits: two scores from the data alone, to *choose $k$*
and to *check* that the clusters exist.

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Inertia and the elbow*
    - How *tight* the clusters are (what k-means minimises)
    - Always falls as $k$ grows (600 clusters: 0), so its minimum says
      nothing
    - *Elbow*: the $k$ after which one more cluster helps little. 3 to 4
      clusters: $-519$; 4 to 5: only $-226$
  ],
  [
    *Silhouette*
    - Per member: close to its *own* cluster, far from the *next* one
    - Splitting a real group lowers it: its *maximum* points to $k$
    #data-table(
      ([Member], [Own], [Next], [Silhouette]),
      (
        ([#ds[U138]], [1.11], [3.46], [*0.68*]),
        ([#ds[U030]], [2.74], [2.77], [0.01]),
      ),
    )
  ],
)

== How many clusters?

#grid(columns: (1.7fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/clu_choose_k.svg", width: 100%)),
  [
    - *Elbow*: the inertia always falls with more clusters, but after
      $k = 4$ it falls much more slowly
    - *Silhouette* (next slide): highest at $k = 4$ (0.514), with $k = 5$
      almost tied (0.512)
    - Then the *business* decides: are 5 groups useful?
  ],
)

== The silhouette

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    For each member:
    - $a$: how far it is, on average, from its *own* cluster
    - $b$: how far from the *nearest other* cluster
    - Near 1: well placed. Near 0: on the border. Negative: probably in
      the wrong cluster
    - The mean over all members scores the clustering
      @rousseeuw1987silhouettes
  ],
  [
    #notation(
      ($s = (b - a) / max(a, b)$, [silhouette of one member, from $-1$ to 1]),
      ($a$, [mean distance to the members of its cluster]),
      ($b$, [mean distance to the members of the nearest other cluster]),
    )
    #v(0.3em)
    ```python
    silhouette_score(model["scale"].transform(X), labels)   # 0.514
    ```
  ],
)

== K-means always finds clusters

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em, align: center,
  big-number([0.51], [silhouette, the app \ (real segments)]),
  big-number([0.15], [silhouette, the churn \ data of topic 02.1], color: accent),
  big-number([4], [clusters in both, \ because we asked]),
)

#v(0.6em)

- The 1000 members of the churn dataset, its 6 numeric attributes: k-means
  gives 4 clusters, as asked, but they are arbitrary cuts of one big cloud
- Between 0.14 and 0.16 for any $k$ from 2 to 5: no structure to find

#pitfall[Always look at the silhouette (or a picture) before giving names
to the clusters.]

== Reading the clusters: profiles

#data-table(
  ([Cluster], [Members], [Age], [Arrival], [Minutes], [Visits/wk], [Classes], [Weekend], [Cancelled]),
  (
    ([*Early birds*], [173], [37], [6.8], [55], [4.1], [0.11], [0.11], [8%]),
    ([*Evening classes*], [180], [34], [19.0], [59], [2.9], [0.78], [0.15], [14%]),
    ([*Students*], [106], [22], [15.1], [97], [3.5], [0.20], [0.33], [21%]),
    ([*Weekend casuals*], [141], [43], [10.8], [76], [1.2], [0.32], [0.80], [*31%*]),
    ([All members], [600], [35], [12.9], [68], [3.0], [0.38], [0.32], [18%]),
  ),
)

#v(0.4em)

- The *mean* of each habit in each cluster, in its own units. The names
  are ours, from reading the table
- `cancelled`, kept aside, now speaks: the weekend casuals cancel almost
  *4 times* as often as the early birds

== Seeing the clusters with PCA

#fig(image("/figures/out/clu_pca.svg", width: 64%))

- 6 habits cannot be drawn; PCA (topic 05.2) keeps the 2 most spread axes
- Left: *separate clouds*, real clusters. Right: *one cloud* split by k-means
- Projecting only brings points closer: apart here means apart in the data

== Using the clusters

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *For the business*
    - A different offer for each segment: early morning passes, class
      packs, a weekend plan
    - Retention calls to the weekend casuals first: 31% cancel
    - Each new member is placed in the cluster of the *nearest* centroid:
      `model.predict(new)`
  ],
  [
    *For other models*
    - The cluster as one more *attribute* for a supervised model
    - Or one model per segment
    - Clustering can also be a step *before* labelling: label a few
      members of each cluster instead of all of them
  ],
)

= Other methods
When the clusters are not round.

== The limits of k-means

#grid(columns: (1fr, 1.2fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/clu_moons_kmeans.svg", width: 100%),
    caption: [Made-up data: two moons.]),
  [
    - Each cluster is the region nearest to its centre: k-means finds
      *round* clusters of similar size
    - Two interlaced moons are cut *in half*, whatever we do
    - We must choose $k$ beforehand
    - *Outliers* pull the centres and always belong to some cluster
  ],
)

== Hierarchical clustering

#grid(columns: (1.4fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/clu_dendrogram.svg", width: 100%)),
  [
    - Start with each member alone; *merge* the two closest groups;
      repeat until there is one
    - The *dendrogram* records every merge and its distance
    - *Cut* it at a height to get the clusters: no need to choose $k$
      before, and the tree shows the options
  ],
)

#small[The height of each joint is the distance at which the two groups
merged: long vertical lines mean well separated groups.]

== Which groups are "closest"? The linkage

#data-table(
  ([Linkage], [Distance between two groups], [On the app, 4 clusters]),
  (
    ([*Ward*], [What the merge adds to the inertia (as k-means)], [The 4 segments: all 590 well placed]),
    ([Complete], [The two *farthest* members], [Uneven: one cluster of 352]),
    ([Average], [Mean of all pairs], [One cluster of 452]),
    ([Single], [The two *closest* members], [595 members in one cluster]),
  ),
  prose: true,
)

#v(0.4em)

- Single linkage *chains*: one member close to another, and that one to
  the next, can join two whole groups. Good for odd shapes, bad here
- Ward is the usual default @ward1963hierarchical:
  `AgglomerativeClustering(n_clusters=4, linkage="ward")`

#tnote[It compares every pair of members: fine for thousands, too slow for
millions.]

== DBSCAN: clusters by density

#grid(columns: (1fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/clu_dbscan_idea.svg", width: 100%)),
  [
    - A cluster is a region *dense* with points @ester1996density
    - *Core*: enough neighbours nearby. Clusters grow core to core
    - *Border*: joins a cluster without being core
    - *Noise*: neither. It belongs to *no* cluster
    #notation(
      ($epsilon$, [*epsilon*: the radius of "nearby" (`eps`)]),
      ([`min_samples`], [neighbours within $epsilon$ to be core]),
    )
  ],
)

== DBSCAN in practice

#grid(columns: (1fr, 1.25fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/clu_moons_dbscan.svg", width: 100%),
    caption: [The moons: two clusters, no $k$ given.]),
  [
    ```python
    DBSCAN(eps=1.0, min_samples=10)   # after scaling
    ```
    #data-table(
      ([$epsilon$], [Clusters], [Noise]),
      (
        ([0.6], [3], [378]),
        ([*1.0*], [*4*], [*37*]),
        ([1.4], [2], [9]),
      ),
    )
    #small[`min_samples=10`. The 37 noise points include the *10 odd
    members* hidden in the data, and 27 regular ones (19 of them weekend
    casuals, the loosest group). No $k$, any shape, and noise as a bonus;
    but $epsilon$ is hard to choose.]
  ],
)

== Which method when

#data-table(
  ([], [k-means], [Hierarchical (Ward)], [DBSCAN]),
  (
    ([Choose before], [$k$], [Where to cut (after)], [$epsilon$, `min_samples`]),
    ([Cluster shapes], [Round, similar size], [Round (Ward); others with single], [Any]),
    ([Outliers], [Pull the centres], [End up in a cluster], [*Marked as noise*]),
    ([New members], [`predict`: nearest centre], [No `predict`], [No `predict`]),
    ([Size of data], [Millions], [Thousands], [Large, with indexes]),
  ),
  prose: true,
)

#v(0.4em)

#keyidea[Scale first, try k-means, check the silhouette and a picture, and
give the clusters names only if they make business sense @jain2010data.]

#focus-slide[
  From data to decisions: \
  the course is *done*. \
  #text(size: 0.7em)[Now, your own data.]
]

== Summary

#takeaways(
  [Clustering groups similar instances when there is no target; distances, and so scaling, decide what "similar" means.],
  [k-means alternates assigning to the nearest centre and moving the centres; choose $k$ with the elbow, the silhouette and business sense, and check that the clusters exist.],
  [Hierarchical clustering shows every grouping in a dendrogram; DBSCAN finds clusters of any shape by density and marks outliers as noise.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
