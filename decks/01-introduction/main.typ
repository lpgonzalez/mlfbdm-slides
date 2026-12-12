// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 01 Introduction to machine learning. Rebuilt from the 2025 course
// introduction with the new template. It shows what the course is about
// without going into the models, which start in 02.1.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-overview, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Introduction to machine learning],
  keywords: ("machine learning", "classification", "regression", "clustering", "supervised learning"),
  config-info(
    title: [Introduction to machine learning],
    subtitle: [What it is, what it can do for a business, and how this course works],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

= What is machine learning
Learning from examples instead of writing the rules by hand.

== Two ways to decide who gets a loan

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Writing the rules by hand*

    ```
    IF overdue accounts > 0 THEN refuse
    IF salary > 2500 THEN approve
    ```

    - Someone has to know the rules
    - Nobody updates them when customers change
  ],
  [
    *Learning the rules from data*

    An algorithm receives thousands of *past loans*, each with its outcome:
    repaid or not.

    - It finds the rules by itself
    - With new data, it learns them again
  ],
)

#keyidea[
  Machine learning builds a *model* from examples of past cases, so that it
  can make a decision about *new* cases.
]

== How it works

#align(center, ml-workflow(highlight: "model", algorithm: [Learning\ algorithm]))

#v(0.6em)

- *Training data*: past loans, each with its outcome
- *Learning algorithm*: the method that learns; most of this course is about them
- *Model*: what it learns, for example a set of rules
- *New instance*: a new applicant; the *prediction*: repays or not

== The data is a table

#grid(columns: (1.6fr, 1fr), gutter: 1.2em, align: horizon,
  data-table(
    ([Years], [Amount], [Salary], [Own house], [Overdue], [Repaid]),
    (
      ([15], [60 000], [1 900], [Yes], [2], [No]),
      ([2], [30 000], [3 500], [Yes], [0], [Yes]),
      ([9], [9 000], [1 700], [Yes], [1], [No]),
      ([15], [18 000], [3 000], [No], [0], [Yes]),
      ([10], [24 000], [2 100], [No], [0], [No]),
      ([10], [50 000], [3 000], [Yes], [0], unknown),
    ),
    target: 5,
    highlight-rows: (5,),
  ),
  [
    - Each *row* is a past customer
    - Each *column* is an attribute
    - The last column is what we want to *predict*
    - The highlighted row is a new customer: the model fills in the #unknown
  ],
)

#tnote[Every field has its own names for rows and columns (instances,
features, predictors, target, label...). They are all introduced in topic 02.1.]

== A real case: which product will a customer buy?

#demo-card("https://www.kaggle.com/c/santander-product-recommendation",
  title: [Santander Product Recommendation, on Kaggle])[
  - *Data*: 18 months of bank customers (age, income, place) and the
    products they held (accounts, cards, funds...)
  - *Goal*: which new products each one would take out next month
  - *Prize*: 60 000 dollars, 1 700 teams. Kaggle hosts data science
    competitions like this one
]

#think[Why would a bank pay 60 000 dollars for this?]

= What machine learning can do
Three tasks, depending on what we want to find out.

== Three tasks in this course

#fig(image("/figures/out/intro_tasks.svg", width: 100%))

#v(0.3em)

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  small[The target is a *category*: stays or cancels.],
  small[The target is a *number*: the rent in euros.],
  small[There is *no target*: we look for groups of similar customers.],
)

== Classification: predicting a category

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #definition[
      In *classification*, the target takes one of a few values, the
      *classes*.
    ]
    - Will this customer repay the loan?
    - Is this card payment a fraud?
    - Will this customer cancel the subscription? (*churn*)
    - Is this email spam?

    #small[Most models also give a *probability*: "repays with probability
    0.83". The business decides where to draw the line.]
  ],
  fig(image("/figures/out/intro_classification.svg", width: 100%),
    caption: [Circle, triangle or square? The model decides for the new point, the pentagon.]),
)

== Regression: predicting a number

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #definition[
      In *regression*, the target is a *number* that can take any value in
      a range.
    ]
    - How much will this flat rent for?
    - How many units will we sell next week?
    - How long will this delivery take?
    - What will this share be worth tomorrow?

    #small[The prediction will rarely be exact. What matters is *how far
    off* it usually is.]
  ],
  fig(image("/figures/out/intro_regression.svg", width: 100%),
    caption: [Not a class this time: a number, tomorrow's price.]),
)

== Clustering: finding groups without labels

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    A supermarket wants to know its customers. There is no column that says
    what kind of customer each one is.

    Clustering groups customers by what they buy, and the supermarket names
    the groups afterwards:
    - Healthy eaters, gourmets, fast food, families with children
  ],
  [
    #definition[
      In *clustering*, there is no target: the algorithm looks for groups of
      similar instances.
    ]
    #v(0.4em)
    Each group then gets its own offers and products.
  ],
)

#tnote[Classification and regression learn from examples with the answer:
*supervised* learning. Clustering does not have it: *unsupervised* learning.]

== Other tasks, outside this course

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  [
    *Association*

    Which products are bought together? "Customers who buy nappies
    also buy milk". Basis of the shopping basket analysis.
  ],
  [
    *Semi-supervised*

    Only a few examples have the answer, because getting it is
    expensive (a biopsy, an expert's review). The rest also help.
  ],
  [
    *Reinforcement*

    An agent learns what to do in each situation by trial and error,
    from rewards. Robots, games, recommendation over time.
  ],
)

== The big picture

#let tnode(pos, body, sub: none, on: false, name: none) = node(
  pos,
  align(center, {
    text(size: 0.8em, weight: "semibold", fill: if on { white } else { uc3m-blue }, body)
    if sub != none {
      linebreak()
      text(size: 0.62em, fill: if on { uc3m-blue-soft } else { ink-muted }, sub)
    }
  }),
  fill: if on { uc3m-blue } else { paper },
  stroke: 1pt + uc3m-blue,
  corner-radius: 4pt,
  inset: 0.45em,
  width: 6.3em,
  name: name,
)

#align(center, diagram(
  spacing: (0.3em, 2.2em),
  edge-stroke: 0.9pt + uc3m-blue-mid,
  tnode((2.5, 0), [Machine learning], name: <ml>),
  tnode((0.5, 1), [Supervised], sub: [with the answers], name: <sup>),
  tnode((2, 1), [Semi-supervised], sub: [a few answers], name: <semi>),
  tnode((3.5, 1), [Unsupervised], sub: [no answers], name: <uns>),
  tnode((5, 1), [Reinforcement], sub: [trial and error], name: <rl>),
  tnode((0, 2), [Classification], sub: [KNN, trees, SVMs...], on: true, name: <cls>),
  tnode((1, 2), [Regression], sub: [the same models], on: true, name: <reg>),
  tnode((3, 2), [Clustering], sub: [k-means and others], on: true, name: <clu>),
  tnode((4, 2), [Association], sub: [shopping baskets], name: <asc>),
  edge(<ml>, <sup>), edge(<ml>, <semi>), edge(<ml>, <uns>), edge(<ml>, <rl>),
  edge(<sup>, <cls>), edge(<sup>, <reg>), edge(<uns>, <clu>), edge(<uns>, <asc>),
))

#tnote[In solid blue, the tasks of this course. The models in each box are
only names for now: each one gets its own session.]

== Which task is it?

#think[For each question, is it classification, regression or clustering?]

#v(0.4em)

+ Will this customer cancel the subscription next month?
  #pause #h(0.5em) #text(fill: accent)[Classification]
#pause
+ How many units of this product will we sell next week?
  #pause #h(0.5em) #text(fill: accent)[Regression]
#pause
+ Which of our customers behave in a similar way?
  #pause #h(0.5em) #text(fill: accent)[Clustering]
#pause
+ What price will this used car sell for?
  #pause #h(0.5em) #text(fill: accent)[Regression]
#pause
+ Is this insurance claim fraudulent?
  #pause #h(0.5em) #text(fill: accent)[Classification]

= How this course works
From the first models to the methodology to trust them.

== The course at a glance

#course-overview()

#tnote[Learning a model is easy. Most of the course is about knowing
*whether it works* before using it, and making it work better.]

== The datasets of the course

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  example(title: [#ds[Overfit Gym]: churn])[
    *Will this member cancel?* Classification, with 1000 members of a
    gym and how they use it.
  ],
  example(title: [#ds[Gradient Falls]: rents])[
    *How much will this flat rent for?* Regression, with the size, district
    and features of 800 flats.
  ],
)

#v(0.6em)

- Each new topic is tried on the same data, so it is easy to compare.
  Made up for the course, with effects hidden on purpose
- Two more: a small example to build a decision tree by hand (whether to
  play tennis, depending on the weather) and, for clustering, the habits
  of the gym's members

== Who teaches what

#align(center, diagram(
  spacing: (2.2em, 1.3em),
  edge-stroke: 0.9pt + uc3m-blue-mid,
  node((1, 0), align(center)[
    #text(size: 0.85em, weight: "semibold", fill: white)[Theory: the whole class]\
    #text(size: 0.7em, fill: uc3m-blue-soft)[Lisardo Prieto]
  ], fill: uc3m-blue, corner-radius: 5pt, inset: 0.6em, name: <th>),
  node((0, 1), align(center)[
    #text(size: 0.85em, weight: "semibold", fill: uc3m-blue)[Labs: small group]\
    #text(size: 0.7em, fill: ink-muted)[Lisardo Prieto]
  ], fill: uc3m-blue-tint, stroke: 1pt + uc3m-blue, corner-radius: 5pt, inset: 0.6em, name: <g1>),
  node((2, 1), align(center)[
    #text(size: 0.85em, weight: "semibold", fill: uc3m-blue)[Labs: small group]\
    #text(size: 0.7em, fill: ink-muted)[Luis Mario García]
  ], fill: uc3m-blue-tint, stroke: 1pt + uc3m-blue, corner-radius: 5pt, inset: 0.6em, name: <g2>),
  node((1, -1), align(center)[
    #text(size: 0.85em, weight: "semibold", fill: accent)[Coordinator]\
    #text(size: 0.7em, fill: ink-muted)[Ricardo Aler: runs the course and makes the decisions]
  ], name: <co>),
  edge(<th>, <g1>, "-|>"),
  edge(<th>, <g2>, "-|>"),
  node(enclose: (<co>, <th>, <g1>, <g2>), stroke: (paint: accent, dash: "dashed", thickness: 1pt),
    corner-radius: 8pt, inset: 0.7em),
))

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em, align: center,
  [*Ricardo Aler*, coordinator\ #small[#link("mailto:aler@inf.uc3m.es")[aler\@inf.uc3m.es]]],
  [*Lisardo Prieto*\ #small[#link("mailto:lpgonzal@inf.uc3m.es")[lpgonzal\@inf.uc3m.es]]],
  [*Luis Mario García*\ #small[#link("mailto:luismaga@inf.uc3m.es")[luismaga\@inf.uc3m.es]]],
)

== Tools

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Supported in class*
    - #alert[Google Colab]: #alert[Jupyter] notebooks (documents that mix
      code, its results and text) in the browser, nothing to install
    - #alert[Python] and #alert[scikit-learn], the most widely used machine
      learning library
  ],
  [
    *On your own*
    - #alert[VS Code], #alert[PyCharm], #alert[Anaconda]...: they work just
      as well, but the teachers cannot help with installing or configuring
      them
  ],
)

#v(0.4em)

#tnote[No previous knowledge of machine learning is needed. Some Python
helps.]

== How you are assessed

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 1em,
  align: center,
  big-number([30%], [final exam]),
  big-number([70%], [assignments P1 and P2 \ (in groups of two)]),
  big-number([50%], [overall mark \ needed to pass], color: accent),
)

#v(1em)

#tnote[There is no minimum mark in the exam: what counts is the sum.]

#focus-slide[
  A new member arrives. \
  Will they cancel? Look at the most *similar* members. \
  #text(size: 0.7em)[Next: *k-nearest neighbours* (topic 02.1)]
]

== Summary

#takeaways(
  [Machine learning builds a *model* from examples of past cases, to decide about new ones.],
  [*Classification* predicts a category, *regression* a number, and *clustering* finds groups without labels.],
  [The course covers the models and, above all, *how to know whether they work*.],
)

== Further reading

- A free textbook that covers most of the course, with Python examples:
  _An Introduction to Statistical Learning_ @james2023islp
- scikit-learn, the library we use @pedregosa2011sklearn. Its online user
  guide is excellent

#v(1fr)

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
