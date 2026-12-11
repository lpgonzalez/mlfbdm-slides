# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03.2 extra · From notebook to app
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/03.2-extra-model-interfaces.ipynb)
#
# An extra notebook for **topic 03.2**. So far, every model has lived
# inside a notebook. That is fine for us, but the manager of Overfit Gym
# will never open a notebook: she needs a simple screen where she types in
# a member's details and gets an answer back.
#
# Here we build that screen for the churn model of notebook 03.2, with
# three different tools:
#
# | Tool | What it is | When it makes sense |
# |---|---|---|
# | **Streamlit** | A Python library for building small web apps | Dashboards and internal tools you want to share as a real web page |
# | **Gradio** | A library designed for quick model demos | Showing a model to someone in two minutes, with a shareable link |
# | **ipywidgets** | Interactive controls inside the notebook | Exploring a model yourself, with nothing to install or configure |
#
# The model is the one we already know. The interesting part today is not
# the model, it is everything around it.
#
# ### The big idea
#
# Any machine learning product has two separate stages:
#
# ```
# TRAINING   (done once, by the data team)
#   data -> preprocessing -> training -> evaluation -> saved model file
#
# INFERENCE  (done many times, by the end user)
#   user input -> app -> load saved model -> prediction -> result on screen
# ```
#
# The app never retrains anything. It only loads a file and asks it for
# predictions. Keep this picture in mind for the rest of the notebook.

# %% [markdown]
# ## 0. Setup
#
# ### Initialisation
#
# Colab already includes scikit-learn, pandas, matplotlib and ipywidgets.
# We only need to add Streamlit, Gradio and `pyngrok` (more on this one
# later). It takes about a minute. Run it once, at the start.

# %% tags=["skip-execution"]
# %pip install -q streamlit gradio pyngrok

# %% [markdown]
# ### Helpers
#
# The same helper as in the other notebooks, to read the course data.

# %%
from pathlib import Path

import pandas as pd

# Where the datasets are: online, and in your copy of the repository.
DATA_URL = "https://raw.githubusercontent.com/lpgonzalez/mlfbdm-slides/main/datasets"
LOCAL = Path("../datasets")


def load(name):
    """Read datasets/<name>/<name>.csv, from your copy if there is one."""
    local = LOCAL / name / f"{name}.csv"
    if local.exists():
        return pd.read_csv(local)
    try:
        return pd.read_csv(f"{DATA_URL}/{name}/{name}.csv")
    except Exception as error:  # no internet, or the repository is not reachable
        raise RuntimeError(
            f"Could not download the dataset '{name}'. Check your internet "
            f"connection, or upload {name}.csv to Colab and read it with "
            f"pd.read_csv('{name}.csv')."
        ) from error


# %% [markdown]
# ---
# # Part 1: The model artifact
#
# ## 1.1 Load the model of notebook 03.2
#
# At the end of notebook 03.2 we saved the whole pipeline (imputation,
# scaling, one-hot encoding and KNN, tuned with nested cross-validation)
# in a file, `churn_model.joblib`, together with its estimated accuracy
# and the scikit-learn version. That file is the **model artifact**.
#
# If you ran 03.2 in the same folder, or uploaded the file to Colab, we
# load it. If not (a fresh Colab session, for example), the next cell
# trains it again with exactly the same code. Either way, we end up with
# the same artifact.

# %%
from importlib.metadata import version

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

MODEL_PATH = Path("churn_model.joblib")
gym = load("churn")  # also needed below, for the ranges of the controls

if MODEL_PATH.exists():
    artifact = joblib.load(MODEL_PATH)
    print("Loaded the model of notebook 03.2.")
else:
    print("No churn_model.joblib here: training it again, as in notebook 03.2...")
    numeric_cols = [
        "age",
        "tenure_months",
        "monthly_fee",
        "visits_per_week",
        "days_since_last_visit",
        "complaints_3m",
    ]
    categorical_cols = ["contract", "payment", "signup_weekday"]
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    model = Pipeline([("prep", prep), ("knn", KNeighborsClassifier(15))])
    grid = {
        "prep__num__scale": [StandardScaler(), RobustScaler()],
        "knn__n_neighbors": [5, 15, 31, 61],
    }
    search = GridSearchCV(
        model, grid, cv=KFold(n_splits=3, shuffle=True, random_state=42)
    )
    members, y = gym.drop(columns="churn"), gym["churn"]
    outer = cross_val_score(
        search, members, y, cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )
    search.fit(members, y)
    artifact = {
        "model": search.best_estimator_,
        "accuracy": float(outer.mean()),
        "versions": {"scikit-learn": version("scikit-learn")},
    }
    joblib.dump(artifact, MODEL_PATH)
    print("Trained and saved to", MODEL_PATH)

print(f"Estimated accuracy: {artifact['accuracy']:.1%}")
print("Trained with scikit-learn", artifact["versions"]["scikit-learn"])
artifact["model"]

# %% [markdown]
# > **Careful.** Two things to remember about saved models:
# >
# > - **Security.** `joblib` files (like `pickle` files) can run code when
# >   they are loaded. Never load a model file from a source you do not
# >   trust.
# > - **Versions.** A model saved with one version of scikit-learn may
# >   fail, or behave differently, with another. That is why the version
# >   travels inside the artifact.

# %% [markdown]
# ## 1.2 What the app needs to know: a JSON file
#
# The app will show one control per attribute. To build them it needs to
# know, for each attribute, its type, its range and its default value;
# and for the categorical ones, their categories.
#
# We could write those values by hand inside the app, but then the app and
# the model could disagree (a new contract type, a wider range...). Better
# to take them from the data and the model, and save them in a **JSON**
# file: a plain text format that any program, in any language, can read.
#
# - **Numeric** attributes: the range of the training data, and the median
#   as the starting value.
# - **Categorical** attributes: the categories that the one-hot encoder
#   *learned* when it was trained. They are inside the pipeline.

# %%
import json

encoder = artifact["model"].named_steps["prep"].named_transformers_["cat"]
# what fit learned
categorical = dict(zip(encoder.feature_names_in_, encoder.categories_))

numeric_info = {
    # column: (label for the user, step of the control)
    "age": ("Age (years)", 1),
    "tenure_months": ("Months as a member", 1),
    "monthly_fee": ("Monthly fee (€)", 0.5),
    "visits_per_week": ("Visits per week", 0.1),
    "days_since_last_visit": ("Days since the last visit", 1),
    "complaints_3m": ("Complaints, last 3 months", 1),
}
fields = {"numeric": {}, "categorical": {}}
for column, (label, step) in numeric_info.items():
    values = gym[column].dropna()
    fields["numeric"][column] = {
        "label": label,
        "min": float(values.min()),
        "max": float(values.max()),
        "default": float(values.median()),
        "step": float(step),  # Streamlit wants every value of a slider of the same type
    }
for column, categories in categorical.items():
    # plain strings, for JSON
    fields["categorical"][column] = [str(c) for c in categories]

Path("churn_fields.json").write_text(json.dumps(fields, indent=2))
print(Path("churn_fields.json").read_text()[:600], "...")

# %% [markdown]
# ## 1.3 One prediction function for every interface
#
# The three interfaces will call this same function. It takes the details
# of one member, builds a one-row table with the columns the pipeline
# expects, and returns the probability of cancelling. If the age is
# unknown we pass `None`: the imputer inside the pipeline fills it in with
# the training median, exactly as in notebook 03.2.


# %%
def churn_probability(model, member):
    """Probability that one member cancels. `member` is a dictionary."""
    row = pd.DataFrame([member])
    classes = list(model.classes_)  # ["no", "yes"]
    return float(model.predict_proba(row)[0, classes.index("yes")])


example = {
    "age": None,
    "tenure_months": 3,
    "contract": "monthly",
    "monthly_fee": 52.0,
    "payment": "card",
    "visits_per_week": 0.5,
    "days_since_last_visit": 25,
    "complaints_3m": 2,
    "signup_weekday": "Mon",
}
print(f"Probability of cancelling: {churn_probability(artifact['model'], example):.0%}")

# %% [markdown]
# The same member as at the end of 03.2: 87%. The artifact works on its
# own. From here on, every interface loads this same file.

# %% [markdown]
# ---
# # Part 2: A Streamlit app
#
# ## 2.1 How Streamlit works
#
# A Streamlit app is a normal Python script, usually called `app.py`. You
# add controls with one line each (`st.slider(...)`, `st.selectbox(...)`)
# and Streamlit turns the script into a web page.
#
# The key idea: **every time the user moves a control, Streamlit runs the
# whole script again from top to bottom**, with the new values. There are
# no callbacks to write. This is what makes it so simple.
#
# Running the script again would mean reloading the model on every click.
# The decorator `@st.cache_resource` prevents that: the function runs
# once, and later calls reuse the result.
#
# ## 2.2 Write the app
#
# The `%%writefile` command at the top of the next cell saves the cell
# into a file called `app.py` instead of running it. Read through the
# code: apart from the Streamlit calls, it is the prediction of section
# 1.3, with the controls built from the JSON file.

# %%
# %%writefile app.py
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Overfit Gym: churn risk", layout="centered")


@st.cache_resource  # load the model only once, not on every click
def load_artifact():
    return joblib.load("churn_model.joblib")


artifact = load_artifact()
model = artifact["model"]
with open("churn_fields.json") as f:
    fields = json.load(f)

st.title("Overfit Gym: will this member cancel?")
st.write("Describe a member. The prediction updates as you change the values.")

# Sidebar with information about the model.
with st.sidebar:
    st.header("About the model")
    st.write("KNN with imputation, scaling and one-hot encoding, in one pipeline.")
    st.metric("Estimated accuracy", f"{artifact['accuracy']:.1%}")
    st.caption(f"Trained with scikit-learn {artifact['versions']['scikit-learn']}")

# One control per attribute, in two columns.
member = {}
left, right = st.columns(2)
for i, (column, spec) in enumerate(fields["numeric"].items()):
    place = left if i % 2 == 0 else right
    with place:
        if column == "age" and st.checkbox("Age unknown"):
            member[column] = None  # the pipeline fills it in
            continue
        member[column] = st.slider(
            spec["label"], spec["min"], spec["max"], spec["default"], spec["step"]
        )
for column, categories in fields["categorical"].items():
    member[column] = st.selectbox(column.replace("_", " ").capitalize(), categories)

# Prediction.
row = pd.DataFrame([member])
probability = float(model.predict_proba(row)[0, list(model.classes_).index("yes")])

st.subheader("Prediction")
st.metric("Probability of cancelling", f"{probability:.0%}")
st.progress(probability)
if probability >= 0.5:
    st.error("High risk: worth a call from the gym.")
else:
    st.success("Low risk.")
st.caption(
    "KNN with k neighbours: the probability is the share of similar members "
    "who cancelled, so it moves in steps. A useful hint, not a certainty."
)

# %% [markdown]
# ## 2.3 Run the app from Colab
#
# On your own computer you would type `streamlit run app.py` in a terminal
# and open `http://localhost:8501` in your browser. In Colab, the app runs
# on a Google server, and port 8501 on that server is not reachable from
# your browser.
#
# We need a **tunnel**: a service that gives us a public web address and
# forwards the traffic to the app. We use **ngrok**, through the `pyngrok`
# library.
#
# **Steps (only the first time):**
#
# 1. Create a free account at [ngrok.com](https://ngrok.com).
# 2. In the ngrok dashboard, go to *Your Authtoken* and copy the token.
# 3. Run the next cell and paste the token when asked. It is hidden as you
#    type and is not saved in the notebook.
#
# The cell starts Streamlit in the background, waits until it is ready,
# opens the tunnel and prints the link.
#
# > **Careful.** Anyone who has the link can open the app while the tunnel
# > is running. Do not use it with real or sensitive data.

# %% tags=["skip-execution"]
import socket
import subprocess
import time
from getpass import getpass

from IPython.display import IFrame, display
from pyngrok import ngrok

# Clean up anything left over if you run this cell twice.
ngrok.kill()
subprocess.run(["pkill", "-f", "streamlit run app.py"], check=False)

ngrok.set_auth_token(getpass("Paste your ngrok authtoken: "))

# Start Streamlit in the background. Its messages go to streamlit.log.
log_file = open("streamlit.log", "w")
process = subprocess.Popen(
    [
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        "8501",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ],
    stdout=log_file,
    stderr=subprocess.STDOUT,
)

# Wait until the app answers on port 8501 (30 seconds at most).
for _ in range(30):
    try:
        socket.create_connection(("localhost", 8501), timeout=1).close()
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("Streamlit did not start. Check streamlit.log for details.")

public_url = ngrok.connect(8501, "http").public_url
print("Your app is live at:", public_url)
display(IFrame(src=public_url, width="100%", height=750))  # try to show it here too

# %% [markdown]
# **Open the link in a new tab.** The embedded view below the cell may stay
# blank, because some browsers block pages embedded inside other pages.
# The link always works. The first time, ngrok shows a warning page with a
# *Visit Site* button: that is normal for free accounts.
#
# **Things to try in the app:**
#
# - Raise the days since the last visit. From how many days does the risk
#   jump?
# - Change the contract from monthly to annual. How much does it matter?
# - Tick "Age unknown". Does the prediction change much? (Remember from
#   03.2: age hardly matters for this gym.)
# - Look at the probabilities: why do they move in steps of about 7
#   points? (Hint: how many neighbours vote?)
#
# **If something goes wrong:** run `!tail -20 streamlit.log` in a new
# cell to see the messages from Streamlit.
#
# ## 2.4 Stop the app
#
# Run this cell when you finish, or before running 2.3 again.

# %% tags=["skip-execution"]
ngrok.kill()
if "process" in globals() and process.poll() is None:  # still running
    process.terminate()
print("App and tunnel stopped.")

# %% [markdown]
# ---
# # Part 3: Two alternatives
#
# Streamlit is a good tool, but you just saw its main drawback in Colab:
# it needs a tunnel and an external account. Depending on what you need,
# there are simpler options. We build the same interface twice more,
# reusing the artifact and the JSON file of Part 1.
#
# ## 3.1 Gradio: a model demo with a shareable link
#
# Gradio was designed for exactly this situation: a function that takes
# inputs and returns a prediction, and a web interface for it with minimal
# effort. You only describe three things:
#
# - the **function** to call (our `churn_probability`, wrapped),
# - the **inputs** (sliders and drop-down lists, from the JSON file),
# - the **output** (here, a label with the probability of each answer).
#
# In Colab, Gradio shows the interface below the cell. With `share=True` it
# also creates a temporary public link, with no account needed.

# %% tags=["skip-execution"]
import gradio as gr

numeric_cols = list(fields["numeric"])
categorical_cols = list(fields["categorical"])


def predict_for_gradio(*values):
    """Gradio passes the inputs in order: first the numeric, then the categorical."""
    member = dict(zip(numeric_cols + categorical_cols, values))
    p = churn_probability(artifact["model"], member)
    return {"cancels": p, "stays": 1 - p}  # gr.Label expects {answer: probability}


inputs = [
    gr.Slider(s["min"], s["max"], value=s["default"], step=s["step"], label=s["label"])
    for s in fields["numeric"].values()
]
inputs += [
    gr.Dropdown(categories, value=categories[0], label=column.replace("_", " "))
    for column, categories in fields["categorical"].items()
]

demo = gr.Interface(
    fn=predict_for_gradio,
    inputs=inputs,
    outputs=gr.Label(label="Will this member cancel?"),
    title="Overfit Gym: churn risk",
    description="Describe a member and press Submit.",
    flagging_mode="never",
)
demo.launch(share=True)

# %% [markdown]
# Compare this cell with `app.py`: the prediction is the same; only the
# code that describes the interface has changed. Gradio gives less control
# over the layout than Streamlit, but it gets you there faster. (Here the
# age cannot be left unknown: an exercise.)
#
# When you are done, stop the server:

# %% tags=["skip-execution"]
demo.close()

# %% [markdown]
# ## 3.2 ipywidgets: controls inside the notebook
#
# The simplest option does not create a web app at all. `ipywidgets` adds
# sliders, drop-down lists and other controls to the notebook output. No
# server, no tunnel, no account.
#
# The catch: the interface only exists inside the notebook, and you cannot
# send a link to a colleague. Perfect for exploring a model yourself.
#
# `interact` connects each control to one argument of a function and calls
# the function again every time a control changes.

# %%
from ipywidgets import Dropdown, FloatSlider, interact


def show_prediction(**member):
    """Print the probability of cancelling, with a bar made of # signs."""
    p = churn_probability(artifact["model"], member)
    print(f"Probability of cancelling: {p:.0%}  {'#' * round(p * 30)}")
    print("High risk: worth a call." if p >= 0.5 else "Low risk.")


controls = {
    column: FloatSlider(
        min=s["min"],
        max=s["max"],
        value=s["default"],
        step=s["step"],
        description=s["label"],
        style={"description_width": "180px"},
        # recompute when the slider is released
        continuous_update=False,
    )
    for column, s in fields["numeric"].items()
}
controls |= {
    column: Dropdown(
        options=categories,
        description=column.replace("_", " "),
        style={"description_width": "180px"},
    )
    for column, categories in fields["categorical"].items()
}
interact(show_prediction, **controls)

# %% [markdown]
# Once again, `show_prediction` only calls `churn_probability`. This is
# the main lesson of Part 3: **if the model and the interface are well
# separated, changing the interface tool is easy.**

# %% [markdown]
# ---
# # Part 4: Comparing the options
#
# | | Streamlit | Gradio | ipywidgets |
# |---|---|---|---|
# | **Where it runs** | Separate web server | Web server started from the notebook | Inside the notebook |
# | **Extra setup in Colab** | Tunnel + free ngrok account | None | None |
# | **Shareable link** | Yes, while the tunnel is open | Yes, temporary (`share=True`) | No |
# | **Control over the layout** | High: columns, sidebar, charts | Medium | Low |
# | **Best for** | Internal tools and dashboards | Quick model demos | Exploring a model yourself |
#
# ### What all three have in common in Colab
#
# None of these is a real deployment:
#
# - **Links are temporary.** They stop working when you stop the server or
#   close the session.
# - **Colab sessions do not last.** The runtime disconnects after a while,
#   and when it restarts, the installed libraries, `app.py` and the model
#   file are gone. Run the notebook again from the top.
# - **Public links are public.** Anyone with the link can use the app
#   while it is running.
#
# To keep an app running permanently, it must be deployed on a server. A
# common free option for Streamlit is *Streamlit Community Cloud*, which
# publishes an app directly from a GitHub repository; for Gradio, *Hugging
# Face Spaces*. Both are beyond this notebook, but `app.py`, the model file
# and the JSON file are almost all you would need.
#
# ### Key ideas
#
# 1. A model becomes useful for a business when someone who does not code
#    can use it.
# 2. Save the model **together with its preprocessing** (a pipeline) and
#    what the app needs to know (the artifact and the JSON file).
# 3. The app only **loads and predicts**. It never retrains.
# 4. Keep the prediction separate from the interface, and you can switch
#    tools in minutes.

# %% [markdown]
# ## Exercises
#
# 1. **Show more information.** Add to the sidebar of `app.py` the number
#    of neighbours of the model (`model.named_steps["knn"].n_neighbors`)
#    and the scaler it uses (`model.named_steps["prep"]`). Restart the app
#    to see the change.
# 2. **Unknown age in Gradio.** Add a `gr.Checkbox` "Age unknown" to the
#    Gradio interface, and pass `None` as the age when it is ticked.
# 3. **Another model.** Go back to notebook 03.2, change the model of the
#    pipeline (for example, a tree), save it again and restart the app
#    without touching `app.py`. Which parts of the code had to change, and
#    which stayed the same?
# 4. **Your own data.** Build a Gradio interface for the rents model of
#    Gradient Falls (topic 02.3). Hint: the output is a number in euros,
#    so use `gr.Number` instead of `gr.Label`.
