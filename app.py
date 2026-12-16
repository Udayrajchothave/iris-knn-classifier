import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model import FEATURES, train

st.set_page_config(page_title="Iris species classifier", page_icon="🌸")


@st.cache_resource
def load():
    return train()


r = load()
model, names, X, y = r["model"], r["names"], r["X"], r["y"]

st.title("Iris species classifier")
st.write("Set a flower's petal size to see which species its nearest neighbours suggest.")

length = st.slider("Petal length (cm)", 1.0, 7.0, 4.6, 0.1)
width = st.slider("Petal width (cm)", 0.1, 2.5, 1.4, 0.1)
flower = pd.DataFrame([[length, width]], columns=FEATURES)

species = names[int(model.predict(flower)[0])]
st.metric("Predicted species", species.title())

share = model.predict_proba(flower)[0]
st.caption("Vote share: " + ", ".join(f"{n} {p:.0%}" for n, p in zip(names, share)))

dist, idx = model["knn"].kneighbors(model["scaler"].transform(flower))
near = r["X_train"].iloc[idx[0]].copy()

fig, ax = plt.subplots(figsize=(8, 5))
for i, (name, color) in enumerate(zip(names, ["#5b83de", "#20a475", "#dd7852"])):
    ax.scatter(*X[y == i].values.T, color=color, alpha=0.7, label=name)
ax.scatter(*near.values.T, s=140, facecolors="none", edgecolors="#222", label="nearest neighbours")
ax.scatter(length, width, marker="*", s=280, color="#e2ad38", edgecolors="#222", label="your flower", zorder=3)
ax.set_xlabel(FEATURES[0])
ax.set_ylabel(FEATURES[1])
ax.legend()
st.pyplot(fig)
plt.close(fig)

near["species"] = [names[i] for i in r["y_train"].iloc[idx[0]]]
near["scaled distance"] = dist[0].round(3)
st.subheader("Nearest neighbours")
st.dataframe(near, hide_index=True)

with st.expander("How good is the model?"):
    p = r["params"]
    st.write(
        f"GridSearchCV chose k = {p['knn__n_neighbors']}, p = {p['knn__p']}, "
        f"{p['knn__weights']} weights. Cross-validation accuracy is {r['cv_accuracy']:.1%} "
        f"and test accuracy is {r['test_accuracy']:.1%}."
    )
