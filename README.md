# Iris species classifier

A Streamlit app that predicts an iris flower's species from petal length and width, using K-Nearest Neighbors tuned with GridSearchCV.

Results: k = 5, Manhattan distance, uniform weights. CV accuracy 97.4%, test accuracy 94.7%.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

To open the notebook, also run `pip install notebook`.

## Files

- `app.py`: the web interface
- `model.py`: training
- `KNN_Practical_Notebook.ipynb`: step-by-step explanation

The Iris dataset is built into scikit-learn, so no data file is needed.

## Deploy

On Streamlit Community Cloud, connect this repository and choose `app.py` as the main file.

<img width="1113" height="837" alt="image" src="https://github.com/user-attachments/assets/ce719cb4-469f-4a87-90ab-d03ba0a6b38c" />
