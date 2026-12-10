# Odd-One-Out Image Classification

Identify the one image that differs in a group of five. A shared CNN encodes each image, and a relational scorer ranks it by how much its embedding differs from the other four. We compared the model with a logistic regression baseline in experiments originally run on Kaggle.

**Team:** Amirsadra Abdollahi, Michael Lambiri, and Stalbek Ulanbek Uulu.

| Model | Recorded accuracy on the labeled test subset |
| --- | ---: |
| Logistic regression | 21.00% |
| Relational CNN (24,649 trainable parameters) | 73.20% |

Our team ranked in the **top 10% among teams in our cohort**.

## Run the notebook

1. Install the Python dependencies with `python -m pip install -r requirements.txt`.
2. Put `x_train.npy`, `y_train.npy`, `x_test.npy`, and `y_test.npy` in `datasets/`. You can also set `ODD_ONE_OUT_DATA_DIR` to their directory. The data is not bundled.
3. Open [code.ipynb](code.ipynb) in JupyterLab and run the cells in order. Training uses CUDA when available and CPU otherwise.

The input arrays have shape `(groups, 5, 32, 32)`. The test labels correspond to the first rows of the test array. The last cell writes `predicted_labels.csv`.
