# Setting up the environment

The analysis was run with Python 3.12, TensorFlow 2.20 and Keras 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r env/requirements-rebuild.txt
```

`requirements-rebuild.txt` pins the libraries the code uses. `venv-freeze-20261118.txt` lists every package that was
installed when the analysis was run, if an exact copy is needed.

TensorFlow needs a matching CUDA and cuDNN to use the GPU. If it finds no GPU, install the build that bundles them.

```bash
pip install "tensorflow[and-cuda]==2.20.0"
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

To run the notebooks in this environment, register it as a Jupyter kernel.

```bash
python -m ipykernel install --user --name caired --display-name "CAIRED"
```
