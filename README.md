# Noise-Induced Regularisation in Quantum Models

This project investigates noise-induced regularisation in quantum machine learning models, with a focus on variational quantum classifiers (VQCs) and quantum convolutional neural networks (QCNNs).

The study considers two forms of noise:

- Shifted data noise
- Quantum environment noise

## Setup

Clone the repository and create a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

To deactivate the virtual environment when finished, run:

```powershell
deactivate
```

## Dependencies

The main dependencies are listed in `requirements.txt` and currently include:

- NumPy, pandas, SciPy, and scikit-learn
- Matplotlib
- PennyLane
- PyYAML
- Jupyter

## Project structure

```text
Quantum-NIR/
|-- data/               # Project datasets
|-- .gitignore          # Files excluded from version control
|-- README.md           # Project documentation
`-- requirements.txt    # Python dependencies
```

The local `.venv` directory is excluded from version control and can be recreated using the setup instructions above. This README and the project structure will be expanded as the research develops.
