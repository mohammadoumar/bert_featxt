# 📣 Argument Mining with Modular BERT with Selective Fine-tuning 📣

**Abstract:** In this paper, we present a modular, transfer learning enabled BERT--MINUS-FeaTxt model for Link Identification and Argument Type Classification sub-tasks of Argument Mining in the Persuasive Essays dataset. The BERT--MINUS-FeaTxt model consists of four modules: the first module embeds the essay paragraph text. The other three modules contextualize the argument markers, arguments components and Features as Text, respectively. To enable transfer learning, we introduce the Selective Fine-tuning process which implements two kinds of transfer learning in our BERT--MINUS--FeaTxt model: auto-transfer (transfer learning from a task to itself) and cross-transfer (classical transfer learning from one task to another). Our modular BERT--MINUS--FeaTxt model achieves state-of-the-art results on the Link Identification task and competitive results on the Argument Type Classification task. The synergy between the Features as Text mechanism and transfer learning via the Selective Fine-tuning process significantly improve the performance of the model. Our work reveals the importance and potential of Selective Fine-tuning in modular Large Language Models. Moreover, our work dovetails naturally into the Prompt Engineering paradigm in NLP and AI.

# ⛓️ Model

We introduce a modular BERT-based model, called  BERT--MINUS, which consists of four BERT models, a custom Features as Text (FeaTxt) sentence representation, and a Selective Fine-tuning process for transfer learning.

The BERT--MINUS model works as follows: the Joint Module embeds a complete input paragraph which consists of several Argumentative Discourse Units (ADU) to be classified. Taking this paragraph embedding as input, the Span Representation Function computes span-based representations for argument markers, argument components, and additional features -- given as text. Subsequently, the Dedicated Module, composed of three BERT models, contextualizes these span representations separately to better capture the flow between them. These contextualized representations are then concatenated to obtain a combined representation of the ADU which is finally fed to a classification layer.

<p align="center">
<img src="model--bert--minus.png" width="400" height="300" />
</p>

# 🧮 Data

We experiment on our model with the Persuasive Essays (PE) which is a collection of 402 structured and argumentative written essays on various topics. 

The raw dataset can be accessed at: https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422

The contextual, structural and syntactic features and the spans for the dataset have been pre-computed separately. All datasets in the PyTorch ready ``.pt`` format are given in the ``/datasets`` folder.

# 🎛️ Tasks

We train our model for three tasks: 

1) **Link Identification (LI)** Task: given an argument component, classify it as either *Linked* or *Not Linked* to some other argument.
2) **Argument Type Classification** (ATC) Task: given an argument component, classify it as *Major Claim*, *Claim*, or *Premise*.
3) **Link Type Classification** (LTC) Task: Link Type Classification (LTC): given a linked argument component, classify whether its link is of a *Support* or an *Attack* type.


# 📂 Repository Structure

```
.
├── datasets
│   ├── ATC_dataset.pt     # paragraph-level ATC data with Features as Text
│   ├── LI_dataset.pt      # paragraph-level LI data, with and without Features as Text
│   └── LTC_dataset.pt     # paragraph-level LTC data with Features as Text
└── scripts
    ├── argument_type_classification
    ├── link_identification
    └── link_type_classification
```

Each task folder holds one script per model variant:

| Script | Model |
|---|---|
| `bert.py` | BERT fine-tuned on single argument components |
| `bert_featxt.py` | BERT fine-tuned on argument components with Features as Text |
| `bert_minus.py` | BERT--MINUS |
| `bert_minus_auto.py` / `bert_minus_cross.py` | BERT--MINUS with auto-/cross-transfer |
| `bert_minus_featxt.py` | BERT--MINUS--FeaTxt |
| `bert_minus_featxt_auto.py` / `bert_minus_featxt_cross.py` | BERT--MINUS--FeaTxt with auto-/cross-transfer |

The Link Type Classification folder has the `bert_featxt.py` baseline only.

<br>

# 📦 Requirements

We use the following versions of the packages:

```
torch==1.10
transformers==4.12.5
datasets==1.15.1
tensorboard==2.6.0
pandas==1.3.4
scikit-learn
tqdm
```

# 🚀 Getting Started

### 1. Set up the environment

```bash
git clone https://github.com/mohammadoumar/bert_featxt.git
cd bert_featxt

pip install torch==1.10.0 transformers==4.12.5 datasets==1.15.1 tensorboard==2.6.0 pandas==1.3.4 scikit-learn tqdm
```

The datasets are pickled `datasets.DatasetDict` objects, so load them with the `datasets` version listed above. A CUDA GPU is strongly recommended.

### 2. Choose the data

Every script takes the dataset file with `--data-file`. The BERT--MINUS scripts that match a file in `datasets/` use it by default:

| Task | Scripts | Default data file |
|---|---|---|
| ATC | `bert_minus_featxt.py`, `bert_minus_featxt_auto.py`, `bert_minus_featxt_cross.py` | `datasets/ATC_dataset.pt` |
| LI | all `bert_minus*.py` scripts | `datasets/LI_dataset.pt` |

The other scripts need `--data-file`:

- **BERT baselines** (`bert.py`, `bert_featxt.py`) train on single argument components: a `DatasetDict` with `train` and `test` splits, a `labels` column and the text column named in the script's `tokenize` function.
- **ATC `bert_minus.py`, `bert_minus_auto.py`, `bert_minus_cross.py`** read the paragraph-level columns `paragraph`, `paragraph_am_spans`, `paragraph_ac_spans` and `paragraph_labels`.

### 3. Train a model

```bash
# BERT--MINUS--FeaTxt for Argument Type Classification
python scripts/argument_type_classification/bert_minus_featxt.py

# BERT--MINUS for Link Identification
python scripts/link_identification/bert_minus.py

# BERT baseline for Link Identification
python scripts/link_identification/bert.py --data-file path/to/li_components.pt
```

Each script trains the model, keeps the checkpoint with the best validation macro-F1 and prints a classification report on the test set. Checkpoints and logs go to `results/<task>/<script>/` (change it with `--output-dir`).

### 4. Selective Fine-tuning (auto- and cross-transfer)

The `*_auto.py` and `*_cross.py` scripts initialise the paragraph BERT of BERT--MINUS from a BERT fine-tuned with a baseline script, passed with `--first-model-weights`:

- **Auto-transfer** uses a BERT fine-tuned on the same task.
- **Cross-transfer** uses a BERT fine-tuned on the other task (LI for ATC, ATC for LI).

`argument_type_classification/bert_featxt.py` and `link_identification/bert.py` save that model as `finetuned_model.pth` in their output folder:

```bash
# 1. Fine-tune the BERT baselines
python scripts/argument_type_classification/bert_featxt.py --data-file path/to/atc_components.pt
python scripts/link_identification/bert.py --data-file path/to/li_components.pt

# 2. Auto-transfer: ATC model initialised from the ATC BERT
python scripts/argument_type_classification/bert_minus_featxt_auto.py \
    --first-model-weights results/argument_type_classification/bert_featxt/finetuned_model.pth

# 3. Cross-transfer: ATC model initialised from the LI BERT
python scripts/argument_type_classification/bert_minus_featxt_cross.py \
    --first-model-weights results/link_identification/bert/finetuned_model.pth
```

Run any script with `--help` for its options. The hyper-parameters (epochs, batch size, learning rate) are set in each script and match the reference results recorded in its docstring.

<br>

# 💻 Platform

All experiments have been performed on Paperspace's Gradient cloud AI/ML platform: https://gradient.run/
