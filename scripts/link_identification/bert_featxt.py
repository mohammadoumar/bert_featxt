"""Link Identification (LI): Fine-tune BERT (sequence classification) on argument components with Features as Text.

Finetune BERT

Usage:
    python scripts/link_identification/bert_featxt.py --data-file DATASET.pt

Reference results:

    precision    recall  f1-score   support

          linked      0.601     0.569     0.585       267
      not_linked      0.870     0.884     0.877       871

        accuracy                          0.810      1138
       macro avg      0.735     0.727     0.731      1138
    weighted avg      0.807     0.810     0.808      1138

    batch size = 48, epochs = 6, lr = 1e-5, dataset column = structural_fts_as_text
"""

import argparse
import os
import pickle

from collections import Counter

from sklearn.metrics import classification_report

import numpy as np
import torch
import torch.nn as nn

import transformers
from transformers import Trainer
from transformers import BertTokenizer
from transformers import BertForSequenceClassification
from transformers import Trainer, TrainingArguments
from transformers.data.data_collator import DataCollatorWithPadding

import datasets
from datasets import Dataset
from datasets import ClassLabel
from datasets import load_metric

from pathlib import Path


# ********** Arguments **********

REPO_DIR = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-file", required=True,
                    help="component-level dataset (DatasetDict with train/test splits, a 'labels' column and the text column used below).")
parser.add_argument("--output-dir", default=str(REPO_DIR / "results" / "link_identification" / "bert_featxt"),
                    help="Where checkpoints, logs and the fine-tuned model are written (default: results/link_identification/bert_featxt).")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)


# ********** Global variables **********

DATA_FILE = args.data_file
RESULTS_FOLDER = args.output_dir

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ********** Load data **********

dataset = torch.load(DATA_FILE)


# ********** Tokenize data **********

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

label_names = set(dataset['train']['labels'])
label_nb = len(label_names)
labels = ClassLabel(num_classes=label_nb, names=label_names)

def tokenize(batch):
    tokens = tokenizer(batch['structural_fts_as_text'], truncation=True, padding=True, max_length=512)
    tokens['labels'] = labels.str2int(batch['labels'])
    return tokens

dataset = dataset.map(tokenize, batched=True)

dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])


# ********** Split data **********

train_dataset = dataset['train']#.shuffle(seed=42)
test_dataset = dataset['test']#.shuffle(seed=42)

train_val_datasets = dataset['train'].train_test_split(train_size=0.8)
train_dataset = train_val_datasets['train']
val_dataset = train_val_datasets['test']

dataset_d = {}
dataset_d['train'] = train_dataset
dataset_d['test'] = test_dataset
dataset_d['val'] = val_dataset


# ********** Model **********

# global variables

NUM_LABELS = labels.num_classes
BATCH_SIZE = 48
NB_EPOCHS = 6

model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=NUM_LABELS)
model.to(device)


# ********** Training **********

# https://huggingface.co/transformers/main_classes/trainer.html
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        loss_fct = nn.CrossEntropyLoss()#(weight=class_weights)
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

metric = load_metric('f1')

def compute_metrics(eval_pred):
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    return metric.compute(predictions=predictions, references=labels, average='macro')

training_args = TrainingArguments(
    
    # output
    output_dir=RESULTS_FOLDER,          
    
    # params
    num_train_epochs=NB_EPOCHS,               # nb of epochs
    per_device_train_batch_size=BATCH_SIZE,   # batch size per device during training
    per_device_eval_batch_size=BATCH_SIZE,    # cf. paper Sun et al.
    learning_rate=1e-5,#2e-5,                 # cf. paper Sun et al.
#     warmup_steps=500,                         # number of warmup steps for learning rate scheduler
    warmup_ratio=0.1,                         # cf. paper Sun et al.
    weight_decay=0.01,                        # strength of weight decay
    
    # eval
    evaluation_strategy="steps",              # cf. paper Sun et al.
    eval_steps=20,                            # cf. paper Sun et al.
    
    # log
    logging_dir=os.path.join(RESULTS_FOLDER, "tb_logs"),  
    logging_strategy='steps',
    logging_steps=20,
    
    # save
    save_strategy='steps',
    save_total_limit=2,
    # save_steps=20, # default 500
    load_best_model_at_end=True,              # cf. paper Sun et al.
    # metric_for_best_model='eval_loss' 
    metric_for_best_model='f1'
)

trainer = CustomTrainer( # Trainer(
    model=model,
    args=training_args,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
    # callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
)

results = trainer.train()


# ********** Results **********

model.eval()


# - Test results

test_trainer = Trainer(model, data_collator=DataCollatorWithPadding(tokenizer))
test_raw_preds, test_labels, _ = test_trainer.predict(test_dataset)
test_preds = np.argmax(test_raw_preds, axis=1)

target_name = labels.int2str([0,1])
print(classification_report(test_labels, test_preds, target_names=target_name, digits=3))
