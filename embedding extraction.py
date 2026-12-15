import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

left_out = "MSA1"
max_length = 512          
batch_size = 32          
 
data_path      = "xxx/input_dataset.sas7bdat"
tokenizer_path = "path/to/vocab/"                # folder with vocab.txt
finetune_path  = "path/to/fine_tuned_model/"     # saved fine-tuned model
out_path       = "path/to/output/"               # where CSVs are written

# 1. Load data

dataset = pd.read_sas(data_path, encoding="utf-8") 
 
non_left_out  = dataset[dataset["cid"] != left_out]
external_test = dataset[dataset["cid"] == left_out].copy()
 
train, internal_test = train_test_split(non_left_out, test_size=0.1, random_state=1001)
train = train.copy()
internal_test = internal_test.copy()
 
for df in (train, internal_test, external_test):
    df["outcome"] = df["outcome"].astype(int)
    
# 2. Tokenizer and data loaders

tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
 
def make_loader(df):
    ds = Dataset.from_pandas(df[["text"]].reset_index(drop=True))
    ds = ds.map(lambda x: tokenizer(x["text"], max_length=max_length, truncation=True),
                batched=True, remove_columns=["text"])
    return DataLoader(ds, shuffle=False, batch_size=batch_size, collate_fn=collator)
 
train_loader    = make_loader(train)
internal_loader = make_loader(internal_test)
external_loader = make_loader(external_test)

#3. Load the saved fine-tuned model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForSequenceClassification.from_pretrained(finetune_path).to(device)
model.eval()

# 4. Extract the last hidden layer at the [CLS] position

def extract_cls(loader):
    out = []
    with torch.inference_mode():
        for batch in tqdm(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch, output_hidden_states=True)
            out.append(outputs.hidden_states[-1][:, 0, :].float().cpu().numpy())
    return np.vstack(out)
 
X_train    = extract_cls(train_loader)
X_internal = extract_cls(internal_loader)
X_external = extract_cls(external_loader)

def save(df, X, file_name):
    assert len(df) == X.shape[0], "row count mismatch"
    emb  = pd.DataFrame(X, columns=[f"h{i}" for i in range(X.shape[1])])
    keys = df[["MRN", "AE_Date", "outcome"]].reset_index(drop=True)
    pd.concat([keys, emb], axis=1).to_csv(os.path.join(out_path, file_name), index=False)
 
save(train,         X_train,    "X_train.csv")
save(internal_test, X_internal, "X_internal.csv")
save(external_test, X_external, "X_external.csv")