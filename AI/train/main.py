import torch
import pandas as pd
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ========== CONFIG ==========
bertModel = 'distilbert-base-uncased'
n_epochs = 10

# =====================================
# LOAD DATASET FROM CSV
# =====================================
# Pastikan file CSV kamu punya kolom: "text" dan "intent"
# Contoh isi CSV:
# text,intent
# hello,greet
# goodbye,goodbye
# I am sad,mood_unhappy
# ...

df = pd.read_csv("dataset_train_fix.csv")  # Ganti dengan path ke file CSV kamu

# Ubah nama kolom jika perlu (misal intent → label)
df = df.rename(columns={'intent': 'label'})

# Drop baris kosong (jaga-jaga)
df = df.dropna(subset=['text', 'label'])

# Ambil data
texts = df['text'].tolist()
labels = df['label'].values

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    texts, encoded_labels, test_size=0.3, random_state=42
)

# =====================================
# TOKENIZER DAN DATASET
# =====================================
tokenizer = BertTokenizer.from_pretrained(bertModel)

class myDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

print("Prepare the datasets...")
train_dataset = myDataset(X_train, y_train, tokenizer)
test_dataset = myDataset(X_test, y_test, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# =====================================
# LOAD MODEL
# =====================================
print("Load the BERT model...")
model = BertForSequenceClassification.from_pretrained(
    bertModel,
    num_labels=len(label_encoder.classes_)
)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print("Device:", device)

optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
loss_fn = nn.CrossEntropyLoss()

# =====================================
# SAVE FUNCTION
# =====================================
def save_model(model, tokenizer, model_name="my_intent_model"):
    model.save_pretrained(model_name)
    tokenizer.save_pretrained(model_name)
    import pickle
    with open(model_name + "/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    print(f"✅ Model saved to folder: {model_name}")

# =====================================
# TRAINING
# =====================================
def train_model(model, train_loader, loss_fn, optimizer, device, epochs=n_epochs):
    model.train()
    train_losses = []
    for epoch in range(epochs):
        total_loss = 0
        correct_predictions = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)
            total_loss += loss.item()

            _, preds = torch.max(outputs.logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            loss.backward()
            optimizer.step()

        avg_loss = total_loss / len(train_loader)
        accuracy = correct_predictions.double() / len(train_loader.dataset)
        train_losses.append(avg_loss)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
    return train_losses

# =====================================
# EVALUATION
# =====================================
def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            _, preds = torch.max(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\n📊 Accuracy: {accuracy:.4f}")
    print(classification_report(all_labels, all_preds, target_names=label_encoder.classes_))
    return accuracy

# =====================================
# RUN TRAINING & EVALUATION
# =====================================
train_losses = train_model(model, train_loader, loss_fn, optimizer, device)
save_model(model, tokenizer)
accuracy = evaluate_model(model, test_loader, device)

plt.plot(train_losses, label='Training loss')
plt.title('Training Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
