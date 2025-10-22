from flask import Flask, request, jsonify
from openai import OpenAI
import os
import torch
import pickle
from transformers import BertTokenizer, BertForSequenceClassification

# =======================================================
# FLASK APP + OPENAI SETUP
# =======================================================
app = Flask(__name__)

os.environ["OPENAI_API_KEY"] = ""
client = OpenAI()

# =======================================================
# INTENT MODEL LOADING
# =======================================================
def load_intent_model(model_path="my_intent_model_rosy"):
    model = BertForSequenceClassification.from_pretrained(model_path)
    tokenizer = BertTokenizer.from_pretrained(model_path)
    with open(f"{model_path}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    model.eval()
    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_intent_model("my_intent_model_rosy")

# =======================================================
# GPT ENTITY EXTRACTOR (REPLACES hybrid_entity_recognition)
# =======================================================
def hybrid_entity_recognition(text):
    """
    Replaces the old hybrid_entity_recognition() with GPT-based extraction.
    Only extracts: order_id, item
    """
    prompt = f"""
    You are an NLU model. Extract ONLY 'order_id' and 'item' entities from this user text.
    Return strictly in JSON array like this:
    [
        {{ "entity": "ORDER_ID", "word": "ORD001" }},
        {{ "entity": "ITEM", "word": "capuchino" }}
    ]
    If not found, return [].
    User text: "{text}"
    """

    response = client.responses.create(
        model="gpt-5",  # or "gpt-4o-mini" for faster inference
        input=prompt,
    )

    try:
        import json
        entities = json.loads(response.output_text)
        if isinstance(entities, list):
            return entities
        return []
    except Exception as e:
        print("⚠️ GPT parse error:", e)
        return []

# =======================================================
# INTENT INFERENCE
# =======================================================
def get_intent(text, model, tokenizer, label_encoder, entity_list, modtext):
    inputs = tokenizer(modtext, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=1).item()
        intent_name = label_encoder.inverse_transform([pred_idx])[0]
        confidence = probs[0][pred_idx].item()

    if text == '/session_start':
        intent_name = 'session_start'
        confidence = 1.0

    return {
        "intent": {
            "name": intent_name,
            "confidence": float(confidence)
        },
        "entities": entity_list,
        "text": text,
        "modtext": modtext
    }

# =======================================================
# GET INTENT + ENTITY COMBINED
# =======================================================
def get_intent_and_entity(text):
    entities = hybrid_entity_recognition(text)
    entity_list = []
    modtext = text

    for ent in entities:
        entity_type = ent['entity'].upper()
        entity_typex = entity_type.lower()

        # Mapping for RASA-style slot names
        if entity_type == 'ORDER_ID':
            entity_typex = 'order_id'
            modtext = modtext.replace(ent['word'], "<order_id>")
        elif entity_type == 'ITEM':
            entity_typex = 'item'
            modtext = modtext.replace(ent['word'], "<item>")

        entity_list.append({'value': ent['word'], 'entity': entity_typex})

    hasil = get_intent(text, model, tokenizer, label_encoder, entity_list, modtext)
    return hasil

# =======================================================
# FLASK ROUTE
# =======================================================
@app.route("/model/parse", methods=["POST"])
def parse():
    data = request.get_json()
    user_input = data.get("text", "")
    print(f"Text: {user_input}")

    response = get_intent_and_entity(user_input)
    print(response)

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000)
