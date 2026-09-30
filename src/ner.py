import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import spacy


print("Loading Legal NER model...")
ner_model = spacy.load("en_legal_ner_trf")
print("Legal NER model loaded.")

#NER
def extract_entities(text):
    doc = ner_model(text)

    return [
        {
            "text": entity.text,
            "label": entity.label_
        }
        for entity in doc.ents
    ]



def create_legal_keys(entities):
    import re

    statute_mapping = {
        "indian penal code": "IPC",
        "i.p.c.": "IPC",
        "ipc": "IPC",
        "code of criminal procedure": "CrPC",
        "crpc": "CrPC",
        "evidence act": "Evidence Act",
        "constitution": "Constitution",
    }

    legal_keys = set()

    for i, entity in enumerate(entities):

        if entity["label"] != "PROVISION":
            continue

        numbers = re.findall(
            r"(?:section|sections|s\.|a\.|as\.)\s*(\d+)",
            entity["text"].lower()
        )

        # Look around the provision entity for a nearby STATUTE
        nearby_statute = None

        for next_entity in entities[i:i + 3]:
            if next_entity["label"] == "STATUTE":
                nearby_statute = statute_mapping.get(
                    next_entity["text"].strip().lower()
                )
                break

        if nearby_statute:
            for number in numbers:
                legal_keys.add(
                    f"{nearby_statute} {number}"
                )

    return sorted(legal_keys)

def match_legal_keys(legal_keys, legal_corpus):
    matches = []

    for row in legal_corpus:
        db_key = f"{row['source_document']} {row['section_number']}"

        if db_key in legal_keys:
            matches.append(row)

    return matches