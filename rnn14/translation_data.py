"""Own English → Urdu parallel dataset.

Two parts:
1. ``CONVERSATION`` — hand-written everyday sentence pairs (including the handout's four examples).
2. ``TEMPLATES`` × ``NOUNS`` — sentence patterns filled with 30 everyday nouns. Urdu adjectives and possessives agree
   with the noun's grammatical gender (میرا / میری, نیا / نئی, اچھا / اچھی), so the model has to learn this agreement.

The test set consists of template sentences whose (pattern, noun) **combination never appears in training** — every
word and pattern has been seen, but not together — which measures whether the model generalises instead of memorising.
"""

from __future__ import annotations

import random

# (English, Urdu)
HANDOUT_PAIRS = [
    ("Hello, how are you?", "ہیلو، آپ کیسے ہیں؟"),
    ("I am fine, thank you!", "میں ٹھیک ہوں، شکریہ!"),
    ("What is your name?", "آپ کا نام کیا ہے؟"),
    ("I love programming.", "مجھے پروگرامنگ پسند ہے۔"),
]

CONVERSATION = HANDOUT_PAIRS + [
    ("My name is Ali.", "میرا نام علی ہے۔"),
    ("Where do you live?", "آپ کہاں رہتے ہیں؟"),
    ("I live in Lahore.", "میں لاہور میں رہتا ہوں۔"),
    ("Good morning.", "صبح بخیر۔"),
    ("Good night.", "شب بخیر۔"),
    ("Thank you very much.", "بہت شکریہ۔"),
    ("What time is it?", "کیا وقت ہوا ہے؟"),
    ("I am a student.", "میں طالب علم ہوں۔"),
    ("He is my brother.", "وہ میرا بھائی ہے۔"),
    ("She is my sister.", "وہ میری بہن ہے۔"),
    ("I am hungry.", "مجھے بھوک لگی ہے۔"),
    ("I am thirsty.", "مجھے پیاس لگی ہے۔"),
    ("Please sit down.", "براہ کرم بیٹھ جائیں۔"),
    ("Come here.", "یہاں آؤ۔"),
    ("How old are you?", "آپ کی عمر کیا ہے؟"),
    ("I do not understand.", "مجھے سمجھ نہیں آئی۔"),
    ("Can you help me?", "کیا آپ میری مدد کر سکتے ہیں؟"),
    ("The weather is nice today.", "آج موسم اچھا ہے۔"),
    ("It is very hot today.", "آج بہت گرمی ہے۔"),
    ("It is raining.", "بارش ہو رہی ہے۔"),
    ("I am going home.", "میں گھر جا رہا ہوں۔"),
    ("See you tomorrow.", "کل ملتے ہیں۔"),
    ("What are you doing?", "آپ کیا کر رہے ہیں؟"),
    ("I am reading a book.", "میں کتاب پڑھ رہا ہوں۔"),
    ("I drink tea every day.", "میں روزانہ چائے پیتا ہوں۔"),
    ("Pakistan is a beautiful country.", "پاکستان ایک خوبصورت ملک ہے۔"),
    ("Karachi is a big city.", "کراچی ایک بڑا شہر ہے۔"),
    ("I speak Urdu.", "میں اردو بولتا ہوں۔"),
    ("Do you speak English?", "کیا آپ انگریزی بولتے ہیں؟"),
    ("I am learning deep learning.", "میں ڈیپ لرننگ سیکھ رہا ہوں۔"),
    ("This is very easy.", "یہ بہت آسان ہے۔"),
    ("This is very difficult.", "یہ بہت مشکل ہے۔"),
    ("I am happy.", "میں خوش ہوں۔"),
    ("I am tired.", "میں تھکا ہوا ہوں۔"),
    ("How much is this?", "یہ کتنے کا ہے؟"),
    ("Open the door.", "دروازہ کھولو۔"),
    ("Close the window.", "کھڑکی بند کرو۔"),
    ("I will call you later.", "میں آپ کو بعد میں فون کروں گا۔"),
    ("My father is a doctor.", "میرے والد ڈاکٹر ہیں۔"),
    ("We are friends.", "ہم دوست ہیں۔"),
    ("I love my country.", "مجھے اپنے ملک سے محبت ہے۔"),
    ("Welcome.", "خوش آمدید۔"),
    ("Goodbye.", "خدا حافظ۔"),
    ("Congratulations!", "مبارک ہو!"),
    ("Excuse me.", "معاف کیجیے۔"),
    ("The food is delicious.", "کھانا مزیدار ہے۔"),
    ("I like cricket.", "مجھے کرکٹ پسند ہے۔"),
    ("What is this?", "یہ کیا ہے؟"),
    ("Who are you?", "آپ کون ہیں؟"),
    ("I go to university every day.", "میں روزانہ یونیورسٹی جاتا ہوں۔"),
    ("The exam is tomorrow.", "امتحان کل ہے۔"),
    ("I have a question.", "میرا ایک سوال ہے۔"),
    ("The class has started.", "کلاس شروع ہو گئی ہے۔"),
    ("Where is the hospital?", "ہسپتال کہاں ہے؟"),
    ("Where is the mosque?", "مسجد کہاں ہے؟"),
    ("I am at home.", "میں گھر پر ہوں۔"),
    ("Please speak slowly.", "براہ کرم آہستہ بولیں۔"),
    ("I am learning Urdu.", "میں اردو سیکھ رہا ہوں۔"),
    ("Water is very important.", "پانی بہت ضروری ہے۔"),
    ("Let us go.", "چلو چلیں۔"),
]

# English noun -> (Urdu noun, gender) with m = masculine, f = feminine
NOUNS = {
    "book": ("کتاب", "f"), "pen": ("قلم", "m"), "car": ("گاڑی", "f"), "house": ("گھر", "m"),
    "phone": ("فون", "m"), "computer": ("کمپیوٹر", "m"), "chair": ("کرسی", "f"), "door": ("دروازہ", "m"),
    "room": ("کمرہ", "m"), "bag": ("بیگ", "m"), "watch": ("گھڑی", "f"), "key": ("چابی", "f"),
    "cap": ("ٹوپی", "f"), "bicycle": ("سائیکل", "f"), "shirt": ("قمیض", "f"), "lamp": ("لیمپ", "m"),
    "bottle": ("بوتل", "f"), "cup": ("کپ", "m"), "plate": ("پلیٹ", "f"), "laptop": ("لیپ ٹاپ", "m"),
    "umbrella": ("چھتری", "f"), "ball": ("گیند", "f"), "pillow": ("تکیہ", "m"), "mirror": ("آئینہ", "m"),
    "notebook": ("کاپی", "f"), "window": ("کھڑکی", "f"), "fan": ("پنکھا", "m"), "bed": ("بستر", "m"),
    "shoe": ("جوتا", "m"), "table": ("میز", "f"),
}

# (English pattern, Urdu masculine form, Urdu feminine form); {n} = noun
TEMPLATES = [
    ("Where is the {n}?", "{n} کہاں ہے؟", "{n} کہاں ہے؟"),
    ("This is my {n}.", "یہ میرا {n} ہے۔", "یہ میری {n} ہے۔"),
    ("I need a new {n}.", "مجھے نیا {n} چاہیے۔", "مجھے نئی {n} چاہیے۔"),
    ("The {n} is very good.", "{n} بہت اچھا ہے۔", "{n} بہت اچھی ہے۔"),
    ("Please give me the {n}.", "براہ کرم مجھے {n} دیں۔", "براہ کرم مجھے {n} دیں۔"),
    ("I like this {n}.", "مجھے یہ {n} پسند ہے۔", "مجھے یہ {n} پسند ہے۔"),
    ("The {n} is very big.", "{n} بہت بڑا ہے۔", "{n} بہت بڑی ہے۔"),
]


def template_pairs() -> list[tuple[str, str, str, str]]:
    """All (english, urdu, template_index, noun) combinations."""
    out = []
    for ti, (en, ur_m, ur_f) in enumerate(TEMPLATES):
        for noun, (ur_noun, g) in NOUNS.items():
            out.append((en.format(n=noun), (ur_m if g == "m" else ur_f).format(n=ur_noun), ti, noun))
    return out


def build_dataset(test_fraction: float = 0.15, seed: int = 0):
    """Return (train_pairs, test_pairs). Test = held-out template/noun combinations."""
    rng = random.Random(seed)
    tp = template_pairs()
    rng.shuffle(tp)
    n_test = int(len(tp) * test_fraction)
    test = [(e, u) for e, u, _, _ in tp[:n_test]]
    train = list(CONVERSATION) + [(e, u) for e, u, _, _ in tp[n_test:]]
    return train, test
