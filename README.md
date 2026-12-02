# Tutorial 14 — Recurrent Neural Networks (PyTorch)

Both parts of Tutorial 14, implemented in **PyTorch** (the handouts use TensorFlow/Keras):

- **14_A — Named Entity Recognition** with a simple RNN (many-to-many: one label per word).
- **14_B — English → Urdu translation** with an RNN encoder-decoder, plus a **one-to-many RNN for baby-name generation**.

Each part reproduces the handout example, fixes the problems in the handout code, uses an **own dataset**, and runs the tasks
(changing the number of units, epochs and learning rate). Every reported number is the mean of 3 random seeds.

| | Result |
|---|---|
| NER — SimpleRNN, own dataset | entity macro-F1 **0.83** (new sentences) / 0.57 (names never seen in training) |
| NER — BiRNN + word dropout | **0.91 / 0.90** |
| Translation — SimpleRNN (handout model), unseen test sentences | BLEU **0.62**, 45 % exact |
| Translation — GRU | BLEU **0.95**, 91 % exact |
| Baby names (SimpleRNN, temperature 0.8) | 65–75 % new names, 92–95 % unique |

---

## Repository structure

```
tutorial-14-rnn-pytorch/
├── rnn14/                              # Python package
│   ├── common.py                       # vocabulary (with <unk>), padding, seeding
│   ├── ner.py                          # 14_A: dataset, RNN tagger, training, metrics
│   ├── translation_data.py             # 14_B: own English–Urdu dataset
│   ├── translation.py                  # 14_B: encoder-decoder, teacher forcing, greedy decoding, BLEU
│   ├── names.py                        # 14_B task: one-to-many name generator
│   └── plots.py
├── scripts/
│   ├── part_a_ner.py                   # 14_A: handout example, own dataset, units/epochs/lr sweeps, improvements
│   ├── part_b_translation.py           # 14_B: handout example, own dataset, sweeps, RNN vs GRU vs LSTM
│   └── part_b_baby_names.py            # 14_B: baby-name generation
├── notebooks/
│   ├── Tutorial_14A_RNN_NER_PyTorch.ipynb
│   └── Tutorial_14B_RNN_Translation_PyTorch.ipynb
├── data/
│   ├── ner_dataset.tsv                 # own NER dataset (word<TAB>tag)
│   ├── en_ur_pairs.tsv                 # own English–Urdu pairs (train / test)
│   └── baby_names.csv                  # US Census 1990 first names
├── results/                            # JSON results and figures
├── tests/test_rnn14.py
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-14-rnn-pytorch.git
cd tutorial-14-rnn-pytorch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/part_a_ner.py           # ~1 min on CPU
python scripts/part_b_translation.py   # ~8 min on CPU
python scripts/part_b_baby_names.py    # ~30 s on CPU
pytest -q
```

The notebooks (open them from inside `notebooks/`) train the main models live — each takes seconds — and load the sweep results from `results/`.

---

## How an RNN works

An RNN reads a sequence one element at a time and keeps a hidden state, a memory of everything read so far:

h<sub>t</sub> = tanh(W<sub>x</sub> x<sub>t</sub> + W<sub>h</sub> h<sub>t−1</sub> + b),  ŷ<sub>t</sub> = softmax(W<sub>y</sub> h<sub>t</sub> + b<sub>y</sub>)

The same weights are used at every step, so sequences of any length can be processed. Three arrangements are used here:

| Type | Used for | Input → output |
|---|---|---|
| many-to-many (aligned) | NER | one label for every word |
| many-to-many (encoder-decoder) | translation | read the English sentence, then write an Urdu sentence of a different length |
| one-to-many | baby names | one gender → a sequence of letters |

---

# Part A — Named Entity Recognition (Tutorial 14_A)

**Model** (as in the handout): `Embedding(vocab, 50) → SimpleRNN(50, return_sequences=True) → Dropout(0.1) → TimeDistributed(Dense(4, softmax))`
→ `nn.Embedding → nn.RNN → nn.Dropout → nn.Linear` applied at every time step.

### Fixes to the handout code

| Problem in the handout | Effect | Fix |
|---|---|---|
| Sentence 1 has 6 words but **7 labels** | labels shifted / extra label | one label per word |
| "Mountain **View**" labelled O | wrong ground truth | both words LOCATION |
| Labels padded with **0**, and `LabelEncoder` maps 0 to **LOCATION** (alphabetical), not O | model is trained to predict LOCATION on padding | padding label −100, ignored by the loss (`ignore_index`) |
| `Tokenizer` **drops unknown words** | for "Barack Obama went to Hawaii" only 3 of 5 words are predicted and `zip()` gives "went" Hawaii's label | unknown words → `<unk>` token |

With these fixes, the handout model (2 sentences, 3 epochs) runs correctly, but 3 epochs is far too few (training accuracy 33 %), and with only
two sentences it labels the unknown words "went" and "to" as LOCATION.

### Own dataset

Generated from 30 sentence templates (*"{PER} was born in {LOC}"*, *"{ORG} opened a new office in {LOC}"*, …) with 30 people, 30 places and 30
organisations, mixing Pakistani and international names (Imran Khan, Malala Yousafzai, Lahore, Skardu, NUST, Pakistan Cricket Board, Google, …).
Saved in [`data/ner_dataset.tsv`](data/ner_dataset.tsv).

| Split | Sentences | Tests |
|---|---:|---|
| Train | 400 | 24 templates, two thirds of the entities |
| Test — new sentences | 80 | 6 sentence structures never seen in training |
| Test — unseen entities | 80 | names never seen in training (they become `<unk>`) |

**Baseline** (50 units, 10 epochs, batch 16, Adam 1e-3): macro-F1 **0.83 ± 0.01** on new sentences, **0.57 ± 0.18** on unseen entities.
A left-to-right RNN has no context at the first word of a sentence, so unknown first names ("Zainab", "Hamza") are the hardest.

### Task — units, epochs, learning rate

| Units | 4 | 8 | 16 | 32 | **50** | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1, new sentences | 0.48 | 0.74 | **0.87** | 0.85 | 0.83 | 0.76 | 0.78 |
| F1, unseen entities | 0.14 | 0.34 | 0.28 | 0.57 | 0.57 | 0.57 | 0.59 |

| Epochs | 1 | 2 | **3** (handout) | 5 | 10 | 20 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1, new sentences | 0.38 | 0.52 | 0.65 | 0.77 | 0.83 | 0.86 | **0.87** |
| F1, unseen entities | 0.20 | 0.36 | 0.49 | 0.57 | 0.57 | 0.55 | 0.56 |

| Learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1, new sentences | 0.38 | 0.67 | 0.83 | 0.88 | 0.90 | 0.94 | **0.96** |
| F1, unseen entities | 0.21 | 0.51 | 0.57 | 0.55 | **0.58** | 0.48 | 0.29 |

| Units | Epochs | Learning rate |
|---|---|---|
| ![](results/figures/a_sweep_units.png) | ![](results/figures/a_sweep_epochs.png) | ![](results/figures/a_sweep_lr.png) |

- **Units:** 4–8 units underfit; **16–50 units** are enough; 128–256 units bring no gain on 400 sentences.
- **Epochs:** the handout's 3 epochs are clearly too few; performance levels off after **~10 epochs**.
- **Learning rate:** 1e-4 – 3e-4 is too slow for 10 epochs. **1e-2** gives the best balance. Very high rates (0.03–0.1) fit the known words
  best but **overfit to them**: unseen-entity F1 falls to 0.29.

### Extra — recognising names never seen in training

| Model | F1 new sentences | F1 unseen entities |
|---|---:|---:|
| SimpleRNN (baseline) | 0.83 | 0.57 |
| + word dropout 0.1 (randomly replace training words by `<unk>`) | 0.87 | 0.83 |
| Bidirectional RNN | 0.86 | 0.59 |
| **Bidirectional RNN + word dropout** | **0.91** | **0.90** |
| Bidirectional LSTM + word dropout | 0.90 | 0.91 |

![Own sentences](results/figures/a_best_my_sentences.png)

Word dropout teaches the model to label unknown words from context, and the bidirectional RNN also sees the words that follow
("Zainab Abbas **works at** …").

---

# Part B — English → Urdu translation (Tutorial 14_B)

**Model** (as in the handout): encoder `Embedding(128) → SimpleRNN(256)`; decoder `Embedding(128) → SimpleRNN(256, initial_state=encoder state) → Dense(vocab, softmax)`.

### Fixes to the handout code

| Problem in the handout | Effect | Fix |
|---|---|---|
| Decoder input `y_pad`, target `y_shifted` (shifted **right**: target[t] = input[t−1]) | the decoder only copies its previous input; 100 % training accuracy, but it never learns to translate | standard teacher forcing: input `<sos> y`, target `y <eos>` (shifted **left**) |
| `translate()` runs one pass with an **all-zeros** decoder input | cannot produce a sentence | greedy decoding: generate one word at a time and feed it back, stop at `<eos>` |
| `Tokenizer(filters='')` keeps punctuation attached ("you?", "you!") | the same word gets several ids | punctuation split into separate tokens |
| Padding counted in the loss | the model learns to predict padding | `ignore_index=0` |

Both versions on the handout's four sentences (100 epochs): both reach 100 % training accuracy, but only the fixed one translates:

| Input | Fixed | Handout version |
|---|---|---|
| I love programming. | مجھے پروگرامنگ پسند ہے۔ | پسند مجھے پروگرامنگ پسند ہے ۔ ہیں آپ ۔ ہیں |
| What is your name? | آپ کا نام کیا ہے؟ | ، آپ کا نام کیا ہے ۔ ۔ کیسے ہیں |

With only four training sentences, the fixed model memorises them, and the handout's own example `" I love Programming"` (without the full stop)
is already translated wrongly. That shows why a larger dataset is needed.

### Own dataset

[`data/en_ur_pairs.tsv`](data/en_ur_pairs.tsv): **64 hand-written everyday pairs** + **210 template pairs** (7 patterns × 30 nouns) in which the
Urdu possessive/adjective **agrees with the noun's gender**: *This is my pen* → یہ **میرا** قلم ہے, *This is my book* → یہ **میری** کتاب ہے,
*I need a new car* → مجھے **نئی** گاڑی چاہیے. **Test set:** 31 template sentences whose (pattern, noun) combination never appears in training.
Metrics: BLEU-4, exact match, word accuracy.

**Baseline SimpleRNN (256 units, 100 epochs, lr 1e-3): BLEU 0.62 ± 0.03, exact match 45 %.** The errors are revealing: in the seed-0 run, 15 of
the 17 wrong translations differ from the reference only in the noun, and in 13 of them the noun was swapped for **another noun of the same
gender** (*This is my bicycle* → یہ میری **چھتری** ہے). The sentence summary keeps the structure and the grammatical gender, but loses the exact
word: the classic memory limitation of a simple RNN.

### Task — units, epochs, learning rate

| Units | 32 | 64 | 128 | **256** (handout) | 512 |
|---|---:|---:|---:|---:|---:|
| Test BLEU | 0.18 | 0.25 | 0.54 | 0.62 | **0.69** |
| Exact match | 0 % | 1 % | 35 % | 45 % | **51 %** |

| Epochs | 10 | 25 | 50 | **100** (handout) | 150 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| Test BLEU | 0.24 | 0.38 | 0.55 | 0.62 | 0.67 | **0.69** |

| Learning rate | 1e-4 | 3e-4 | **1e-3** | 3e-3 | 1e-2 |
|---|---:|---:|---:|---:|---:|
| Test BLEU | 0.30 | 0.51 | **0.62** | 0.56 | 0.41 |

| Units | Epochs | Learning rate |
|---|---|---|
| ![](results/figures/b_sweep_units.png) | ![](results/figures/b_sweep_epochs.png) | ![](results/figures/b_sweep_lr.png) |

- **Units:** one vector must hold the whole sentence, so translation needs a large hidden state; quality grows steadily up to 512 units.
- **Epochs:** training loss is below 0.05 after 50 epochs, but test BLEU keeps rising slowly up to 200 epochs, with no sign of overfitting.
- **Learning rate:** 1e-3 is best. Smaller rates are too slow; larger ones make the simple RNN's training less stable.

### Extra — SimpleRNN vs GRU vs LSTM

| Cell (256 units, 100 epochs) | BLEU | Exact match |
|---|---:|---:|
| SimpleRNN | 0.62 ± 0.03 | 45 % |
| **GRU** | **0.95 ± 0.05** | **91 %** |
| LSTM | 0.95 ± 0.03 | 91 % |

The gates of GRU/LSTM keep the exact noun in memory, so the noun-swap errors disappear (*This is my bicycle* → یہ میری سائیکل ہے).

---

# Part B task — One-to-many RNN for baby-name generation

**One input:** the gender (boy/girl), embedded and used as the RNN's initial hidden state. **Many outputs:** the name, one letter at a time.
Each generated letter is fed back as the next input until the end token.

```
gender ─► h0 ─► RNN ─► 'a' ─► RNN ─► 'l' ─► RNN ─► 'i' ─► RNN ─► <end>
```

- **Data:** 5,494 first names from the US Census 1990 (1,219 boys, 4,275 girls; public domain, via the `names` package) →
  [`data/baby_names.csv`](data/baby_names.csv).
- **Model:** character embedding (32) → SimpleRNN(128) → Dense(29), Adam 3e-3, early stopping on a 10 % validation split (best epoch 18).

| Temperature | New names (boys / girls) | Unique | Examples |
|---|---:|---:|---|
| 0.5 | 53 % / 29 % | 69–72 % | Darry, Colbert · Samara, Keanne, Annita |
| **0.8** | **75 % / 65 %** | **92–95 %** | Dedroy, Marcely, Barton · Dometra, Kerrie, Emilis |
| 1.2 | 91 % / 85 % | 99 % | Lorgen, Roedan · Karene, Glandida, Margena |

![Name statistics](results/figures/b_names_statistics.png)

- **Temperature** trades realism for novelty; **0.8** gives new but name-like results.
- The generated names follow the real first-letter and length distributions and the gender patterns: 45 % of generated girl names end in
  "a" (real 41 %), but only 6 % of boy names do (real 1 %).
- **Gender control is weaker for boys:** of generated names that are real names, 99 % of "girl" names are girl names, but only 59 % of "boy"
  names are boy names (GRU/LSTM: 73 %). The data has 3.5× more girl names, and the gender enters only once, as the initial state, which a simple
  RNN gradually forgets. Feeding the gender at every step or balancing the classes would improve this.

---

## Conclusions

- RNNs process sequences step by step with a shared set of weights and a hidden state; the same building block solves tagging (many-to-many),
  translation (encoder-decoder) and generation (one-to-many).
- **Number of units:** small tasks (NER) need few units (16–50); tasks that compress a whole sentence (translation) need many (256–512).
- **Epochs:** the handouts' 3 epochs (NER) are too few; translation keeps improving beyond 100 epochs.
- **Learning rate:** around 1e-3 (up to 1e-2 for NER); too high causes instability or overfitting to known words.
- The SimpleRNN's short memory is its main limitation: it forgets exact words in long sequences (translation, gender in name generation).
  GRU/LSTM cells, bidirectional reading and word dropout fix the problems observed here.

## Data sources

- NER and English–Urdu datasets: created for this repository.
- Baby names: US Census Bureau, 1990 census first-name frequency lists (public domain), distributed with the `names` Python package.
