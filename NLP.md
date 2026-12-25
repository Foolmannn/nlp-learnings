# Natural Language Processing (NLP) – Complete Detailed Study Notes

THEORY • MATHEMATICS • PYTHON • MACHINE LEARNING • DEEP LEARNING • TRANSFORMERS

These notes are designed as a comprehensive learning and revision resource for Natural Language Processing (NLP). Since you have already learned the concepts through YouTube, the focus here is on developing a deeper understanding of **how NLP works internally, why particular algorithms are used, the mathematics behind them, and how to implement them in Python.**

The notes progress from fundamentals to advanced NLP, connecting traditional NLP techniques with modern deep-learning-based language models.

## Complete NLP roadmap

1. **Introduction to NLP**
   
   Definition, objectives, applications, challenges, NLP pipeline and levels of language processing.
2. **Text preprocessing and normalization**
   
   Tokenization, lowercasing, stop words, stemming, lemmatization, regex, cleaning.
3. **Text representation and feature extraction**
   
   One-hot encoding, Bag of Words, N-grams, TF-IDF, word embeddings.
4. **Linguistic analysis**
   
   Morphology, POS tagging, parsing, syntax, semantics, pragmatics and named entities.
5. **Grammar and language structure**
   
   Context-Free Grammar (CFG), constituency parsing, dependency parsing and ambiguity.
6. **Text mining and text classification**
   
   Classification, clustering, sentiment analysis, topic modeling and information extraction.
7. **Traditional NLP and machine learning**
   
   Naive Bayes, Logistic Regression, SVM, HMM and sequence labeling.
8. **Neural NLP**
   
   Neural networks, embeddings, RNN, LSTM, GRU and sequence-to-sequence models.
9. **Attention and Transformers**
   
   Self-attention, positional encoding, encoder-decoder architecture, BERT and GPT.
10. **Advanced NLP applications**
    
    Translation, summarization, question answering, language generation, chatbots and RAG.
11. **Evaluation and practical implementation**
    
    Accuracy, precision, recall, F1, BLEU, ROUGE, perplexity and complete projects.

---

# 1. Introduction to Natural Language Processing

## 1.1 What is NLP?

**Natural Language Processing (NLP)** is a subfield of Artificial Intelligence (AI) that enables computers to understand, interpret, process, analyze and generate human languages.

Human languages include\:

- English
- Nepali
- Hindi
- Chinese
- Japanese
- Spanish
- And thousands of other languages.

Computers traditionally understand structured numerical and symbolic data. Human languages, however, are unstructured, ambiguous and context-dependent.

NLP bridges this gap by converting human language into a representation that machines can process mathematically.

**Example\:**

Consider the sentence\:

> I love machine learning.

A computer initially receives this as a sequence of characters. NLP techniques can transform it into\:

1. Tokens: `["I", "love", "machine", "learning"]`
2. Numerical representation: `[12, 45, 102, 103]`
3. Semantic representation: A numerical vector representing the meaning of the sentence.
4. Model output: Positive sentiment, topic = technology, etc.

The important idea is that NLP converts language into a representation from which a machine-learning model can learn patterns.

## 1.2 Relationship between AI, ML, DL and NLP
| Field | Meaning |
|--------|--------|
| Artificial Intelligence | Making machines perform tasks requiring intelligence. |
| Machine Learning | Learning patterns from data instead of explicitly programming every rule. |
| Deep Learning | Learning complex representations using multilayer neural networks. |
| NLP | Processing, understanding and generating human language. |

NLP is an application area of AI. It can use\:

- Rule-based techniques.
- Statistical methods.
- Traditional machine learning.
- Deep learning.
- Large language models.

**Important\:** NLP is not exclusively deep learning. Many NLP tasks can be performed using relatively simple algorithms such as Naive Bayes and TF-IDF.

## 1.3 Applications of NLP

| Application | Description | Example |
|--------|--------|--------|
| Sentiment analysis | Identifying opinions and emotions | Positive/negative reviews |
| Machine translation | Translating one language into another | English to Nepali |
| Chatbots | Conversational systems | Customer support |
| Text summarization | Generating shorter versions of documents | News summaries |
| Speech recognition | Converting speech into text | Voice typing |
| Named Entity Recognition | Identifying people, locations and organizations | Kathmandu, Google |
| Spam detection | Detecting unwanted messages | Email spam |
| Question answering | Answering questions using text | AI assistants |
| Text classification | Assigning categories to documents | News categorization |
| Information extraction | Extracting useful information | Extracting dates and prices |

## 1.4 Challenges in NLP

Human language is difficult to process because of several characteristics.

**1\. Ambiguity**

A word or sentence can have multiple meanings.

Example\:

- I went to the bank to deposit money.
- I sat near the river bank.

The word `bank` has different meanings.

**2\. Context dependency**

The meaning of a sentence depends on its surrounding context.

Example\:

\- The movie was sick.

Depending on context, sick could mean ill or exceptionally good.

**3\. Synonyms**

Different words may express similar meanings.

Example: Happy, joyful, delighted.

**4\. Polysemy**

A single word can have multiple related meanings.

Example: Head of a person, head of a department.

**5\. Sarcasm and irony**

Example\:

> Great\! Another exam tomorrow\!

The literal meaning is positive, but the actual sentiment may be negative.

**6\. Language variation**

- Different dialects.
- Slang.
- Abbreviations.
- Spelling mistakes.
- Informal expressions.

**7\. Morphological complexity**

Words can have multiple forms.

Example\:

`play → plays → played → playing`

**8\. Long-range dependencies**

The meaning of a word can depend on another word far earlier in a sentence.

Example\:

> The book that I purchased last week from the bookstore near my college is interesting.

Understanding the subject and its relationship to the verb requires tracking long-distance relationships.

---

# 2. Levels of NLP

Language processing is commonly divided into different linguistic levels. Each level focuses on a different aspect of human language.
![](./images/linguisticAnalysis.jpg)

## 2.1 Phonological Analysis

Phonology deals with the sound system of language.

It focuses on\:

- Speech sounds.
- Phonemes.
- Pronunciation.
- Sound patterns.
- Stress and intonation.

Example\:

The words `bat` and `pat` differ by only one phoneme.

Phonological processing is important in speech recognition and speech synthesis.

## 2.2 Morphological Analysis

Morphology studies the internal structure and formation of words.

A word can contain smaller meaningful units called **morphemes**\.

Example\:

`unhappiness`

Can be divided into\:

- `un` – prefix.
- `happy` – root.
- `ness` – suffix.

Types of morphemes\:

| Type | Meaning | Example |
|--------|--------|--------|
| Free morpheme | Can exist independently | Book, happy |
| Bound morpheme | Cannot exist independently | un-, -ed, -ness |
| Prefix | Added before the root | Unhappy |
| Suffix | Added after the root | Happiness |
| Root | Core meaning | Happy |

Morphological analysis helps identify the relationship between word forms.

## 2.3 Lexical Analysis

Lexical analysis deals with individual words and their properties.

It involves\:

- Identifying words.
- Determining word boundaries.
- Identifying word classes.
- Looking up dictionary meanings.
- Recognizing lexical units.

Example\:

Sentence: `The students are studying NLP.`

Lexical units\:

`The | students | are | studying | NLP`

## 2.4 Syntactic Analysis

Syntax studies the grammatical structure of sentences.

It determines how words are arranged and how they relate grammatically.

Example\:

`The boy eats an apple.`

Possible grammatical structure\:

- Subject: The boy.
- Verb: eats.
- Object: an apple.

A syntactic parser can generate a tree representing this structure.

## 2.5 Semantic Analysis

Semantics focuses on the meaning of words, phrases and sentences.

Example\:

`The dog chased the cat.`

Semantic analysis identifies\:

- Agent: Dog.
- Action: Chased.
- Object: Cat.

It also helps distinguish words with different meanings.

Example\:

`He deposited money in the bank.`

Here, bank refers to a financial institution.

## 2.6 Discourse Analysis

Discourse analysis studies relationships between multiple sentences.

It considers the overall meaning of a passage or conversation.

Example\:

> Ram purchased a laptop. He uses it for programming.

A discourse system needs to identify\:

- He → Ram.
- It → Laptop.

This is an example of coreference resolution.

## 2.7 Pragmatic Analysis

Pragmatics studies the intended meaning of language based on context and real-world knowledge.

Example\:

> Can you open the window?

Literally, it asks about someone's ability.

Practically, it is a request to open the window.

Pragmatic analysis considers\:

- Speaker intention.
- Context.
- Social conventions.
- Implied meaning.
- World knowledge.

### Comparison of NLP levels

| Level | Main focus |
|--------|--------|
| Phonological | Sounds |
| Morphological | Word formation |
| Lexical | Individual words |
| Syntactic | Sentence structure |
| Semantic | Meaning |
| Discourse | Relationships across sentences |
| Pragmatic | Intended meaning in context |

---

# 3. NLP Pipeline

An NLP pipeline is a sequence of operations used to transform raw text into meaningful information or model predictions.
![](./images/mlnlp_pipeline.jpg)

A typical pipeline consists of\:

1. Data collection.
2. Text cleaning.
3. Tokenization.
4. Normalization.
5. Linguistic processing.
6. Feature extraction.
7. Model training.
8. Prediction.
9. Evaluation.

Let's understand each stage.

## 3.1 Data Collection

The first step is collecting textual data.

Sources include\:

- Websites.
- Social media.
- Books.
- News articles.
- Emails.
- Customer reviews.
- Research papers.
- Documents.

Example dataset\:

```python
texts = [
    "I love machine learning",
    "NLP is interesting",
    "Deep learning is powerful",
    "I hate spam messages"
]
```

## 3.2 Text Cleaning

Raw text often contains unnecessary characters and formatting.

Example\:

```text
"Hello!!! Visit https://example.com 😊 #NLP"
```

After cleaning\:

```text
"Hello Visit NLP"
```

However, cleaning must be task-dependent. Removing emojis, punctuation or URLs is not always desirable.

## 3.3 Tokenization

Tokenization divides text into smaller units called tokens.

Example\:

```text
Natural Language Processing is interesting.
```

Word tokens\:

```python
["Natural", "Language", "Processing", "is", "interesting", "."]
```

## 3.4 Normalization

Normalization converts different forms of text into a consistent representation.

Examples\:

- `HELLO → hello`
- `running → run` $depending on normalization method)
- `U.S.A. → USA` \(depending on task)

## 3.5 Feature Extraction

Machine-learning algorithms require numerical input.

Therefore, text must be converted into numerical features.

Common methods\:

- One-hot encoding.
- Bag of Words.
- TF-IDF.
- Word embeddings.
- Contextual embeddings.

## 3.6 Model Training

The extracted numerical features are provided to a model.

Examples\:

- Naive Bayes.
- Logistic Regression.
- SVM.
- Neural networks.
- Transformers.

## 3.7 Prediction and Evaluation

The trained model generates predictions.

Example\:

```text
Input: "This movie is amazing"
Output: Positive sentiment
```

Evaluation measures how accurately the model performs.

---

# 4. Text Preprocessing and Normalization

Text preprocessing is one of the most important stages of traditional NLP.

Raw text contains variations, noise, inconsistent formatting and unnecessary information. Preprocessing converts it into a form that is easier for algorithms to analyze.

## 4.1 Lowercasing

Converts all text into lowercase.

```python
text = "Natural Language Processing IS Interesting"

text = text.lower()

print(text)
```

Output\:

```text
natural language processing is interesting
```

**Why?**

Without lowercasing, a computer may treat `Apple`, `apple` and `APPLE` as three different tokens.

Limitation: Case sometimes carries meaning.

Example\:

- `US` \= United States.
- `us` \= pronoun.

Therefore, lowercasing is not always appropriate.

## 4.2 Removing Punctuation

Punctuation can be removed when it does not contribute useful information.

```python
import string

text = "Hello!!! NLP is interesting, isn't it?"

text = text.translate(
    str.maketrans("", "", string.punctuation)
)

print(text)
```

Output\:

```text
Hello NLP is interesting isnt it
```

Notice that removing punctuation also changes contractions such as `isn't`\. In a production pipeline, contractions may need to be expanded before punctuation removal.

## 4.3 Removing Stop Words

Stop words are frequently occurring words that may contribute relatively little to certain NLP tasks.

Examples\:

- is
- am
- are
- the
- a
- an
- in
- on
- of
- and

Example\:

```text
Original:
I am learning natural language processing.

After removing stop words:
learning natural language processing
```

Using NLTK\:

```python
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt_tab")
nltk.download("stopwords")

text = "I am learning natural language processing"

tokens = word_tokenize(text)

stop_words = set(stopwords.words("english"))

filtered = [
    word for word in tokens
    if word.lower() not in stop_words
]

print(filtered)
```

Output\:

```python
['learning', 'natural', 'language', 'processing']
```

**Mathematical intuition\:**

If a word appears in almost every document, it may have little discriminative power.

For example\:

| Word | Document frequency |
|--------|--------|
| the | 1000 |
| machine | 120 |
| learning | 90 |
| transformer | 12 |

However, stop-word removal is task-dependent.

Consider\:

> I do not like this movie.

If `not` is removed, the meaning changes completely.

Therefore, negation words should often be preserved in sentiment analysis.

## 4.4 Stemming

Stemming reduces words to their approximate root form by removing prefixes or suffixes.

Examples\:

| Original | Stem |
|--------|--------|
| Playing | Play |
| Played | Play |
| Studies | Studi |
| Connected | Connect |
| Happiness | Happi |

Stemming generally uses heuristic rules rather than understanding the actual meaning of a word.

### Porter Stemmer

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = [
    "playing",
    "played",
    "studies",
    "connected",
    "happiness"
]

for word in words:
    print(word, "->", stemmer.stem(word))
```

Output\:

```text
playing -> play
played -> play
studies -> studi
connected -> connect
happiness -> happi
```

### Advantages

- Simple and fast.
- Reduces vocabulary size.
- Useful for search and information retrieval.
- Reduces variations of words.

### Disadvantages

- May generate non-dictionary words.
- Can remove meaningful parts of words.
- Does not understand context.
- May incorrectly combine unrelated words.

## 4.5 Lemmatization

Lemmatization converts a word into its proper dictionary base form, called a lemma.

Examples\:

| Original | Lemma |
|--------|--------|
| Running | Run |
| Studies | Study |
| Better | Good |
| Mice | Mouse |
| Was | Be |

Unlike stemming, lemmatization considers linguistic information such as vocabulary and part of speech.

### Using WordNet Lemmatizer

```python
import nltk

from nltk.stem import WordNetLemmatizer

nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

words = [
    "running",
    "studies",
    "mice",
    "better"
]

for word in words:
    print(word, "->", lemmatizer.lemmatize(word))
```

Note: The default lemmatizer assumes a noun unless a POS is supplied. This means `running` may not become `run`\.

Correct POS-aware example\:

```python
print(lemmatizer.lemmatize("running", pos="v"))
print(lemmatizer.lemmatize("better", pos="a"))
```

Output\:

```text
run
good
```

### Stemming vs Lemmatization

| Stemming | Lemmatization |
|--------|--------|
| Uses heuristic rules | Uses linguistic knowledge |
| Usually faster | Usually slower |
| May generate invalid words | Produces dictionary forms |
| Does not require POS | Can use POS information |
| Example: studies → studi | Example: studies → study |

(Important exam concept)

Stemming and lemmatization both reduce vocabulary variations, but lemmatization produces linguistically valid base forms, whereas stemming may produce approximate roots.

## 4.6 Removing HTML Tags

Useful when processing web pages.

```python
from bs4 import BeautifulSoup

html = """
<h1>Welcome to NLP</h1>
<p>Learning text processing.</p>
"""

soup = BeautifulSoup(html, "html.parser")

text = soup.get_text()

print(text)
```

Output\:

```text
Welcome to NLP
Learning text processing.
```

## 4.7 Regular Expressions (Regex)

Regular expressions are patterns used to search, match and manipulate text.

Python provides the `re` module.

Common patterns\:

| Pattern | Meaning |
|--------|--------|
| `\d` | Digit |
| `\w` | Word character |
| `\s` | Whitespace |
| `.` | Any character except newline by default |
| `+` | One or more repetitions |
| `*` | Zero or more repetitions |
| `?` | Zero or one |
| `^` | Beginning of string |
| `$` | End of string |
| `[a-z]` | Lowercase letters |
| `\b` | Word boundary |

Example: Remove URLs.

```python
import re

text = "Visit https://google.com for information"

cleaned = re.sub(
    r"https?://\S+",
    "",
    text
)

print(cleaned)
```

Example: Remove special characters.

```python
text = "Hello!!! NLP @ 2026"

cleaned = re.sub(
    r"[^a-zA-Z0-9\s]",
    "",
    text
)

print(cleaned)
```

## 4.8 Complete Text Preprocessing Example

```python
import re
import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

def preprocess_text(text):

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # 4. Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # 5. Tokenization
    tokens = word_tokenize(text)

    # 6. Stopword removal
    stop_words = set(stopwords.words("english"))

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # 7. Lemmatization
    lemmatizer = WordNetLemmatizer()

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return tokens

text = """
I am learning NLP.
NLP is an interesting field of AI.
Visit https://example.com
"""

print(preprocess_text(text))
```

Remember that preprocessing is not a universal fixed sequence. For example, stop-word removal can be harmful for translation, language modeling and sentiment analysis. Modern transformer models also generally use their own tokenizer and should not have their input aggressively stemmed or stripped of punctuation.

---

# 5. Tokenization in NLP

Tokenization is the process of dividing text into smaller units called tokens.

A token can be\:

- A word.
- A subword.
- A character.
- A punctuation mark.
- A special symbol.

Tokenization is fundamental because most NLP models cannot directly process raw strings. They need token IDs or numerical representations.

## 5.1 Sentence Tokenization

Sentence tokenization divides a paragraph into individual sentences.

Example\:

```text
NLP is interesting. It is a branch of AI.
```

Output\:

```python
[
    "NLP is interesting.",
    "It is a branch of AI."
]
```

Implementation\:

```python
import nltk

from nltk.tokenize import sent_tokenize

nltk.download("punkt_tab")

text = """
NLP is interesting.
It is a branch of artificial intelligence.
It is used in chatbots.
"""

sentences = sent_tokenize(text)

print(sentences)
```

## 5.2 Word Tokenization

Divides sentences into words and other token units.

```python
from nltk.tokenize import word_tokenize

text = "Natural Language Processing is interesting."

tokens = word_tokenize(text)

print(tokens)
```

Output\:

```python
[
    'Natural',
    'Language',
    'Processing',
    'is',
    'interesting',
    '.'
]
```

## 5.3 Character Tokenization

Divides text into individual characters.

Example\:

```python
text = "NLP"

tokens = list(text)

print(tokens)
```

Output\:

```python
['N', 'L', 'P']
```

Character tokenization can help with\:

- Spelling correction.
- Morphological analysis.
- Handling unknown words.
- Character-level language models.

## 5.4 Subword Tokenization

This is widely used in modern language models.

Instead of treating every complete word as a token, words are divided into smaller meaningful or frequently occurring units.

Example\:

```text
unhappiness
```

Possible subword representation\:

```text
un + happi + ness
```

Another example\:

```text
tokenization
```

Possible representation\:

```text
token + ization
```

The exact splitting depends on the tokenizer.

### Why subword tokenization?

Suppose a model has encountered\:

```text
play
playing
played
player
```

But it has never encountered\:

```text
playfulness
```

A word-level tokenizer may consider it an unknown word.

A subword tokenizer can represent it using known components.

Advantages\:

1. Handles rare words.
2. Reduces vocabulary size.
3. Preserves useful word components.
4. Handles many morphological variations.
5. Works well across languages.

## 5.5 Byte Pair Encoding (BPE)

BPE is a subword tokenization algorithm.

It starts with individual characters and repeatedly merges the most frequent adjacent pairs.

Consider the training corpus\:

```text
low
lower
lowest
```

Initially\:

```text
l o w
l o w e r
l o w e s t
```

Suppose `l` and `o` frequently appear together.

Merge\:

```text
lo
```

Next, `lo` and `w` may be merged\:

```text
low
```

The algorithm continues merging frequent pairs until the desired vocabulary size is reached.

### BPE algorithm

1. Initialize vocabulary with characters.
2. Count adjacent token pairs.
3. Find the most frequent pair.
4. Merge that pair.
5. Update the corpus.
6. Repeat until the stopping condition.

**Important\:** BPE does not understand the linguistic meaning of words. It learns frequent subword combinations from data.

## 5.6 WordPiece

WordPiece is a subword tokenization method used by BERT.

It learns subword units using a likelihood-based vocabulary construction approach.

Example\:

```text
playing
```

Possible tokens\:

```text
play ##ing
```

The `##` indicates that the token continues a preceding word.

## 5.7 Unigram Language Model Tokenization

Unigram tokenization begins with a large vocabulary of possible subword units and removes less useful tokens based on their contribution to the likelihood of the training data.

It is used in SentencePiece.

### Comparison

| Tokenizer | Main idea | Example models |
|--------|--------|--------|
| Word-level | One token per word | Traditional NLP |
| Character-level | One token per character | Character RNNs |
| BPE | Repeatedly merge frequent pairs | GPT-style tokenizers |
| WordPiece | Likelihood-based subword vocabulary | BERT |
| Unigram | Remove low-value vocabulary units | T5/SentencePiece-based systems |

---

# 6. Text Representation and Feature Extraction

(Core mathematical foundation of NLP)

This is one of the most important topics in NLP.

Machine-learning algorithms operate on numerical data. Human language is represented as text, so we need to transform it into numbers.

This process is called **text representation** or **feature extraction**\.

## 6.1 One-Hot Encoding

One-hot encoding represents each word using a vector whose length equals the vocabulary size.

Only the position corresponding to the word is 1; all other positions are 0.

Suppose the vocabulary is\:

```text
["I", "love", "NLP"]
```

Vocabulary size\:

$$
V=3
$$

One-hot vectors\:

| Word | Vector |
|--------|--------|
| I | $$1, 0, 0$$ |
| love | $$0, 1, 0$$ |
| NLP | $$0, 0, 1$$ |

Mathematically, for a vocabulary of size \(V$, the one-hot representation of word $w_i$ is\:

$$
x_i=[0,0,\ldots,1,\ldots,0]
$$

Where 1 occurs at the vocabulary index of the word.

### Limitations

1. Very high-dimensional vectors.
2. Sparse representation.
3. No semantic relationship between words.
4. Every word is equally different from every other word.

For example\:

$$
Similarity(\text{king},\text{queen})=0
$$

Under standard one-hot cosine similarity, even semantically related words are orthogonal.

This motivates dense word embeddings.

## 6.2 Bag of Words (BoW)

Bag of Words represents text using the frequency of words in a document.

It ignores grammar and word order.

Consider\:

- Document 1: `I love NLP`
- Document 2: `I love AI`
- Document 3: `NLP is interesting`

Vocabulary\:

```text
["I", "love", "NLP", "AI", "is", "interesting"]
```

Vocabulary size\:

$$
V=6
$$

Document vectors\:

| Document | I | love | NLP | AI | is | interesting |
|--------|--------|--------|--------|--------|--------|--------|
| D1 | 1 | 1 | 1 | 0 | 0 | 0 |
| D2 | 1 | 1 | 0 | 1 | 0 | 0 |
| D3 | 0 | 0 | 1 | 0 | 1 | 1 |

The sentence is represented using word occurrence counts.

### Mathematical representation

Suppose\:

$$
D=\{d_1,d_2,\ldots,d_n\}
$$

And vocabulary\:

$$
V=\{w_1,w_2,\ldots,w_m\}
$$

Then the document-term matrix is\:

$$
X \in \mathbb{R}^{n\times m}
$$

Each element\:

$$
X_{ij}=Count(w_j,d_i)
$$

Where\:

- $n$ \= Number of documents.
- $m$ \= Vocabulary size.
- $X_{ij}$ \= Frequency of word $w_j$ in document $d_i$\.

### Python implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "I love NLP",
    "I love AI",
    "NLP is interesting"
]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
print(X.toarray())
```

Possible output\:

```text
['ai' 'interesting' 'is' 'love' 'nlp']

[[0 0 0 1 1]
 [1 0 0 1 0]
 [0 1 1 0 1]]
```

Notice that the default vectorizer removes the single-character token `I` because its default token pattern requires at least two word characters.

### Advantages

- Easy to understand.
- Simple implementation.
- Works well for many classification tasks.
- Computationally efficient for sparse data.

### Disadvantages

- Ignores word order.
- Ignores semantic meaning.
- Large vocabulary creates high-dimensional data.
- Cannot understand context.

For example\:

- `Dog bites man`
- `Man bites dog`

BoW produces the same representation because both sentences contain the same words.

## 6.3 N-grams

An N-gram is a continuous sequence of $N$ tokens.

N-grams help capture some local word-order information.

Consider\:

```text
I love natural language processing
```

**Unigrams (N=1)\:**

```text
I
love
natural
language
processing
```

**Bigrams (N=2)\:**

```text
I love
love natural
natural language
language processing
```

**Trigrams (N=3)\:**

```text
I love natural
love natural language
natural language processing
```

Mathematically\:

$$
N\text{-gram}=(w_i,w_{i+1},\ldots,w_{i+N-1})
$$

### Python implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "I love natural language processing",
    "I love machine learning"
]

vectorizer = CountVectorizer(
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
```

Here\:

```python
ngram_range=(1, 2)
```

means unigram and bigram features are extracted.

### Advantages

- Captures local word order.
- Helps detect phrases.
- Useful for sentiment analysis.
- Can distinguish phrases such as `not good` and `very good`\.

### Disadvantages

- Feature space grows rapidly.
- Rare combinations create sparse features.
- Cannot capture long-distance relationships effectively.

## 6.4 TF-IDF

(Very important mathematical concept)

TF-IDF stands for **Term Frequency–Inverse Document Frequency**\.

It measures how important a word is to a particular document relative to a collection of documents.

The central idea\:

- Words occurring frequently in a particular document may be important.
- Words occurring in almost every document may be less informative.

TF-IDF combines these two properties.

### A. Term Frequency (TF)

Term Frequency measures how frequently a word occurs in a document.

A simple formula\:

$$
TF(t,d)=\frac{f_{t,d}}{|d|}
$$

Where\:

- $f_{t,d}$ \= Number of occurrences of term $t$ in document $d$\.
- $|d|$ \= Total number of terms in document $d$\.

Example\:

Document\:

```text
NLP is interesting and NLP is powerful
```

Total words\:

$$
|d|=7
$$

Frequency of NLP\:

$$
f_{NLP,d}=2
$$

Therefore\:

$$
TF(NLP,d)=\frac{2}{7}=0.286
$$

### B. Inverse Document Frequency (IDF)

IDF measures how rare or informative a term is across the entire document collection.

Formula\:

$$
IDF(t)=\log\left(\frac{N}{DF(t)}\right)
$$

Where\:

- $N$ \= Total number of documents.
- $DF(t)$ \= Number of documents containing term $t$\.

Example\:

Suppose there are 100 documents.

The word `the` occurs in 95 documents\:

$$
IDF(the)=\log\left(\frac{100}{95}\right)
$$

$$
IDF(the)\approx 0.0513
$$

The word `transformer` occurs in 5 documents\:

$$
IDF(transformer)=\log\left(\frac{100}{5}\right)
$$

$$
IDF(transformer)\approx 2.996
$$

Therefore, `transformer` receives a higher IDF because it is less common.

### C. TF-IDF calculation

The basic formula\:

$$
TFIDF(t,d)=TF(t,d)\times IDF(t)
$$

Using our example\:

Suppose\:

$$
TF(NLP,d)=0.286
$$

And\:

$$
IDF(NLP)=1.5
$$

Then\:

$$
TFIDF(NLP,d)=0.286\times1.5
$$

$$
=0.429
$$

A higher TF-IDF score generally indicates that the term is more characteristic of that document.

Note: Actual libraries may use smoothed IDF, sublinear TF scaling and vector normalization. Therefore, their numerical values can differ from this simplified formula.

### Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "I love machine learning",
    "I love natural language processing",
    "Machine learning is powerful",
    "NLP is interesting"
]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
print(X.toarray())
```

### Applications of TF-IDF

- Search engines.
- Document similarity.
- Text classification.
- Information retrieval.
- Keyword extraction.
- News categorization.

### Limitations

- Does not understand semantic meaning.
- Does not understand context.
- Similar words may have completely different vectors.
- Word order is ignored unless N-grams are included.

## 6.5 Comparing BoW and TF-IDF

| Feature | Bag of Words | TF-IDF |
|--------|--------|--------|
| Representation | Word counts | Weighted word scores |
| Word frequency | Direct count | Normalized/weighted frequency |
| Common words | Can receive high counts | Generally receive lower IDF |
| Semantic meaning | No | No |
| Word order | No, unless N-grams | No, unless N-grams |
| Typical use | Classification | Classification and retrieval |

---

# 7. Word Embeddings

Word embeddings are dense numerical representations of words in a continuous vector space.

Unlike one-hot encoding, embeddings can capture semantic and syntactic relationships between words.

**Main idea\:** Words that occur in similar contexts tend to have similar vector representations.

Example\:

- King
- Queen
- Prince
- Princess

These words may have similar embedding representations because they occur in related contexts.

## 7.1 Why do we need word embeddings?

Consider these representations\:

One-hot encoding\:

```text
king  = [1, 0, 0, 0]
queen = [0, 1, 0, 0]
man   = [0, 0, 1, 0]
woman = [0, 0, 0, 1]
```

The computer cannot understand that king and queen are related.

With word embeddings, we might have\:

```text
king  = [0.8, 0.6, 0.2]
queen = [0.7, 0.7, 0.3]
man   = [0.9, 0.2, 0.1]
woman = [0.8, 0.3, 0.2]
```

These numbers are illustrative, not actual trained embeddings.

The vectors are learned from data.

## 7.2 Mathematical Representation

A word embedding is a vector\:

$$
E(w)\in\mathbb{R}^{d}
$$

Where\:

- $w$ \= Word.
- $d$ \= Embedding dimension.
- $E(w)$ \= Numerical vector representing the word.

For example\:

$$
E(king)=[0.2,0.5,0.8,0.1]
$$

Here, the embedding dimension is 4.

In practical models, dimensions may be 50, 100, 300, 768 or larger.

## 7.3 Cosine Similarity

Cosine similarity measures how similar two vectors are based on their angle.

Formula\:

$$
Cosine(A,B)=
\frac{A\cdot B}{||A||||B||}
$$

Where\:

- $A\cdot B$ \= Dot product.
- $||A||$ \= Magnitude of vector A.
- $||B||$ \= Magnitude of vector B.

Interpretation\:

| Value | Meaning |
|--------|--------|
| \+1 | Same direction |
| 0 | Orthogonal |
| \-1 | Opposite direction |

Example\:

```python
from sklearn.metrics.pairwise import cosine_similarity

import numpy as np

king = np.array([[0.8, 0.6]])
queen = np.array([[0.7, 0.7]])

similarity = cosine_similarity(king, queen)

print(similarity)
```

## 7.4 Word2Vec

Word2Vec is a neural-network-based technique developed to learn word embeddings from text.

It has two main architectures\:

1. Continuous Bag of Words (CBOW).
2. Skip-gram.
![](./images/word2vec_architectur.jpg)

### A. CBOW (Continuous Bag of Words)

CBOW predicts a target word using its surrounding context words.

Example\:

```text
I love ______ learning
```

The model tries to predict\:

```text
machine
```

Input\:

```text
I, love, learning
```

Target\:

```text
machine
```

Architecture\:

1. Context words are converted into word representations.
2. Their representations are combined, commonly averaged or summed.
3. A neural network processes the combined representation.
4. A softmax layer predicts the target word.

Mathematically, let context words be\:

$$
C=\{w_{t-k},\ldots,w_{t-1},w_{t+1},\ldots,w_{t+k}\}
$$

Their embedding vectors are combined\:

$$
h=\frac{1}{|C|}\sum_{w\in C}E(w)
$$

Prediction\:

$$
P(w_t|C)=Softmax(W_oh+b_o)
$$

The training objective is to maximize the probability of the correct target word.

**CBOW learns to predict a missing word from its context.**

### B. Skip-gram

Skip-gram does the opposite.

It predicts surrounding context words using a target word.

Example\:

```text
Target: machine
```

The model predicts\:

```text
love, learning
```

Mathematically\:

$$
P(w_{context}|w_t)
$$

The objective is\:

$$
J=-\sum_t\sum_{-k\leq j\leq k,j\neq0}
\log P(w_{t+j}|w_t)
$$

Where\:

- $w_t$ \= Center word.
- $w_{t+j}$ \= Context word.
- $k$ \= Context window size.

### CBOW vs Skip-gram

| CBOW | Skip-gram |
|--------|--------|
| Predicts center word | Predicts surrounding words |
| Context → Target | Target → Context |
| Generally faster | Generally slower |
| Often effective for frequent words | Often useful for rare words |
| Combines context representations | Uses center word representation |

## 7.5 Word2Vec Output Layer and Softmax

Suppose the vocabulary contains $V$ words.

The network generates a score for each possible output word.

Softmax converts these scores into probabilities\:

$$
P(w_i|context)=
\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}
$$

Where\:

- $z_i$ \= Score for word $i$\.
- $V$ \= Vocabulary size.

The correct target word should receive a high probability.

The loss is categorical cross-entropy\:

$$
L=-\sum_{i=1}^{V}y_i\log(\hat y_i)
$$

Here, $y_i$ is the one-hot target and $\hat y_i$ is the predicted probability.

Training adjusts the embedding weights to reduce this loss.

## 7.6 Negative Sampling

Computing probabilities across a very large vocabulary can be expensive.

Negative sampling makes Word2Vec training more efficient.

Instead of predicting every possible word\:

- One actual context word is treated as a positive example.
- A small number of randomly sampled words are treated as negative examples.

The model learns to\:

- Increase the similarity between real word-context pairs.
- Decrease the similarity between randomly selected negative pairs.

The negative sampling objective is\:

$$
L=-\log\sigma(v_c^Tv_w)
-\sum_{i=1}^{K}\log\sigma(-v_{n_i}^Tv_w)
$$

Where\:

- $v_w$ \= Center-word vector.
- $v_c$ \= True context vector.
- $v_{n_i}$ \= Negative sample.
- $K$ \= Number of negative samples.
- $\sigma$ \= Sigmoid function.

## 7.7 GloVe

GloVe stands for Global Vectors for Word Representation.

It learns embeddings by using global word co-occurrence statistics.

Word2Vec primarily uses local context prediction objectives, while GloVe uses a global co-occurrence matrix.

The GloVe objective is based on\:

$$
J=\sum_{i,j}f(X_{ij})
(w_i^T\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2
$$

Where\:

- $X_{ij}$ \= Number of times word $j$ appears in the context of word $i$\.
- $w_i$ \= Word vector.
- $\tilde w_j$ \= Context vector.
- $f(X_{ij})$ \= Weighting function.

GloVe attempts to make vector relationships reflect the logarithm of word co-occurrence counts.

## 7.8 FastText

FastText extends Word2Vec by representing words through character n-grams.

Example\:

```text
playing
```

Possible character n-grams\:

```text
pla, lay, ayi, yin, ing
```

The word representation is constructed from its character n-gram representations.

Advantages\:

- Handles rare words.
- Can generate representations for unseen words using known subword units.
- Particularly useful for morphologically rich languages.

## 7.9 Word Embedding Comparison

| Method | Learning principle |
|--------|--------|
| One-hot | Unique binary representation |
| Word2Vec | Predict words using context |
| GloVe | Global co-occurrence statistics |
| FastText | Character subword information |
| Contextual embeddings | Meaning depends on sentence context |

### Important limitation of traditional embeddings

Word2Vec, GloVe and FastText generally assign a fixed vector to a word.

Consider\:

- He deposited money in the bank.
- He sat on the river bank.

Traditional Word2Vec may assign the same base embedding to `bank` in both sentences.

Modern contextual models solve this limitation by generating representations based on surrounding words.

---

# 8. Linguistic Processing: POS Tagging and NER

## 8.1 Part-of-Speech (POS) Tagging

POS tagging is the process of assigning grammatical categories to words based on their function in a sentence.

Common POS categories\:

| Tag | Meaning | Example |
|--------|--------|--------|
| NN | Noun | Book |
| NNS | Plural noun | Books |
| NNP | Proper noun | Suman |
| VB | Base verb | Eat |
| VBD | Past tense verb | Ate |
| VBG | Gerund/present participle | Eating |
| JJ | Adjective | Beautiful |
| RB | Adverb | Quickly |
| PRP | Personal pronoun | He |
| IN | Preposition | In |
| DT | Determiner | The |

Example\:

```text
Suman studies machine learning.
```

POS output\:

```text
Suman       → Proper noun
studies     → Verb
machine     → Noun
learning    → Noun
```

### Why is POS tagging important?

- Syntactic analysis.
- Lemmatization.
- Named Entity Recognition.
- Information extraction.
- Machine translation.
- Question answering.

### Python implementation using NLTK

```python
import nltk

from nltk.tokenize import word_tokenize

nltk.download("punkt_tab")
nltk.download("averaged_perceptron_tagger_eng")

text = "Suman studies natural language processing"

tokens = word_tokenize(text)

pos_tags = nltk.pos_tag(tokens)

print(pos_tags)
```

Possible output\:

```text
[
 ('Suman', 'NNP'),
 ('studies', 'NNS'),
 ('natural', 'JJ'),
 ('language', 'NN'),
 ('processing', 'NN')
]
```

The exact tags depend on the tagger and sentence context.

## 8.2 Named Entity Recognition (NER)

NER identifies important named entities in text and classifies them into predefined categories.

Example\:

```text
Suman works at Google in Kathmandu.
```

NER output\:

| Entity | Category |
|--------|--------|
| Suman | PERSON |
| Google | ORGANIZATION |
| Kathmandu | LOCATION |

Common entity types\:

- PERSON
- ORGANIZATION
- LOCATION
- DATE
- TIME
- MONEY
- PERCENT
- PRODUCT
- EVENT

### Python implementation using spaCy

Install\:

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

Code\:

```python
import spacy

nlp = spacy.load("en_core_web_sm")

text = """
Suman works at Google in Kathmandu.
He joined the company in 2025.
"""

doc = nlp(text)

for ent in doc.ents:
    print(ent.text, ent.label_)
```

Possible output\:

```text
Suman PERSON
Google ORG
Kathmandu GPE
2025 DATE
```

## 8.3 NER vs POS Tagging

| POS tagging | NER |
|--------|--------|
| Identifies grammatical category | Identifies named entities |
| Works at word level | Identifies entity spans |
| Example: Noun, Verb | Example: Person, Location |
| Focuses on grammar | Focuses on entity identification |

## 8.4 Dependency Parsing

Dependency parsing identifies grammatical relationships between words.

Example\:

```text
The boy eats an apple.
```

Relationships\:

- eats → root.
- boy → subject of eats.
- apple → object of eats.
- The → determiner of boy.
- an → determiner of apple.
![](./images/dependency_parsing.jpg)

Example with spaCy\:

```python
import spacy

nlp = spacy.load("en_core_web_sm")

doc = nlp("The boy eats an apple.")

for token in doc:
    print(
        token.text,
        token.dep_,
        token.head.text
    )
```

Possible output\:

```text
The det boy
boy nsubj eats
eats ROOT eats
an det apple
apple dobj eats
. punct eats
```

Dependency labels vary between parsing conventions and spaCy model versions.

---

# 9. Grammar and Context-Free Grammar (CFG)

Grammar defines the rules governing how words and phrases combine to form valid sentences.

In NLP, grammar helps machines analyze sentence structure.

## 9.1 What is CFG?

A Context-Free Grammar (CFG) is a formal grammar in which each production rule has a single non-terminal symbol on the left side.

A CFG is defined by\:

$$
G=(V,\Sigma,R,S)
$$

Where\:

- $V$ \= Set of non-terminal symbols.
- $\Sigma$ \= Set of terminal symbols.
- $R$ \= Production rules.
- $S$ \= Start symbol.

### Components

**1\. Terminals**

Actual words or symbols.

Examples\:

```text
boy, eats, apple
```

**2\. Non-terminals**

Grammatical categories.

Examples\:

```text
S, NP, VP, N, V
```

**3\. Production rules**

Rules describing how grammatical structures are formed.

Example\:

$$
S\rightarrow NP\ VP
$$

$$
NP\rightarrow Det\ N
$$

$$
VP\rightarrow V\ NP
$$

$$
Det\rightarrow The
$$

$$
N\rightarrow boy\ |\ apple
$$

$$
V\rightarrow eats
$$

## 9.2 CFG Derivation

Consider\:

> The boy eats an apple.

Grammar\:

$$
S\rightarrow NP\ VP
$$

$$
NP\rightarrow Det\ N
$$

$$
VP\rightarrow V\ NP
$$

$$
Det\rightarrow The\ |\ an
$$

$$
N\rightarrow boy\ |\ apple
$$

$$
V\rightarrow eats
$$

Derivation\:

$$
S
$$

$$
\Downarrow
$$

$$
NP\ VP
$$

$$
\Downarrow
$$

$$
Det\ N\ V\ NP
$$

$$
\Downarrow
$$

$$
The\ boy\ eats\ an\ apple
$$

This demonstrates how a sentence is generated using grammar rules.

## 9.3 Parse Tree
![](./images/parse_tree.jpg)

A parse tree represents the hierarchical structure of a sentence.

Structure\:

```text
             S
           /   \
         NP     VP
        / \    /  \
      Det  N  V    NP
      The boy eats / \
                 Det  N
                 an  apple
```

It shows that\:

- Sentence consists of NP and VP.
- NP consists of determiner and noun.
- VP consists of verb and noun phrase.

## 9.4 Constituency Parsing

Constituency parsing divides a sentence into nested phrases.

Common phrase types\:

| Phrase | Meaning |
|--------|--------|
| NP | Noun Phrase |
| VP | Verb Phrase |
| PP | Prepositional Phrase |
| ADJP | Adjective Phrase |
| ADVP | Adverb Phrase |

Example\:

```text
The intelligent student studies NLP.
```

Possible structure\:

```text
S
├── NP
│   ├── Det: The
│   ├── Adj: intelligent
│   └── Noun: student
└── VP
    ├── Verb: studies
    └── NP: NLP
```

## 9.5 Ambiguity in CFG

A sentence may have multiple valid parse trees.

Example\:

> I saw the man with a telescope.

Interpretation 1\:

I used a telescope to see the man.

Interpretation 2\:

I saw a man who had a telescope.

This is called structural ambiguity or syntactic ambiguity.

Other types\:

- Lexical ambiguity: A word has multiple meanings.
- Attachment ambiguity: A phrase can attach to different parts of a sentence.
- Scope ambiguity: The scope of quantifiers or modifiers is unclear.

## 9.6 Python CFG implementation using NLTK

```python
import nltk

grammar = nltk.CFG.fromstring("""
S -> NP VP

NP -> Det N
NP -> N

VP -> V NP

Det -> 'the' | 'an'
N -> 'boy' | 'apple'
V -> 'eats'
""")

parser = nltk.ChartParser(grammar)

sentence = "the boy eats an apple".split()

for tree in parser.parse(sentence):
    print(tree)
    tree.pretty_print()
```

This generates a parse tree if the sentence matches the grammar.

### Limitations of CFG

1. Requires grammar rules to be defined.
2. Ambiguous sentences may generate multiple parse trees.
3. Real-world language has complex exceptions.
4. Large-scale grammar development is difficult.
5. Context and meaning are not fully captured.

---

# 10. Text Mining in NLP

Text mining is the process of extracting useful information, patterns, relationships and knowledge from large amounts of unstructured textual data.

It combines NLP, machine learning, statistics and data mining.

**Example\:**

Suppose an e-commerce company has 100,000 customer reviews.

Text mining can help answer\:

- What are customers saying about products?
- Which products receive negative feedback?
- What are the most common complaints?
- Which topics are discussed most frequently?
- How has customer satisfaction changed over time?

## 10.1 Text Mining Process
**Step 1: Data collection**

Collect textual data from\:

- Websites.
- Social media.
- Customer reviews.
- Emails.
- Documents.
- News articles.

**Step 2: Text preprocessing**

- Cleaning.
- Tokenization.
- Stop-word removal.
- Stemming.
- Lemmatization.

**Step 3: Text transformation**

Convert text into numerical representations.

- BoW.
- TF-IDF.
- Word embeddings.

**Step 4: Data mining**

Apply algorithms to discover patterns.

- Classification.
- Clustering.
- Association analysis.
- Topic modeling.

**Step 5: Interpretation**

Convert model output into meaningful insights.

## 10.2 Major Text Mining Techniques

| Technique | Purpose |
|--------|--------|
| Text classification | Assign categories to documents |
| Text clustering | Group similar documents |
| Sentiment analysis | Identify opinions and emotions |
| Topic modeling | Discover hidden topics |
| Information extraction | Extract entities and relations |
| Keyword extraction | Identify important terms |
| Text summarization | Produce shorter representations |

## 10.3 Text Classification

Text classification assigns predefined categories to textual data.

Examples\:

- Spam / Not Spam.
- Positive / Negative.
- Sports / Politics / Technology.
- Complaint / Feedback / Inquiry.

It is a supervised learning task.

Training data contains text samples and their corresponding labels.

Example\:

| Text | Label |
|--------|--------|
| I love this product | Positive |
| Very disappointing | Negative |
| Excellent experience | Positive |
| Worst purchase ever | Negative |

The model learns a mapping\:

$$
f:X\rightarrow Y
$$

Where\:

- $X$ \= Text features.
- $Y$ \= Class labels.

## 10.4 Sentiment Analysis

Sentiment analysis determines the emotional polarity or opinion expressed in text.

Common categories\:

- Positive.
- Negative.
- Neutral.

Example\:

```text
"The laptop is amazing."
→ Positive

"The laptop is very slow."
→ Negative

"The laptop has 16GB RAM."
→ Neutral
```

### Types of sentiment analysis

**1\. Document-level sentiment analysis**

Classifies the sentiment of an entire document.

**2\. Sentence-level sentiment analysis**

Determines sentiment for each sentence.

**3\. Aspect-based sentiment analysis**

Identifies sentiment toward specific aspects of a product.

Example\:

> The camera is excellent, but the battery is terrible.

Output\:

| Aspect | Sentiment |
|--------|--------|
| Camera | Positive |
| Battery | Negative |

**4\. Emotion detection**

Identifies emotions such as\:

- Happiness.
- Sadness.
- Anger.
- Fear.
- Surprise.

### Simple rule-based sentiment analysis

```python
from textblob import TextBlob

sentences = [
    "I love this product",
    "This is a terrible experience",
    "The product is available today"
]

for sentence in sentences:

    result = TextBlob(sentence).sentiment

    print(
        sentence,
        result.polarity,
        result.subjectivity
    )
```

Polarity generally ranges from -1 to +1.

| Polarity | Interpretation |
|--------|--------|
| \-1 | Strongly negative |
| 0 | Neutral |
| \+1 | Strongly positive |

Subjectivity ranges from 0 to 1\:

- 0 = More objective.
- 1 = More subjective.

TextBlob uses a simple lexicon-based approach, so it may fail on sarcasm, complex context and domain-specific language.

## 10.5 Text Clustering

Clustering groups similar documents without requiring predefined labels.

It is an unsupervised learning task.

Example\:

Suppose we have 1,000 news articles.

A clustering algorithm might group them into\:

- Sports.
- Technology.
- Politics.
- Business.

The model discovers groups based on feature similarity.

### K-Means clustering for text

K-Means attempts to divide data into $K$ clusters.

Its objective is\:

$$
J=\sum_{i=1}^{K}
\sum_{x\in C_i}
||x-\mu_i||^2
$$

Where\:

- $K$ \= Number of clusters.
- $C_i$ \= Cluster $i$\.
- $\mu_i$ \= Cluster centroid.
- $x$ \= Data point.

Algorithm\:

1. Select $K$ initial centroids.
2. Assign each document to the nearest centroid.
3. Recalculate centroid positions.
4. Repeat until assignments stabilize or a stopping criterion is met.

### Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

documents = [
    "Football is a popular sport",
    "The team won the match",
    "Python is a programming language",
    "Machine learning uses algorithms",
    "The player scored a goal",
    "Deep learning uses neural networks"
]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(documents)

model = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

clusters = model.fit_predict(X)

for doc, cluster in zip(documents, clusters):
    print(cluster, doc)
```

The numerical cluster IDs do not inherently mean sports or technology; you interpret them by inspecting their contents.

## 10.6 Topic Modeling

Topic modeling discovers hidden themes or topics in a collection of documents.

Unlike supervised classification, topic modeling does not require predefined document labels.

Example\:

A collection of news articles may contain hidden topics such as\:

- Politics.
- Sports.
- Technology.
- Economy.

### Latent Dirichlet Allocation (LDA)

LDA is a probabilistic generative topic model.

Its basic assumption\:

- Each document contains a mixture of topics.
- Each topic contains a probability distribution over words.

Example\:

Document\:

```text
The player scored a goal in the football match.
```

Possible topic distribution\:

| Topic | Probability |
|--------|--------|
| Sports | 0.90 |
| Politics | 0.05 |
| Technology | 0.05 |

A topic may have the following word distribution\:

| Word | Probability |
|--------|--------|
| Football | 0.30 |
| Player | 0.25 |
| Match | 0.20 |
| Goal | 0.15 |
| Team | 0.10 |

### Mathematical foundation

LDA assumes that\:

$$
\theta_d\sim Dirichlet(\alpha)
$$

Where\:

- $\theta_d$ \= Topic distribution for document $d$\.
- $\alpha$ \= Dirichlet prior parameter.

For each word in a document\:

1\. Select a topic\:

$$
z_{dn}\sim Multinomial(\theta_d)
$$

2\. Select a word from the selected topic\:

$$
w_{dn}\sim Multinomial(\phi_{z_{dn}})
$$

Where\:

- $z_{dn}$ \= Topic assigned to word position $n$\.
- $\phi_k$ \= Word distribution of topic $k$\.
- $w_{dn}$ \= Observed word.

LDA estimates the hidden topic assignments and distributions from observed documents.

### Python implementation

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

documents = [
    "Football players scored goals in the match",
    "The team won the football championship",
    "Python is used for machine learning",
    "Deep learning uses neural networks",
    "Technology companies develop software",
    "The player scored another goal"
]

vectorizer = CountVectorizer(
    stop_words="english"
)

X = vectorizer.fit_transform(documents)

lda = LatentDirichletAllocation(
    n_components=2,
    random_state=42
)

lda.fit(X)

words = vectorizer.get_feature_names_out()

for topic_idx, topic in enumerate(lda.components_):

    top_words = [
        words[i]
        for i in topic.argsort()[-5:][::-1]
    ]

    print(f"Topic {topic_idx}: {top_words}")
```

The topics are discovered statistically and may require human interpretation.

## 10.7 Text Mining vs NLP

| NLP | Text Mining |
|--------|--------|
| Focuses on language processing and understanding | Focuses on discovering knowledge from text |
| Includes grammar, syntax and semantics | Includes classification, clustering and topic discovery |
| Can process individual sentences | Often works with large document collections |
| Includes language generation | Primarily extracts patterns and information |

They overlap considerably. NLP often supplies the preprocessing and linguistic techniques used in text mining.

---

# 11. Statistical NLP and Language Models

A language model estimates the probability of a sequence of words.

It helps computers determine which word sequences are more likely in a language.

Example\:

```text
I am going to the ______
```

Possible predictions\:

- Market.
- School.
- Office.
- Moon.

A language model assigns probabilities to possible continuations.

## 11.1 Language Model

For a sequence of words\:

$$
W=(w_1,w_2,\ldots,w_n)
$$

The objective is to calculate\:

$$
P(w_1,w_2,\ldots,w_n)
$$

Using the chain rule of probability\:

$$
P(W)=
P(w_1)P(w_2|w_1)
P(w_3|w_1,w_2)\cdots
P(w_n|w_1,\ldots,w_{n-1})
$$

Or\:

$$
P(W)=\prod_{i=1}^{n}
P(w_i|w_1,\ldots,w_{i-1})
$$

This equation is the mathematical foundation of autoregressive language modeling.

## 11.2 Unigram Language Model

A unigram model assumes each word is independent of the other words.

$$
P(w_1,w_2,\ldots,w_n)
\approx
\prod_{i=1}^{n}P(w_i)
$$

Example\:

```text
I love NLP
```

The probability is\:

$$
P(I)P(love)P(NLP)
$$

It ignores word relationships.

## 11.3 Bigram Language Model

A bigram model predicts a word using the immediately preceding word.

$$
P(W)\approx
P(w_1)\prod_{i=2}^{n}P(w_i|w_{i-1})
$$

Example\:

```text
I love NLP
```

Probability\:

$$
P(I)\times P(love|I)\times P(NLP|love)
$$

The conditional probability can be estimated using frequency counts\:

$$
P(w_i|w_{i-1})=
\frac{Count(w_{i-1},w_i)}
{Count(w_{i-1})}
$$

## 11.4 Trigram Language Model

A trigram model predicts the next word based on the previous two words.

$$
P(w_i|w_1,\ldots,w_{i-1})
\approx P(w_i|w_{i-2},w_{i-1})
$$

Example\:

```text
I love natural language processing
```

To predict `language`, it uses\:

```text
P(language | love natural)
```

### Comparison

| Model | Context used |
|--------|--------|
| Unigram | No preceding word |
| Bigram | Previous one word |
| Trigram | Previous two words |
| N-gram | Previous N-1 words |

## 11.5 Maximum Likelihood Estimation (MLE)

MLE estimates probabilities from observed frequencies.

For a bigram\:

$$
P(w_i|w_{i-1})=
\frac{Count(w_{i-1},w_i)}
{Count(w_{i-1})}
$$

Suppose the training data contains\:

```text
I love NLP
I love AI
I like NLP
```

Count of `I`\:

$$
Count(I)=3
$$

Count of bigram `I love`\:

$$
Count(I,love)=2
$$

Therefore\:

$$
P(love|I)=\frac{2}{3}
$$

Similarly\:

$$
P(like|I)=\frac{1}{3}
$$

The model can use these probabilities to predict the next word.

## 11.6 The Zero Probability Problem

Suppose a bigram never appears in the training corpus.

Then\:

$$
Count(w_{i-1},w_i)=0
$$

Therefore\:

$$
P(w_i|w_{i-1})=0
$$

A single zero probability makes the entire sequence probability zero.

This is called the zero-frequency problem.

## 11.7 Laplace Smoothing

Laplace smoothing solves this by adding one to every possible count.

$$
P(w_i|w_{i-1})=
\frac{Count(w_{i-1},w_i)+1}
{Count(w_{i-1})+V}
$$

Where\:

\- $V$ \= Vocabulary size.

Instead of allowing unseen events to have zero probability, smoothing assigns them a small nonzero probability.

Other smoothing techniques include\:

- Add-k smoothing.
- Good-Turing smoothing.
- Kneser-Ney smoothing.

## 11.8 Perplexity

Perplexity measures how well a language model predicts a sequence of words.

A lower perplexity generally means the model assigns higher probability to the observed sequence.

Formula\:

$$
PP(W)=P(w_1,w_2,\ldots,w_N)^{-\frac{1}{N}}
$$

Equivalent expression\:

$$
PP(W)=
\exp\left(
-\frac{1}{N}
\sum_{i=1}^{N}\log P(w_i|context_i)
\right)
$$

Interpretation\:

- Low perplexity: Model predicts the actual text relatively well.
- High perplexity: Model is uncertain about the text.

Perplexity is only meaningfully comparable when models are evaluated on compatible tokenization and datasets.

---

# 12. Traditional Machine Learning Algorithms in NLP

Traditional machine-learning algorithms are still widely used for text classification and other NLP tasks.

The general workflow\:

```text
Text
  ↓
Preprocessing
  ↓
TF-IDF / BoW
  ↓
Machine Learning Algorithm
  ↓
Prediction
```

## 12.1 Naive Bayes

Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem.

It is widely used in\:

- Spam detection.
- Sentiment analysis.
- Document classification.
- News categorization.

### Bayes' theorem

$$
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
$$

In classification\:

$$
P(Class|Text)=
\frac{P(Text|Class)P(Class)}
{P(Text)}
$$

Where\:

- $P(Class|Text)$ \= Probability of a class given text.
- $P(Text|Class)$ \= Probability of observing the text under a class.
- $P(Class)$ \= Prior probability.
- $P(Text)$ \= Evidence.

### Example: Spam classification

Suppose\:

```text
Text: "Win money now"
```

The model estimates\:

$$
P(Spam|Text)
$$

And\:

$$
P(NotSpam|Text)
$$

The class with the higher posterior probability is selected.

### Why is it called Naive?

It makes the assumption that features are conditionally independent given the class.

For text\:

$$
P(w_1,w_2,\ldots,w_n|C)
\approx
\prod_{i=1}^{n}P(w_i|C)
$$

This assumption is not generally true in natural language, but it often works surprisingly well.

### Multinomial Naive Bayes

Multinomial Naive Bayes is commonly used with word counts and frequency-based text features.

Its score is based on\:

$$
P(C|d)\propto P(C)
\prod_{i=1}^{V}P(w_i|C)^{x_i}
$$

Where\:

- $C$ \= Class.
- $x_i$ \= Count of word $i$ in document.
- $V$ \= Vocabulary size.

Logarithms are commonly used to avoid numerical underflow\:

$$
\log P(C|d)
\propto
\log P(C)+
\sum_i x_i\log P(w_i|C)
$$

### Python implementation

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.pipeline import make_pipeline

texts = [
    "Win money now",
    "Claim your free prize",
    "Meeting scheduled tomorrow",
    "Let's discuss the project",
    "You won a free gift",
    "Please attend the meeting"
]

labels = [
    "spam",
    "spam",
    "normal",
    "normal",
    "spam",
    "normal"
]

model = make_pipeline(
    CountVectorizer(),
    MultinomialNB()
)

model.fit(texts, labels)

prediction = model.predict([
    "Win a free gift"
])

print(prediction)
```

## 12.2 Logistic Regression

Logistic Regression is a supervised classification algorithm.

Despite its name, it is primarily used for classification.

It estimates the probability that a text belongs to a particular class.

### Mathematical foundation

First, calculate a linear combination\:

$$
z=w^Tx+b
$$

Then apply the sigmoid function\:

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The result is a probability between 0 and 1.

$$
P(y=1|x)=\sigma(w^Tx+b)
$$

Classification\:

$$
\hat y=
\begin{cases}
1 & P\geq0.5\\
0 & P<0.5
\end{cases}
$$

The threshold can be adjusted depending on the task.

### Loss function

Binary cross-entropy\:

$$
L=-[y\log(\hat y)+(1-y)\log(1-\hat y)]
$$

The model learns weights that minimize this loss.

### Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import make_pipeline

texts = [
    "This movie is amazing",
    "I love this film",
    "Excellent acting",
    "This movie is terrible",
    "I hate this film",
    "Very disappointing"
]

labels = [
    "positive",
    "positive",
    "positive",
    "negative",
    "negative",
    "negative"
]

model = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression()
)

model.fit(texts, labels)

print(
    model.predict(["This movie is excellent"])
)
```

## 12.3 Support Vector Machine (SVM)

SVM is a supervised learning algorithm that attempts to find an optimal decision boundary separating classes.

In text classification, SVM is particularly effective with high-dimensional sparse TF-IDF features.

### Mathematical concept

A hyperplane is\:

$$
w^Tx+b=0
$$

The model attempts to maximize the margin between the hyperplane and the nearest training examples.

The optimization objective for a linear soft-margin SVM is\:

$$
\min_{w,b,\xi}
\frac{1}{2}||w||^2+C\sum_i\xi_i
$$

Subject to\:

$$
y_i(w^Tx_i+b)\geq1-\xi_i
$$

$$
\xi_i\geq0
$$

Where\:

- $w$ \= Weight vector.
- $b$ \= Bias.
- $\xi_i$ \= Slack variables.
- $C$ \= Regularization parameter.

### Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from sklearn.pipeline import make_pipeline

texts = [
    "I love this movie",
    "Amazing experience",
    "This is wonderful",
    "I hate this movie",
    "Very bad experience",
    "This is terrible"
]

labels = [
    "positive",
    "positive",
    "positive",
    "negative",
    "negative",
    "negative"
]

model = make_pipeline(
    TfidfVectorizer(),
    LinearSVC()
)

model.fit(texts, labels)

print(model.predict(["Amazing movie"]))
```

## 12.4 Comparison of Traditional NLP Algorithms

| Algorithm | Principle | Typical NLP use |
|--------|--------|--------|
| Naive Bayes | Bayes' theorem | Spam detection |
| Logistic Regression | Probability-based classification | Sentiment |
| SVM | Maximum-margin classification | Document classification |
| KNN | Similarity-based classification | Document categorization |
| K-Means | Unsupervised clustering | Document grouping |
| Decision Tree | Rule-based splitting | Classification |
| Random Forest | Ensemble of decision trees | Text classification |

---

# 13. Sequence Labeling and Hidden Markov Models (HMM)

Some NLP tasks require predicting a label for each word rather than assigning one label to an entire sentence.

Examples\:

- POS tagging.
- Named Entity Recognition.
- Chunking.

This is called sequence labeling.

Consider\:

```text
Suman studies NLP
```

Possible POS sequence\:

```text
Suman    → Noun
studies  → Verb
NLP      → Noun
```

The labels are not completely independent. The label of a word often depends on surrounding labels.

Hidden Markov Models are one traditional method for modeling these dependencies.

## 13.1 What is HMM?

A Hidden Markov Model is a probabilistic model in which\:

- The actual states are hidden.
- The observations are visible.
- The hidden states generate observations according to probability distributions.

In POS tagging\:

- Hidden states = POS tags.
- Observations = Words.

Example\:

```text
Words:   The      boy       eats
Tags:    DET      NOUN      VERB
```

The words are observed, but their grammatical tags are the hidden states to infer.

## 13.2 Components of HMM

An HMM has three main probability components.

**1\. Initial probability**

Probability of starting in a particular state.

$$
P(q_1)
$$

Example\:

$$
P(POS=NOUN)
$$

**2\. Transition probability**

Probability of moving from one hidden state to another.

$$
P(q_t|q_{t-1})
$$

Example\:

$$
P(VERB|NOUN)
$$

**3\. Emission probability**

Probability of observing a word given a hidden state.

$$
P(w_t|q_t)
$$

Example\:

$$
P("eats"|VERB)
$$

## 13.3 HMM Joint Probability

For a state sequence $Q$ and observation sequence $W$\:

$$
P(W,Q)=
P(q_1)
\prod_{t=2}^{T}P(q_t|q_{t-1})
\prod_{t=1}^{T}P(w_t|q_t)
$$

The objective in POS tagging is to find the most probable tag sequence\:

$$
Q^*=\arg\max_Q P(Q|W)
$$

## 13.4 Viterbi Algorithm

The Viterbi algorithm finds the most probable sequence of hidden states.

Instead of evaluating every possible tag sequence, it uses dynamic programming.

The recurrence\:

$$
\delta_t(j)=
\max_i[
\delta_{t-1}(i)a_{ij}
]b_j(w_t)
$$

Where\:

- $\delta_t(j)$ \= Best probability of a path ending in state $j$ at time $t$\.
- $a_{ij}$ \= Transition probability from state $i$ to $j$\.
- $b_j(w_t)$ \= Emission probability of word $w_t$ in state $j$\.

The algorithm\:

1. Initialize state probabilities.
2. Calculate transition and emission probabilities.
3. Select the best previous state for each current state.
4. Store backpointers.
5. Backtrack to recover the optimal sequence.

## 13.5 HMM Applications

- POS tagging.
- Speech recognition.
- Named Entity Recognition.
- Biological sequence modeling.
- Sequence prediction.

## 13.6 Limitations

- Makes a limited Markov assumption.
- Depends heavily on transition and emission probabilities.
- Unknown words are challenging.
- Does not naturally model long-range dependencies.
- Modern neural sequence models often achieve better performance.

---

# 14. Neural Networks in NLP

Traditional NLP approaches such as BoW and TF-IDF represent text using fixed numerical features.

However, they have limitations in capturing complex relationships.

Neural networks learn representations and patterns directly from data.

## 14.1 Basic Neural Network Structure
A neural network generally contains\:

1. Input layer.
2. Hidden layers.
3. Output layer.

Each neuron performs a mathematical operation.

$$
z=Wx+b
$$

Then an activation function is applied\:

$$
a=f(z)
$$

Where\:

- $x$ \= Input.
- $W$ \= Weights.
- $b$ \= Bias.
- $f$ \= Activation function.
- $a$ \= Output activation.

Common activation functions\:

**ReLU**

$$
f(x)=\max(0,x)
$$

**Sigmoid**

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

**Tanh**

$$
tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
$$

**Softmax**

$$
P(y_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

## 14.2 Embedding Layer

Neural NLP models commonly use an embedding layer to convert token IDs into dense vectors.

Suppose\:

```text
Vocabulary size = 10,000
Embedding dimension = 100
```

The embedding matrix is\:

$$
E\in\mathbb{R}^{10000\times100}
$$

Every vocabulary token has a trainable vector.

If the input token ID is 15\:

$$
Embedding(15)=E[15]
$$

The output is a 100-dimensional vector.

### Keras example

```python
import tensorflow as tf

from tensorflow.keras.layers import Embedding

embedding = Embedding(
    input_dim=10000,
    output_dim=100,
    input_length=20
)

token_ids = tf.constant([
    [12, 45, 78, 0, 0]
])

output = embedding(token_ids)

print(output.shape)
```

Expected shape\:

```text
(1, 5, 100)
```

Explanation\:

- 1 = Batch size.
- 5 = Number of input tokens.
- 100 = Embedding dimension.

The embedding weights are learned during model training unless pretrained and frozen.

---

# 15. Recurrent Neural Networks (RNN)
![](./images/rnn_art.jpg)

(Important deep learning topic)

RNNs are neural networks designed to process sequential data.

Traditional feedforward networks process inputs without maintaining an internal sequence state.

However, text is sequential.

Example\:

```text
I love natural language processing.
```

The meaning of a word may depend on previously encountered words.

RNNs address this by maintaining a hidden state that carries information from earlier time steps.

## 15.1 RNN Architecture
At each time step, an RNN receives\:

- Current input $x_t$\.
- Previous hidden state $h_{t-1}$\.

It calculates a new hidden state\:

$$
h_t=f(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

The output is\:

$$
y_t=g(W_{hy}h_t+b_y)
$$

Where\:

- $x_t$ \= Current input.
- $h_t$ \= Current hidden state.
- $h_{t-1}$ \= Previous hidden state.
- $W_{xh}$ \= Input-to-hidden weights.
- $W_{hh}$ \= Hidden-to-hidden weights.
- $W_{hy}$ \= Hidden-to-output weights.
- $b_h,b_y$ \= Biases.
- $f,g$ \= Activation functions.

The same weights are shared across all time steps.

## 15.2 Understanding RNN Step by Step

Consider\:

```text
I love NLP
```

Token IDs\:

```text
[12, 45, 78]
```

At time step 1\:

```text
Input: I
Previous hidden state: h0
Output: h1
```

At time step 2\:

```text
Input: love
Previous hidden state: h1
Output: h2
```

At time step 3\:

```text
Input: NLP
Previous hidden state: h2
Output: h3
```

The hidden state is updated continuously.

Thus, information from previous words can influence the current output.

## 15.3 Forward Propagation in RNN

The forward pass calculates hidden states sequentially.

$$
h_1=f(W_{xh}x_1+W_{hh}h_0+b_h)
$$

$$
h_2=f(W_{xh}x_2+W_{hh}h_1+b_h)
$$

$$
h_3=f(W_{xh}x_3+W_{hh}h_2+b_h)
$$

And so on.

The final hidden state may contain information from the entire sequence, although the ability to preserve long-range information is limited in a basic RNN.

## 15.4 Backpropagation Through Time (BPTT)

RNN training uses Backpropagation Through Time.

The network is conceptually unfolded across time steps.

A loss is calculated, and gradients are propagated backward through the sequence.

For total loss\:

$$
L=\sum_{t=1}^{T}L_t
$$

The weights are updated using gradient descent\:

$$
W_{new}=W_{old}-\eta\frac{\partial L}{\partial W}
$$

Where\:

- $\eta$ \= Learning rate.
- $\frac{\partial L}{\partial W}$ \= Gradient.

Because the same weights are reused at each time step, their gradients accumulate across the sequence.

## 15.5 Problems in RNN

**1\. Vanishing gradients**

During backpropagation, gradients may become extremely small.

Consequences\:

- Earlier time steps receive weak updates.
- The network struggles to learn long-term dependencies.

**2\. Exploding gradients**

Gradients can become extremely large.

Consequences\:

- Unstable training.
- Very large weight updates.
- Numerical problems.

Gradient clipping can help with exploding gradients.

**3\. Long-term dependency problem**

A basic RNN may forget information from earlier parts of a long sequence.

Example\:

> I grew up in Nepal, studied computer science, worked on multiple projects, and now I speak fluent ...

The model may need to remember an earlier language-related clue across many words.

**4\. Sequential computation**

Each hidden state depends on the previous one, limiting parallel processing across time steps.

## 15.6 Types of RNN Architectures

![](./images/rnn_types.jpg)

| Architecture | Description | Example |
|--------|--------|--------|
| One-to-One | One input, one output | Basic classification |
| One-to-Many | One input, sequence output | Image captioning |
| Many-to-One | Sequence input, one output | Sentiment analysis |
| Many-to-Many | Sequence input, sequence output | Machine translation |
| Many-to-Many aligned | Output at each input step | POS tagging |

## 15.7 Keras RNN Example

```python
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense
)

model = Sequential([
    Embedding(
        input_dim=10000,
        output_dim=128,
        input_length=100
    ),

    SimpleRNN(
        64,
        return_sequences=False
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

This architecture can be used for binary sentiment classification.

---

# 16. Long Short-Term Memory (LSTM)

LSTM is a special type of RNN designed to overcome the vanishing-gradient and long-term dependency problems of basic RNNs.

It introduces a memory mechanism called the **cell state** and three gates that control information flow.

## 16.1 LSTM Components

An LSTM maintains\:

1. Cell state $C_t$\.
2. Hidden state $h_t$\.
3. Forget gate.
4. Input gate.
5. Output gate.

### Cell state

The cell state acts as a pathway for information across time.

It can carry information through many time steps with relatively fewer transformations than the hidden state.

### Hidden state

The hidden state contains the current output representation of the LSTM.

It is passed to the next time step and may also be used for prediction.

## 16.2 Forget Gate

The forget gate decides how much of the previous cell state should be retained.

Formula\:

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

The output ranges from 0 to 1.

- 0 = Forget the information.
- 1 = Retain the information.
- 0.5 = Retain approximately half.

The previous cell state is filtered\:

$$
f_t\odot C_{t-1}
$$

Here, $\odot$ represents element-wise multiplication.

## 16.3 Input Gate

The input gate controls how much new information should enter the cell state.

First, calculate the input gate\:

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

Then generate candidate information\:

$$
\tilde C_t=\tanh(W_c[h_{t-1},x_t]+b_c)
$$

The candidate information represents possible new memory content.

The input gate controls how much of this candidate is added.

$$
i_t\odot\tilde C_t
$$

## 16.4 Cell State Update

The new cell state combines retained old memory and selected new information.

$$
C_t=f_t\odot C_{t-1}
+i_t\odot\tilde C_t
$$

This is the central LSTM memory-update equation.

## 16.5 Output Gate

The output gate determines how much of the current cell state should be exposed as the hidden state.

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

The hidden state is\:

$$
h_t=o_t\odot\tanh(C_t)
$$

## 16.6 How are LSTM gates learned?

This is an important concept.

The gates do not have manually programmed rules such as "forget old nouns" or "remember important verbs."

Instead\:

1. Every gate has trainable weights and biases.
2. The network makes predictions.
3. A loss function measures prediction error.
4. Backpropagation Through Time calculates gradients.
5. The optimizer updates the gate weights and biases.
6. Over many training examples, the gates learn useful information-retention patterns.

For example, in a language model, the network may learn to preserve information about a subject until it encounters the corresponding verb.

The forget and input gates may receive the same current input and previous hidden state, but they have different parameters\:

$$
W_f\neq W_i
$$

$$
b_f\neq b_i
$$

Therefore, they can learn different functions.

## 16.7 Why LSTM Helps with Vanishing Gradients

The cell-state update includes an additive pathway\:

$$
C_t=f_t\odot C_{t-1}+\text{new information}
$$

This allows gradients to pass through a more direct path.

It does not guarantee that gradients never vanish, but it makes long-term information retention easier than in a basic RNN.

## 16.8 Keras LSTM Example

```python
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense
)

model = Sequential([
    Embedding(
        input_dim=10000,
        output_dim=128
    ),

    LSTM(
        128,
        return_sequences=False
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

---

# 17. Gated Recurrent Unit (GRU)
![](./images/lstm_gates.jpg)

GRU is another type of gated RNN.

It is designed to capture long-term dependencies with a simpler architecture than LSTM.

GRU combines certain memory mechanisms and uses two gates.

## 17.1 Components

**1\. Update gate**

Controls how much previous information should be retained and how much new information should be incorporated.

$$
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
$$

**2\. Reset gate**

Controls how much previous hidden-state information should be used when computing the candidate state.

$$
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
$$

**3\. Candidate hidden state**

$$
\tilde h_t=
\tanh(W_hx_t+U_h(r_t\odot h_{t-1})+b_h)
$$

**4\. Final hidden state**

Using one common convention\:

$$
h_t=(1-z_t)\odot h_{t-1}
+z_t\odot\tilde h_t
$$

Note that some implementations use the opposite convention for the update gate, so the formula can appear reversed.

## 17.2 LSTM vs GRU

| LSTM | GRU |
|--------|--------|
| Three gates | Two gates |
| Separate cell and hidden states | One hidden state |
| More complex | Simpler |
| More parameters | Usually fewer parameters |
| Can be useful for complex sequences | Often efficient for sequence modeling |

## 17.3 Keras GRU Example

```python
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense
)

model = Sequential([
    Embedding(10000, 128),

    GRU(128),

    Dense(1, activation="sigmoid")
])

model.summary()
```

---

# 18. Sequence-to-Sequence Models (Seq2Seq)

Sequence-to-sequence models convert an input sequence into an output sequence.

They are especially useful in\:

- Machine translation.
- Text summarization.
- Conversational systems.
- Question answering.

Example\:

```text
Input:
I love NLP.

Output:
मलाई NLP मन पर्छ।
```

## 18.1 Encoder-Decoder Architecture

![](./images/encode_decoder.jpg)

A traditional Seq2Seq model consists of two major components.

### Encoder

The encoder processes the input sequence.

It generates a context representation containing information about the input.

For an input\:

```text
I love NLP
```

The encoder processes\:

```text
I → love → NLP
```

And produces a final hidden representation.

### Decoder

The decoder generates the output sequence based on the encoded representation.

It predicts one output token at a time.

Example\:

```text
मलाई → NLP → मन → पर्छ
```

## 18.2 Limitations of Basic Encoder-Decoder

Traditional Seq2Seq models often compress the entire input into a fixed-size context vector.

For long sequences, this creates an information bottleneck.

Important information from earlier words may be lost.

Attention was introduced to reduce this limitation.

---

# 19. Attention Mechanism

(Foundation of Transformers and LLMs)

Attention allows a model to focus on the most relevant parts of an input when processing a particular token.

Instead of relying only on a single fixed-size context vector, attention computes a context representation dynamically.

Example\:

> The animal didn't cross the street because it was tired.

When interpreting `it`, the model needs to determine which earlier word it refers to.

Attention can assign different importance scores to the words in the sentence.

## 19.1 Basic Attention Architecture

![](./images/basic_attention_art.jpg)

Attention has three main components\:

- Query (Q).
- Key (K).
- Value (V).

Think of them as\:

| Component | Analogy |
|--------|--------|
| Query | What information am I looking for? |
| Key | What information does each item represent? |
| Value | What information should be retrieved? |

The model compares a query with keys to determine which values are relevant.

## 19.2 Attention Score

The attention score measures the compatibility between a query and a key.

A simple dot-product attention score\:

$$
score(Q,K)=QK^T
$$

The scores are converted into probabilities using softmax\:

$$
AttentionWeights=
Softmax(QK^T)
$$

The resulting weights indicate the relative importance of different values.

## 19.3 Scaled Dot-Product Attention

The Transformer uses scaled dot-product attention.

Formula\:

$$
Attention(Q,K,V)=
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
$$

Where\:

- $Q$ \= Query matrix.
- $K$ \= Key matrix.
- $V$ \= Value matrix.
- $d_k$ \= Dimension of keys.

### Why divide by $\sqrt{d_k}$?

As the dimension of the query and key vectors increases, their dot products can become large.

Large scores can cause the softmax function to become very peaked.

This can produce small gradients.

Scaling helps maintain more stable attention scores.

## 19.4 Numerical Example

Suppose the attention scores are\:

$$
[2,1,0]
$$

After applying softmax\:

$$
Softmax([2,1,0])
\approx
[0.665,0.245,0.090]
$$

Interpretation\:

- First token receives approximately 66.5% attention.
- Second receives approximately 24.5%.
- Third receives approximately 9%.

The model calculates a weighted combination of the value vectors.

Suppose\:

$$
V_1=[1,0]
$$

$$
V_2=[0,1]
$$

$$
V_3=[1,1]
$$

Then\:

$$
Output=0.665V_1+0.245V_2+0.090V_3
$$

$$
Output=[0.755,0.335]
$$

This is the resulting attention-weighted representation.

## 19.5 Self-Attention

Self-attention means that queries, keys and values are generated from the same input sequence.

For example\:

```text
I love natural language processing
```

Each word can attend to other words in the same sentence.

The representation of `processing` can incorporate information from `natural` and `language`\.

This allows the model to capture contextual relationships between words.

## 19.6 Multi-Head Attention

Instead of calculating attention once, the Transformer calculates multiple attention operations in parallel.

Each operation is called an attention head.
![](./images/mulit_head_attention.jpg)

Formula\:

$$
head_i=
Attention(QW_i^Q,KW_i^K,VW_i^V)
$$

The heads are concatenated\:

$$
MultiHead(Q,K,V)=
Concat(head_1,\ldots,head_h)W^O
$$

Different heads can learn different relationships.

For example\:

- One head may focus on nearby words.
- Another may focus on subject-verb relationships.
- Another may focus on long-distance dependencies.

These are possible learned patterns, not guaranteed predefined roles.

---

# 20. Transformer Architecture

The Transformer is a neural network architecture introduced in the 2017 research paper\:

*Attention Is All You Need.*

It replaced recurrence with attention-based processing as its central sequence modeling mechanism.

Transformers are the foundation of many modern NLP systems.
![](./images/transformer.webp)

## 20.1 Why Transformers?

RNN limitations\:

- Sequential processing.
- Difficulty learning long-range dependencies.
- Vanishing-gradient problems.
- Limited parallelization across sequence positions.

Transformers address these limitations through attention.

Advantages\:

1. Parallel processing of sequence positions during training.
2. Effective modeling of long-distance relationships.
3. Scalable architecture.
4. Strong representation learning.
5. Excellent performance across many NLP tasks.

## 20.2 Main Components of Transformer

The original Transformer contains\:

**Encoder\:**

- Input embeddings.
- Positional encoding.
- Multi-head self-attention.
- Feed-forward neural network.
- Residual connections.
- Layer normalization.

**Decoder\:**

- Output embeddings.
- Positional encoding.
- Masked multi-head self-attention.
- Encoder-decoder attention.
- Feed-forward neural network.
- Residual connections.
- Layer normalization.

## 20.3 Input Embeddings

Each input token is converted into a numerical vector.

Suppose\:

```text
Input: I love NLP
```

The tokens become embedding vectors\:

$$
X=[x_1,x_2,x_3]
$$

Each vector represents one token.

## 20.4 Positional Encoding

Self-attention does not inherently understand the order of tokens.

Consider\:

```text
Dog bites man
Man bites dog
```

Both contain the same words, but the meaning differs.

Therefore, positional information must be added.

The original Transformer uses sinusoidal positional encoding.

For position $pos$ and dimension index $i$\:

$$
PE(pos,2i)=
\sin\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
$$

$$
PE(pos,2i+1)=
\cos\left(
\frac{pos}{10000^{2i/d_{model}}}
\right)
$$

Where\:

- $pos$ \= Position in the sequence.
- $i$ \= Embedding dimension index.
- $d_{model}$ \= Model dimension.

The positional encoding is added to the token embedding\:

$$
X_{final}=Embedding+PE
$$

This gives the model information about token positions.

Modern transformer architectures may use other positional techniques, including learned positional embeddings and rotary positional embeddings.

## 20.5 Encoder Layer

Each encoder layer contains two major sublayers.

**1\. Multi-head self-attention**

Allows each token to gather information from other tokens.

**2\. Feed-forward network**

Processes the resulting representation independently at each sequence position.

A typical feed-forward network is\:

$$
FFN(x)=
max(0,xW_1+b_1)W_2+b_2
$$

The original Transformer uses ReLU in this sublayer.

### Residual Connection

A residual connection adds the original input to the sublayer output.

$$
Output=x+Sublayer(x)
$$

It helps information and gradients flow through deeper networks.

### Layer Normalization

Layer normalization normalizes activations across the feature dimensions of a token representation.

A simplified expression\:

$$
LN(x)=
\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
$$

Where\:

- $\mu$ \= Mean.
- $\sigma^2$ \= Variance.
- $\gamma,\beta$ \= Trainable parameters.

The original Transformer uses post-layer normalization; many modern architectures use pre-layer normalization.

## 20.6 Decoder Layer

The original Transformer decoder contains three major operations\:

**1\. Masked self-attention**

Prevents a position from accessing future output tokens.

**2\. Encoder-decoder attention**

Allows decoder representations to attend to encoder outputs.

**3\. Feed-forward network**

Transforms representations.

### Why masking?

Suppose the target sentence is\:

```text
I love NLP
```

When predicting the second token, the model should not see the future token `NLP`\.

A causal mask prevents this information leakage.

## 20.7 Encoder vs Decoder vs Encoder-Decoder Models

| Architecture | Main operation | Typical tasks |
|--------|--------|--------|
| Encoder-only | Bidirectional self-attention | Classification, NER |
| Decoder-only | Causal self-attention | Text generation |
| Encoder-decoder | Encoder + autoregressive decoder | Translation, summarization |

Examples\:

- BERT: Encoder-only.
- GPT: Decoder-only.
- T5: Encoder-decoder.

---

# 21. BERT (Bidirectional Encoder Representations from Transformers)

BERT is a transformer-based language model introduced by Google in 2018.

It uses the Transformer encoder architecture.

Its main strength is learning contextual representations using information from both directions.

## 21.1 Bidirectional Context

Traditional left-to-right language models predict the next word using preceding context.

BERT uses bidirectional self-attention.

Example\:

> The bank was crowded because people wanted to withdraw money.

BERT can use words appearing both before and after `bank` to understand its meaning.

## 21.2 BERT Architecture
BERT consists of\:

1. Token embeddings.
2. Position embeddings.
3. Segment embeddings.
4. Transformer encoder layers.
5. Contextual output representations.

## 21.3 Masked Language Modeling (MLM)

BERT was originally pretrained using Masked Language Modeling.

Some tokens are selected and masked or otherwise corrupted.

Example\:

```text
I love [MASK] learning.
```

The model predicts\:

```text
machine
```

The model learns contextual relationships by reconstructing selected tokens.

## 21.4 Next Sentence Prediction (NSP)

The original BERT also used Next Sentence Prediction.

It was trained to determine whether a second sentence followed the first sentence in the original text.

Example\:

Sentence A\:

```text
I went to the market.
```

Sentence B\:

```text
I purchased vegetables.
```

The model predicts whether B is the actual following sentence.

NSP is part of the original BERT training setup, but not all later BERT-style models use it.

## 21.5 Fine-Tuning BERT

BERT can be adapted for downstream tasks by adding a task-specific output layer and training on labeled data.

Examples\:

- Sentiment classification.
- NER.
- Question answering.
- Document classification.

### Python example using Hugging Face

Installation\:

```bash
pip install transformers torch
```

Load a pretrained sentiment model\:

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis"
)

result = classifier(
    "I really enjoy learning NLP"
)

print(result)
```

The pipeline downloads a pretrained model if one is not already available.

---

# 22. GPT and Autoregressive Language Models

GPT stands for Generative Pre-trained Transformer.

GPT models use a decoder-only Transformer architecture.

They are trained primarily to predict the next token given previous tokens.

## 22.1 Autoregressive Language Modeling

Given\:

```text
I love
```

The model predicts the next token\:

```text
NLP
```

Then the sequence becomes\:

```text
I love NLP
```

The model predicts another token based on the updated sequence.

Mathematically\:

$$
P(W)=\prod_{t=1}^{T}P(w_t|w_1,\ldots,w_{t-1})
$$

## 22.2 Training Objective

The model learns by minimizing next-token prediction loss.

$$
L=-\sum_{t=1}^{T}
\log P(w_t|w_1,\ldots,w_{t-1})
$$

This is autoregressive cross-entropy loss.

The model learns its parameters using backpropagation and an optimizer.

## 22.3 Text Generation

Generation generally follows this process\:

1. Receive input prompt.
2. Tokenize the prompt.
3. Convert tokens into embeddings.
4. Process them through Transformer layers.
5. Predict probabilities for the next token.
6. Select a token.
7. Append it to the sequence.
8. Repeat until a stopping condition is reached.

## 22.4 Greedy Decoding

Greedy decoding always selects the token with the highest probability.

$$
w_t=\arg\max_w P(w|context)
$$

Advantages\:

- Simple.
- Fast.
- Deterministic when the model and inputs are fixed.

Disadvantages\:

- Can produce repetitive text.
- May miss more interesting continuations.

## 22.5 Temperature

Temperature controls the sharpness of the output probability distribution.

$$
P_i=
\frac{\exp(z_i/T)}
{\sum_j\exp(z_j/T)}
$$

Where\:

- $z_i$ \= Logit.
- $T$ \= Temperature.

Interpretation\:

| Temperature | Behavior |
|--------|--------|
| Low | More predictable |
| 1 | Original softmax distribution |
| High | More diverse and random |
| Approaching 0 | Approaches greedy selection |

High temperature does not automatically mean better creativity.

## 22.6 Top-k Sampling

Top-k sampling limits token selection to the $k$ most probable tokens.

Example\:

If\:

$$
k=3
$$

Only the three highest-probability tokens are considered.

## 22.7 Top-p Sampling

Top-p sampling, also called nucleus sampling, selects from the smallest set of tokens whose cumulative probability reaches a threshold $p$\.

Example\:

$$
p=0.9
$$

The candidate set contains tokens accounting for approximately 90% of the probability mass.

Unlike top-k, the number of candidate tokens can change depending on the distribution.

## 22.8 BERT vs GPT

| BERT | GPT |
|--------|--------|
| Encoder-only | Decoder-only |
| Bidirectional context | Causal context |
| Originally trained with MLM and NSP | Autoregressive next-token prediction |
| Strong for representation-based tasks | Strong for generative tasks |
| Predicts masked tokens during pretraining | Predicts next tokens |

---

# 23. Machine Translation

Machine Translation (MT) is the automatic conversion of text from one language into another.

Example\:

```text
English: I am learning NLP.
Nepali: म NLP सिक्दै छु।
```

## 23.1 Types of Machine Translation

**1\. Rule-Based Machine Translation (RBMT)**

Uses predefined linguistic rules, dictionaries and grammar.

**2\. Statistical Machine Translation (SMT)**

Uses statistical models learned from parallel bilingual corpora.

**3\. Neural Machine Translation (NMT)**

Uses neural networks, particularly encoder-decoder architectures and Transformers.

## 23.2 Statistical Machine Translation

SMT estimates translation probabilities from bilingual data.

A common formulation is\:

$$
\hat{T}=\arg\max_T P(T|S)
$$

Where\:

- $S$ \= Source sentence.
- $T$ \= Target translation.

Using Bayes' theorem\:

$$
P(T|S)\propto P(S|T)P(T)
$$

Where\:

- $P(S|T)$ \= Translation model probability.
- $P(T)$ \= Target language model probability.

The system tries to produce a translation that corresponds to the source and is fluent in the target language.

## 23.3 Neural Machine Translation

Modern NMT uses neural networks to learn translation patterns.

A traditional architecture\:

```text
Source sentence
      ↓
    Encoder
      ↓
Context / Attention
      ↓
    Decoder
      ↓
Translated sentence
```

Transformers improve this process using self-attention and cross-attention.

## 23.4 Challenges in Machine Translation

- Different grammatical structures.
- Idioms and expressions.
- Cultural context.
- Word ambiguity.
- Morphological differences.
- Low-resource languages.
- Long-distance dependencies.

For example, English and Nepali have different common word orders. A translation system must learn how to reorganize the sentence, not merely replace individual words.

---

# 24. Text Summarization

Text summarization generates a shorter version of a document while retaining its important information.

Example\:

**Original\:**

> Natural Language Processing is a branch of artificial intelligence. It enables computers to understand and generate human language. NLP is used in chatbots, machine translation, sentiment analysis and search engines.

**Summary\:**

> NLP enables computers to understand and generate human language and is used in chatbots, translation and sentiment analysis.

## 24.1 Types of Summarization

### A. Extractive Summarization

Selects important sentences directly from the original text.

Example\:

Original\:

```text
NLP is a branch of AI.
It processes human language.
It is used in chatbots.
It supports machine translation.
```

Extracted summary\:

```text
NLP is a branch of AI.
It processes human language.
```

No new sentences are generated.

### B. Abstractive Summarization

Generates new sentences that express the important meaning of the original text.

Example\:

```text
NLP enables computers to process human language and supports
applications such as chatbots and translation.
```

This may use words that never appeared in the original text.

## 24.2 Extractive Summarization Techniques

Common approaches\:

- Word frequency.
- TF-IDF.
- Sentence similarity.
- Graph-based ranking.
- TextRank.

### TextRank

TextRank is a graph-based ranking algorithm inspired by PageRank.

The process\:

1. Divide the document into sentences.
2. Calculate sentence similarities.
3. Represent sentences as graph nodes.
4. Connect similar sentences.
5. Apply a ranking algorithm.
6. Select the highest-ranked sentences.

The PageRank-style update is\:

$$
WS(V_i)=
(1-d)+d
\sum_{V_j\in In(V_i)}
\frac{w_{ji}}
{\sum_{V_k\in Out(V_j)}w_{jk}}
WS(V_j)
$$

Where\:

- $WS(V_i)$ \= Importance score of sentence $i$\.
- $d$ \= Damping factor.
- $w_{ji}$ \= Similarity weight between sentences.

## 24.3 Python TextRank Example

Using Gensim\:

```bash
pip install sumy nltk
```

An alternative extractive summarization example using Sumy\:

```python
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

text = """
Natural Language Processing is a branch of artificial
intelligence. It allows computers to process human language.

NLP is used in chatbots, sentiment analysis, machine
translation and text summarization.

Modern NLP systems use machine learning and deep learning
to understand language patterns.
"""

parser = PlaintextParser.from_string(
    text,
    Tokenizer("english")
)

summarizer = TextRankSummarizer()

summary = summarizer(
    parser.document,
    2
)

for sentence in summary:
    print(sentence)
```

This extracts two sentences.

## 24.4 Evaluation

For summarization, common metrics include\:

- ROUGE-1: Unigram overlap.
- ROUGE-2: Bigram overlap.
- ROUGE-L: Longest common subsequence.

These measure overlap with reference summaries, but do not fully measure factual correctness or usefulness.

---

# 25. Question Answering Systems

Question Answering (QA) systems provide answers to natural-language questions.

Example\:

```text
Question: What is NLP?

Answer: NLP is a branch of AI that enables computers
to process and understand human language.
```

## 25.1 Types of QA Systems

**1\. Information Retrieval-based QA**

Searches documents or databases and retrieves relevant answers.

**2\. Knowledge-based QA**

Uses structured knowledge bases and databases.

**3\. Reading Comprehension QA**

Finds answers within a given passage.

**4\. Generative QA**

Generates an answer using a language model.

## 25.2 Extractive vs Generative QA

| Extractive QA | Generative QA |
|--------|--------|
| Selects answer from source text | Generates an answer |
| Usually returns a text span | Can produce new sentences |
| Less freedom | More flexible |
| Can struggle when answer is implicit | Can hallucinate unsupported details |

## 25.3 Basic QA Pipeline

```text
User Question
      ↓
Question Processing
      ↓
Document Retrieval
      ↓
Relevant Context
      ↓
Answer Extraction / Generation
      ↓
Final Answer
```

---

# 26. Information Retrieval and Search Engines

Information Retrieval (IR) is the process of finding relevant information from a large collection of documents based on a user query.

Example\:

User query\:

```text
best machine learning books
```

The search engine retrieves relevant documents.

## 26.1 Information Retrieval Process

1. Document collection.
2. Text preprocessing.
3. Index construction.
4. Query processing.
5. Document scoring.
6. Ranking.
7. Retrieval.

## 26.2 Inverted Index

An inverted index maps each term to the documents in which it appears.

Example\:

Documents\:

```text
D1: I love NLP
D2: I love AI
D3: NLP is powerful
```

Inverted index\:

```text
I         → D1, D2
love      → D1, D2
NLP       → D1, D3
AI        → D2
powerful  → D3
```

Instead of searching every document from beginning to end, a search engine can look up the query terms in the index.

## 26.3 Cosine Similarity for Document Retrieval

Documents and queries can be represented using TF-IDF vectors.

The similarity is\:

$$
Similarity(Q,D)=
\frac{Q\cdot D}{||Q||||D||}
$$

Documents with higher similarity scores are generally ranked higher.

### Python implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "Machine learning uses algorithms to learn patterns",
    "Deep learning uses neural networks",
    "NLP processes natural human language",
    "Python is used for data science"
]

query = ["machine learning algorithms"]

vectorizer = TfidfVectorizer()

doc_vectors = vectorizer.fit_transform(documents)

query_vector = vectorizer.transform(query)

scores = cosine_similarity(
    query_vector,
    doc_vectors
).flatten()

ranking = scores.argsort()[::-1]

for index in ranking:
    print(
        scores[index],
        documents[index]
    )
```

---

# 27. Modern NLP: Contextual Embeddings and Large Language Models

Traditional word embeddings assign a fixed vector to each word. Modern NLP models produce representations that depend on context.

## 27.1 Contextual Embeddings

Consider\:

```text
He went to the bank.
```

And\:

```text
He sat beside the river bank.
```

A contextual model produces different representations for `bank` in these two sentences.

Conceptually\:

$$
E(bank|financial\ context)
\neq
E(bank|river\ context)
$$

This is an important difference between static and contextual embeddings.

## 27.2 Large Language Models (LLMs)

Large Language Models are neural networks trained on large amounts of text to learn language patterns and perform language-related tasks.

They commonly use Transformer architectures.

Examples include\:

- GPT models.
- BERT-family models.
- Llama-family models.
- T5-family models.

LLMs can perform\:

- Text generation.
- Summarization.
- Translation.
- Classification.
- Question answering.
- Code generation.
- Information extraction.

## 27.3 Pretraining and Fine-Tuning

### Pretraining

The model learns general language representations from a large dataset.

For an autoregressive model, the training objective is next-token prediction.

### Fine-tuning

The pretrained model is further trained on a task-specific dataset.

Example\:

A general language model is fine-tuned on medical question-answer pairs.

The resulting model becomes more adapted to the target task, although fine-tuning alone does not guarantee factual reliability.

## 27.4 Transfer Learning in NLP

Transfer learning means using knowledge learned from one task or dataset to improve performance on another task.

Typical workflow\:

```text
Large Text Dataset
       ↓
Pretrained Language Model
       ↓
Task-Specific Fine-Tuning
       ↓
Target NLP Application
```

Advantages\:

- Less task-specific training data may be needed.
- Faster development.
- Stronger language representations.
- Better performance than training from scratch in many settings.

## 27.5 Fine-Tuning vs Feature Extraction

| Fine-tuning | Feature extraction |
|--------|--------|
| Model weights are updated | Base model weights are frozen |
| Learns task-specific representations | Uses existing representations |
| More computationally expensive | Usually cheaper |
| Can adapt more deeply | Less adaptable |

## 27.6 Parameter-Efficient Fine-Tuning (PEFT)

Full fine-tuning can require substantial GPU memory.

PEFT methods adapt a small number of additional parameters while keeping most pretrained parameters frozen.

One important method is LoRA.

### LoRA (Low-Rank Adaptation)

Instead of updating a full weight matrix $W$, LoRA represents the weight update as a low-rank decomposition\:

$$
W'=W+\Delta W
$$

$$
\Delta W=BA
$$

Where\:

- $A$ and $B$ are smaller trainable matrices.
- $W$ is the original pretrained weight matrix.

The number of trainable parameters can be significantly reduced.

---

# 28. Retrieval-Augmented Generation (RAG)

RAG combines information retrieval with language generation.

It allows an LLM to generate answers using external documents rather than relying only on information encoded in its parameters.

Example\:

Suppose you have a collection of university notes.

You ask\:

> Explain the important concepts of Unit 4.

A RAG system can retrieve relevant sections from your notes and provide them as context to an LLM.

## 28.1 RAG Architecture

**Stage 1: Document ingestion**

Load documents from\:

- PDF.
- DOCX.
- TXT.
- Websites.
- Databases.

**Stage 2: Chunking**

Split documents into smaller sections.

Example\:

```text
Document
   ↓
Chunk 1
Chunk 2
Chunk 3
Chunk 4
```

Chunking helps retrieve relevant sections instead of passing an entire document.

**Stage 3: Embedding generation**

Convert each chunk into a dense vector.

$$
v_i=Embedding(chunk_i)
$$

**Stage 4: Vector storage**

Store the embeddings in a vector database.

Examples\:

- FAISS.
- Chroma.
- Pinecone.
- Qdrant.

**Stage 5: Query embedding**

Convert the user's question into a vector.

$$
q=Embedding(query)
$$

**Stage 6: Retrieval**

Find the most similar document chunks.

$$
Similarity(q,v_i)=
\frac{q\cdot v_i}{||q||||v_i||}
$$

**Stage 7: Generation**

Pass the retrieved chunks and user query to an LLM.

The model generates an answer grounded in the retrieved context.

## 28.2 Simple RAG Implementation Concept

The following illustrates the retrieval stage using sentence embeddings.

Install\:

```bash
pip install sentence-transformers scikit-learn
```

Code\:

```python
from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "NLP is a branch of artificial intelligence.",
    "RNNs process sequential data using hidden states.",
    "LSTM uses forget, input and output gates.",
    "Transformers use self-attention mechanisms."
]

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

document_embeddings = model.encode(documents)

query = "How does LSTM remember information?"

query_embedding = model.encode([query])

scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

best_index = scores.argmax()

print("Retrieved document:")
print(documents[best_index])
```

This is only the semantic retrieval component. A complete RAG system also needs document ingestion, chunking, retrieval configuration, prompt construction and an LLM for answer generation.

## 28.3 Advantages of RAG

- Uses external knowledge.
- Can work with private documents.
- Supports source citations.
- Knowledge can be updated without retraining the LLM.
- Reduces some forms of hallucination.

## 28.4 Limitations of RAG

- Poor retrieval leads to poor answers.
- Incorrect chunking can lose context.
- Embedding similarity is not perfect.
- Retrieved documents may contain outdated information.
- The LLM can still generate unsupported statements.

---

# 29. Evaluation Metrics in NLP

Evaluating an NLP model is essential for understanding how well it performs.

Different tasks require different evaluation metrics.

## 29.1 Confusion Matrix

For binary classification, a confusion matrix contains four outcomes.

|  | Predicted Positive | Predicted Negative |
|--------|--------|--------|
| Actual Positive | TP | FN |
| Actual Negative | FP | TN |

Where\:

- TP = True Positive.
- TN = True Negative.
- FP = False Positive.
- FN = False Negative.

Example: Spam detection.

- TP: Spam correctly classified as spam.
- TN: Normal email correctly classified as normal.
- FP: Normal email incorrectly classified as spam.
- FN: Spam incorrectly classified as normal.

## 29.2 Accuracy

Accuracy measures the proportion of correct predictions.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

Example\:

- Total predictions = 100.
- Correct predictions = 90.

$$
Accuracy=\frac{90}{100}=0.90
$$

Accuracy = 90%.

Limitation: Accuracy can be misleading on imbalanced datasets.

Suppose 95% of emails are normal and only 5% are spam.

A model that always predicts normal gets 95% accuracy but detects no spam.

## 29.3 Precision

Precision measures how many predicted positive samples are actually positive.

$$
Precision=\frac{TP}{TP+FP}
$$

High precision means fewer false positives.

Example\:

Out of 100 emails predicted as spam, 90 are actually spam.

$$
Precision=\frac{90}{100}=0.9
$$

Precision = 90%.

## 29.4 Recall

Recall measures how many actual positive samples are correctly identified.

$$
Recall=\frac{TP}{TP+FN}
$$

High recall means fewer false negatives.

Example\:

Out of 100 actual spam emails, the model detects 80.

$$
Recall=\frac{80}{100}=0.8
$$

Recall = 80%.

## 29.5 F1-Score

F1-score is the harmonic mean of precision and recall.

$$
F1=2\times
\frac{Precision\times Recall}
{Precision+Recall}
$$

Suppose\:

$$
Precision=0.9
$$

$$
Recall=0.8
$$

Then\:

$$
F1=2\times\frac{0.9\times0.8}{0.9+0.8}
$$

$$
F1\approx0.847
$$

## 29.6 BLEU Score

BLEU stands for Bilingual Evaluation Understudy.

It is commonly used for evaluating machine-generated translations against reference translations.

It measures n-gram precision with a brevity penalty.

Simplified formula\:

$$
BLEU=BP\times
\exp\left(
\sum_{n=1}^{N}w_n\log p_n
\right)
$$

Where\:

- $BP$ \= Brevity penalty.
- $p_n$ \= Modified n-gram precision.
- $w_n$ \= Weight assigned to each n-gram order.

Brevity penalty\:

$$
BP=
\begin{cases}
1 & c>r\\
e^{(1-r/c)} & c\leq r
\end{cases}
$$

Where\:

- $c$ \= Candidate translation length.
- $r$ \= Reference translation length.

BLEU is primarily an overlap-based metric and may not fully reflect semantic correctness.

## 29.7 ROUGE Score

ROUGE stands for Recall-Oriented Understudy for Gisting Evaluation.

It is commonly used for summarization evaluation.

Types\:

- ROUGE-1: Unigram overlap.
- ROUGE-2: Bigram overlap.
- ROUGE-L: Longest common subsequence.

Example\:

Reference\:

```text
NLP processes human language.
```

Generated\:

```text
NLP analyzes human language.
```

The two sentences share several words, so ROUGE measures their overlap.

## 29.8 Perplexity

Perplexity measures how well a language model predicts a sequence.

$$
PP=
\exp\left(
-\frac{1}{N}\sum_{i=1}^{N}
\log P(w_i|context_i)
\right)
$$

Lower perplexity generally indicates better prediction on the evaluated data.

## 29.9 Metric Selection

| NLP task | Common metrics |
|--------|--------|
| Sentiment classification | Accuracy, Precision, Recall, F1 |
| Spam detection | Precision, Recall, F1 |
| NER | Entity-level Precision, Recall, F1 |
| Machine translation | BLEU, chrF, COMET |
| Summarization | ROUGE, BERTScore |
| Language modeling | Perplexity |
| Information retrieval | Precision\@K, Recall\@K, MRR, NDCG |
| Clustering | Silhouette score, ARI, NMI |

---

# 30. Practical NLP Implementation: Complete Sentiment Analysis Project

Now let's connect the theoretical concepts into a complete NLP workflow.

**Objective\:** Build a sentiment classifier that predicts whether a review is positive or negative.

We will use\:

- Python.
- Pandas.
- Scikit-learn.
- TF-IDF.
- Logistic Regression.

## 30.1 Install Libraries

```bash
pip install pandas numpy scikit-learn
```

## 30.2 Prepare Dataset

```python
import pandas as pd

data = {
    "text": [
        "This product is amazing",
        "I really love this",
        "Excellent quality",
        "Very useful product",
        "I am happy with this",
        "This is terrible",
        "Very poor quality",
        "I hate this product",
        "Worst experience ever",
        "Completely disappointing"
    ],

    "sentiment": [
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative"
    ]
}

df = pd.DataFrame(data)

print(df.head())
```

## 30.3 Separate Features and Labels

```python
X = df["text"]

y = df["sentiment"]
```

## 30.4 Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Training data teaches the model.

Testing data evaluates its performance on examples it has not seen during training.

## 30.5 Text Vectorization

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)
```

Important distinction\:

- `fit_transform()` learns the vocabulary and IDF values from training data, then transforms it.
- `transform()` uses the already learned vocabulary and IDF values.

Never fit the vectorizer separately on the test dataset because this causes data leakage.

## 30.6 Train Model

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(
    X_train_vectorized,
    y_train
)
```

The model learns the relationship between TF-IDF features and sentiment labels.

## 30.7 Prediction

```python
predictions = model.predict(X_test_vectorized)

print(predictions)
```

## 30.8 Evaluation

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print(
    confusion_matrix(
        y_test,
        predictions
    )
)
```

Note: This tiny illustrative dataset is suitable for demonstrating the pipeline, not for measuring real-world model performance.

## 30.9 Predict New Reviews

```python
new_reviews = [
    "I really love this product",
    "The quality is very poor"
]

new_vectors = vectorizer.transform(new_reviews)

results = model.predict(new_vectors)

for review, sentiment in zip(new_reviews, results):
    print(review, "->", sentiment)
```

## 30.10 Save Model

```python
import joblib

joblib.dump(
    model,
    "sentiment_model.pkl"
)

joblib.dump(
    vectorizer,
    "tfidf_vectorizer.pkl"
)
```

Load later\:

```python
model = joblib.load("sentiment_model.pkl")

vectorizer = joblib.load("tfidf_vectorizer.pkl")
```

This is a complete traditional machine-learning NLP workflow.

---

# 31. Important NLP Libraries and Their Uses

Python has several libraries that simplify NLP development.

| Library | Main purpose |
|--------|--------|
| NLTK | Traditional NLP, tokenization, stemming, POS |
| spaCy | Industrial NLP, NER, dependency parsing |
| TextBlob | Simple sentiment analysis |
| Scikit-learn | ML, classification, clustering, TF-IDF |
| Gensim | Word2Vec, GloVe, topic modeling |
| TensorFlow / Keras | Neural NLP, RNN, LSTM |
| PyTorch | Deep learning and NLP research |
| Hugging Face Transformers | BERT, GPT-style models, pretrained transformers |
| Sentence Transformers | Semantic embeddings and similarity |
| LangChain | LLM application development |
| FAISS | Vector similarity search |

## 31.1 NLTK vs spaCy

| NLTK | spaCy |
|--------|--------|
| Educational and research-oriented | Production-oriented |
| Many traditional NLP algorithms | Optimized NLP pipelines |
| Provides many linguistic resources | Provides pretrained language models |
| Useful for learning NLP fundamentals | Useful for practical NLP applications |

## 31.2 Hugging Face Transformers

Hugging Face provides pretrained NLP models and tools.

Example: Text classification.

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis"
)

text = "NLP is one of the most interesting fields of AI."

result = classifier(text)

print(result)
```

Example: Text generation.

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="gpt2"
)

result = generator(
    "Natural Language Processing is",
    max_new_tokens=40,
    do_sample=True,
    temperature=0.7
)

print(result[0]["generated_text"])
```

These examples use pretrained models. The first execution may require downloading model files.

---

# 32. Important Mathematical Formulas – NLP Revision Sheet

This section consolidates the major equations covered throughout the notes.

## Text representation

| Concept | Formula |
|--------|--------|
| Term Frequency | $TF(t,d)=\frac{f_{t,d}}{\|d\|}$ |
| Inverse Document Frequency | $IDF(t)=\log\frac{N}{DF(t)}$ |
| TF-IDF | $TFIDF=TF\times IDF$ |
| Cosine Similarity | $\frac{A\cdot B}{\|\|A\|\|\|\|B\|\|}$ |

## Statistical NLP

| Concept | Formula |
|--------|--------|
| Bayes' theorem | $P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}$ |
| Bigram probability | $P(w_i\mid w_{i-1})=\frac{Count(w_{i-1},w_i)}{Count(w_{i-1})}$ |
| Laplace smoothing | $\frac{Count(w_{i-1},w_i)+1}{Count(w_{i-1})+V}$ |
| Chain rule | $P(W)=\prod_i P(w_i\mid w_{<i})$ |
| Perplexity | $\exp(-\frac{1}{N}\sum_i\log P(w_i\mid context_i))$ |

## Machine learning

| Concept | Formula |
|--------|--------|
| Sigmoid | $\frac{1}{1+e^{-x}}$ |
| Softmax | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ |
| Binary cross-entropy | $-[y\log\hat y+(1-y)\log(1-\hat y)]$ |
| Gradient descent | $W_{new}=W_{old}-\eta\nabla W$ |
| SVM decision boundary | $w^Tx+b=0$ |
| K-Means objective | $\sum_i\sum_{x\in C_i}\|\|x-\mu_i\|\|^2$ |

## Deep learning

| Concept | Formula |
|--------|--------|
| Neuron | $z=Wx+b$ |
| ReLU | $f(x)=\max(0,x)$ |
| RNN hidden state | $h_t=f(W_{xh}x_t+W_{hh}h_{t-1}+b)$ |
| LSTM cell state | $C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t$ |
| LSTM hidden state | $h_t=o_t\odot\tanh(C_t)$ |
| GRU hidden state | $h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$ |

## Transformers

| Concept | Formula |
|--------|--------|
| Attention score | $QK^T$ |
| Scaled dot-product attention | $Softmax(\frac{QK^T}{\sqrt{d_k}})V$ |
| Multi-head attention | $Concat(head_1,\ldots,head_h)W^O$ |
| Positional encoding | $PE(pos,2i)=\sin(\frac{pos}{10000^{2i/d_{model}}})$ |
| Autoregressive probability | $P(W)=\prod_t P(w_t\mid w_{<t})$ |

## Evaluation

| Metric | Formula |
|--------|--------|
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ |
| Precision | $\frac{TP}{TP+FP}$ |
| Recall | $\frac{TP}{TP+FN}$ |
| F1 | $2\frac{Precision\times Recall}{Precision+Recall}$ |

---

# 33. Important Differences for Exams and Interviews

These comparisons are especially useful because they test whether you understand the underlying concepts rather than simply memorizing definitions.

| Comparison | Main difference |
|--------|--------|
| NLP vs Text Mining | Language processing vs knowledge discovery from text |
| Stemming vs Lemmatization | Approximate root vs dictionary base form |
| Tokenization vs Normalization | Dividing text vs standardizing text |
| BoW vs TF-IDF | Word counts vs importance-weighted counts |
| One-hot vs Embedding | Sparse binary vectors vs dense learned vectors |
| Word2Vec vs GloVe | Context prediction vs global co-occurrence |
| CBOW vs Skip-gram | Context predicts target vs target predicts context |
| POS vs NER | Grammatical tags vs named entities |
| CFG vs Dependency Parsing | Phrase structure vs word-to-word grammatical relationships |
| Classification vs Clustering | Supervised vs unsupervised |
| RNN vs LSTM | Basic recurrence vs gated memory |
| LSTM vs GRU | Three gates and cell state vs two gates and hidden state |
| Encoder vs Decoder | Input representation vs output generation |
| Attention vs Self-Attention | General query-key-value mechanism vs attention within the same sequence |
| BERT vs GPT | Bidirectional encoder vs causal decoder |
| Extractive vs Abstractive Summarization | Selects original sentences vs generates new sentences |
| RBMT vs SMT vs NMT | Rules vs statistical probabilities vs neural models |
| Pretraining vs Fine-tuning | General learning vs task-specific adaptation |
| RAG vs Fine-tuning | External knowledge retrieval vs model parameter adaptation |

---

# 34. Practical NLP Projects for Your Portfolio

After understanding the theory, implementing projects will help you develop practical NLP skills.

Here are some projects arranged by difficulty.

**1\. Email Spam Classifier**

(Beginner)

- TF-IDF.
- Naive Bayes.
- Logistic Regression.
- Precision and recall.

---

**2\. Sentiment Analysis System**

(Beginner)

- Text preprocessing.
- TF-IDF.
- SVM.
- BERT fine-tuning.

---

**3\. News Topic Classifier**

(Intermediate)

- Text classification.
- K-Means.
- LDA.
- Topic visualization.

---

**4\. Information Extraction System**

(Intermediate)

- POS tagging.
- NER.
- Dependency parsing.
- Entity extraction.

---

**5\. English–Nepali Translator**

(Intermediate)

- Sequence-to-sequence.
- Attention.
- Transformer.
- BLEU evaluation.

---

**6\. Document Question Answering System**

(Advanced)

- Document chunking.
- Embeddings.
- Vector database.
- RAG.
- LLM integration.

---

**7\. Next Word Prediction Model**

(Advanced)

- Tokenization.
- N-gram model.
- Word embeddings.
- LSTM.
- Autoregressive generation.

---

# 35. Recommended Study and Revision Order

Although these notes cover the complete field, not every topic has equal importance when developing a strong NLP foundation.

I recommend mastering these concepts in the following order\:

| Priority | Topics | What you should be able to do |
|--------|--------|--------|
| 1 | Preprocessing and tokenization | Clean and tokenize text |
| 2 | BoW, TF-IDF and N-grams | Convert text into numerical features |
| 3 | Word embeddings | Explain how semantic representations are learned |
| 4 | POS, NER and CFG | Analyze linguistic structures |
| 5 | Text mining | Build classification and clustering systems |
| 6 | Naive Bayes, Logistic Regression, SVM | Implement traditional NLP models |
| 7 | Language models and HMM | Understand probabilistic language modeling |
| 8 | RNN, LSTM and GRU | Understand sequential neural networks |
| 9 | Attention and Transformers | Understand modern NLP architecture |
| 10 | BERT, GPT and RAG | Understand modern language-model applications |

## Self-assessment: Test your understanding

Try answering these questions without looking at the notes.

**NLP knowledge check** (/ answered)

---

## Final understanding: How all NLP concepts connect

![](./images/final_nlp.jpg)
The entire field can be understood through one progression\:

1. **Language\:** Human beings communicate through words and sentences.
2. **Preprocessing\:** NLP cleans and organizes the text.
3. **Tokenization\:** Text is divided into meaningful units.
4. **Representation\:** Words become numerical vectors through BoW, TF-IDF or embeddings.
5. **Linguistic analysis\:** The system learns grammatical and semantic relationships.
6. **Machine learning\:** Algorithms discover patterns from textual data.
7. **Deep learning\:** Neural networks learn complex language representations.
8. **Attention\:** Models learn which parts of the context are relevant.
9. **Transformers\:** Attention enables powerful parallel sequence modeling.
10. **LLMs\:** Large pretrained models use these foundations to understand and generate language.

**The most important conceptual transition to understand is this\:**

Traditional NLP mostly relies on manually designed features and statistical representations. Neural NLP learns representations from data. Transformer-based NLP uses attention to create contextual representations, which enables modern language models to perform complex language tasks.

If you understand that progression, you understand the central evolution of Natural Language Processing.
