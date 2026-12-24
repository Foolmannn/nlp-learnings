# Structuring Sentences and Context-Free Grammar (CFG) in NLP

Sentence structuring and Context-Free Grammar (CFG) are important concepts in **Natural Language Processing (NLP)**, particularly in syntactic analysis, parsing, and understanding the grammatical structure of human language.

They help computers understand how words are organized into meaningful sentences, identify relationships between words, and determine the grammatical structure of a sentence.

# 1. Structuring Sentences in NLP

## 1.1 What is Sentence Structuring?

Sentence structuring is the process of organizing words into a grammatically correct sequence to form meaningful sentences.

In NLP, sentence structuring involves identifying\:

- Words and their grammatical categories.
- The order in which words appear.
- Relationships between words.
- How words combine to form phrases.
- How phrases combine to form complete sentences.

**Example\:**

Consider the sentence\:

"The boy eats an apple."

A human understands this sentence naturally. However, an NLP system needs to identify its grammatical structure.

| Word | Grammatical role |
|--------|--------|
| The | Determiner (DET) |
| boy | Noun (N) |
| eats | Verb (V) |
| an | Determiner (DET) |
| apple | Noun (N) |

The sentence can be structured as\:

## Sentence Structure

**Sentence (S)**

**Noun Phrase (NP)**

The boy

**Verb Phrase (VP)**

eats an apple

S → NP + VP

The sentence consists of two major components\:

1. **Noun Phrase (NP)\:** The boy — identifies who performs the action.
2. **Verb Phrase (VP)\:** eats an apple — describes the action and its object.

## 1.2 Basic Components of Sentence Structure

To understand sentence structuring, we first need to understand the grammatical categories used in NLP.

### A. Parts of Speech (POS)

Parts of Speech classify words based on their grammatical functions.

| Category | Meaning | Examples |
|--------|--------|--------|
| Noun (N) | Names a person, place, thing, or idea | Boy, Kathmandu, book |
| Verb (V) | Represents an action or state | Eat, run, is |
| Adjective (ADJ) | Describes a noun | Beautiful, intelligent |
| Adverb (ADV) | Modifies a verb, adjective, or adverb | Quickly, very |
| Pronoun (PRON) | Replaces a noun | He, she, they |
| Determiner (DET) | Specifies a noun | The, a, an |
| Preposition (P) | Expresses relationships | In, on, at |
| Conjunction (CONJ) | Connects words or clauses | And, but, because |

**Example\:**

"The intelligent student studies quickly."

- The → Determiner
- Intelligent → Adjective
- Student → Noun
- Studies → Verb
- Quickly → Adverb

### B. Phrases

A phrase is a group of words that functions as a single grammatical unit within a sentence.

Important types of phrases include\:

**1\. Noun Phrase (NP)**

A group of words centered around a noun.

Examples\:

- The boy
- A beautiful flower
- The intelligent student

Structure\:

$$
NP \rightarrow DET + ADJ + N
$$

**2\. Verb Phrase (VP)**

A group of words centered around a verb.

Examples\:

- Eats an apple
- Is running
- Has completed the assignment

Structure\:

$$
VP \rightarrow V + NP
$$

**3\. Prepositional Phrase (PP)**

A group of words beginning with a preposition.

Examples\:

- In the room
- On the table
- Under the tree

Structure\:

$$
PP \rightarrow P + NP
$$

**4\. Adjective Phrase (AdjP)**

A group of words that describes a noun.

Examples\:

- Very beautiful
- Extremely intelligent
- Quite expensive

**5\. Adverb Phrase (AdvP)**

A group of words that modifies a verb, adjective, or another adverb.

Examples\:

- Very quickly
- Quite slowly
- Extremely carefully

## 1.3 Basic Sentence Patterns

English sentences generally follow several common grammatical patterns.

| Pattern | Structure | Example |
|--------|--------|--------|
| Subject + Verb | S + V | Birds fly. |
| Subject + Verb + Object | S + V + O | John eats rice. |
| Subject + Verb + Complement | S + V + C | She is happy. |
| Subject + Verb + Indirect Object + Direct Object | S + V + IO + DO | He gave me a book. |
| Subject + Verb + Object + Complement | S + V + O + C | They made him captain. |

Here, S, V, O, and C represent subject, verb, object, and complement.

## 1.4 Types of Sentence Structures

### A. Simple Sentence

Contains one independent clause.

Example: "The student reads a book."

### B. Compound Sentence

Contains two or more independent clauses joined by conjunctions.

Example: "I study NLP, and my friend studies AI."

### C. Complex Sentence

Contains one independent clause and at least one dependent clause.

Example: "I study NLP because I enjoy language processing."

### D. Compound-Complex Sentence

Contains two or more independent clauses and at least one dependent clause.

Example: "I study NLP because I enjoy AI, and my friend studies machine learning."

## 1.5 Why Sentence Structuring is Important in NLP

Sentence structuring helps NLP systems\:

1. **Understand Grammar\:** Identify whether a sentence follows grammatical rules.
2. **Identify Relationships\:** Determine relationships between subjects, verbs, and objects.
3. **Machine Translation\:** Preserve grammatical structure when translating between languages.
4. **Information Extraction\:** Extract meaningful information from sentences.
5. **Question Answering\:** Understand the structure of questions and generate appropriate responses.
6. **Text Summarization\:** Identify important sentence components.
7. **Sentiment Analysis\:** Understand how words relate to one another in a sentence.

---

# 2. Context-Free Grammar (CFG) in NLP

## 2.1 What is Context-Free Grammar?

Context-Free Grammar (CFG) is a formal grammar used to describe the syntactic structure of sentences in a language.

It defines rules that specify how words and groups of words can be combined to form grammatically valid sentences.

In NLP, CFG is used to represent the grammatical structure of natural languages and perform syntactic parsing.

**Simple definition for exams\:**

Context-Free Grammar is a formal system consisting of production rules that describe how a sentence can be generated from a starting symbol through a sequence of grammatical rules.

### Why is it called Context-Free Grammar?

It is called context-free because a non-terminal symbol can be replaced by its production rule regardless of the symbols surrounding it.

For example\:

$$
NP \rightarrow DET + N
$$

Whenever the grammar encounters NP, it can replace it with DET followed by N, regardless of the surrounding sentence.

## 2.2 Components of CFG

A Context-Free Grammar is formally represented as\:

$$
G = (V, \Sigma, R, S)
$$

Where\:

| Component | Meaning | Example |
|--------|--------|--------|
| V | Set of non-terminal symbols | S, NP, VP |
| Σ | Set of terminal symbols | Boy, eats, apple |
| R | Set of production rules | S → NP VP |
| S | Starting symbol | S |

Let's understand each component.

### 1. Non-Terminal Symbols

Non-terminals represent grammatical categories that can be further expanded using production rules.

Examples\:

- S → Sentence
- NP → Noun Phrase
- VP → Verb Phrase
- PP → Prepositional Phrase

They do not directly represent actual words.

### 2. Terminal Symbols

Terminals are the actual words or tokens that appear in the final sentence.

Examples\:

- The
- Boy
- Eats
- Apple

They cannot be further expanded using grammar rules.

### 3. Production Rules

Production rules define how non-terminal symbols can be replaced by other symbols.

Examples\:

$$
S \rightarrow NP\ VP
$$

$$
NP \rightarrow DET\ N
$$

$$
VP \rightarrow V\ NP
$$

These rules define how sentences are constructed.

### 4. Starting Symbol

The starting symbol is the symbol from which the grammar begins generating a sentence.

Usually\:

$$
S = Sentence
$$

Every derivation starts from S.

---

# 3. Working of CFG in NLP

Let's understand how CFG generates a sentence.

Consider\:

**"The boy eats an apple."**

We define the following grammar rules.

| Production rule | Explanation |
|--------|--------|
| S → NP VP | Sentence consists of noun phrase and verb phrase |
| NP → DET N | Noun phrase consists of determiner and noun |
| VP → V NP | Verb phrase consists of verb and noun phrase |
| DET → the | Determiner |
| DET → an | Determiner |
| N → boy | Noun |
| N → apple | Noun |
| V → eats | Verb |

### Step-by-step sentence generation

We begin with the starting symbol S.

**Step 1\:**

$$
S \rightarrow NP\ VP
$$

**Step 2\:**

Expand NP and VP\:

$$
NP \rightarrow DET\ N
$$

$$
VP \rightarrow V\ NP
$$

Therefore\:

$$
S \Rightarrow NP\ VP
$$

$$
\Rightarrow DET\ N\ V\ NP
$$

**Step 3\:**

Expand the second NP\:

$$
\Rightarrow DET\ N\ V\ DET\ N
$$

**Step 4\:**

Replace non-terminals with actual words\:

$$
\Rightarrow the\ boy\ eats\ an\ apple
$$

(Final sentence generated)

"The boy eats an apple."

This process is called **derivation**\.

## 3.1 Parse Tree in CFG

A parse tree is a tree representation showing how a sentence is generated using grammar production rules.

It represents the hierarchical grammatical relationships between words and phrases.

For our example\:

"The boy eats an apple."

## CFG Parse Tree

**S**

**NP**

DET

**The**

N

**boy**

**VP**

V

**eats**

**NP**

DET

**an**

N

**apple**

Each parent node expands into its child grammatical components.

The parse tree shows\:

- S is the root node.
- NP and VP are children of S.
- NP contains DET and N.
- VP contains V and another NP.
- The leaf nodes contain actual words.

**Important\:** A parse tree represents the syntactic structure of a sentence, not necessarily its complete meaning.

---

# 4. Types of Derivation in CFG

There are two main ways of generating sentences using production rules.

## 4.1 Leftmost Derivation

In leftmost derivation, the leftmost non-terminal symbol is expanded first at every step.

Example\:

$$
S \rightarrow NP\ VP
$$

$$
\Rightarrow DET\ N\ VP
$$

$$
\Rightarrow the\ N\ VP
$$

$$
\Rightarrow the\ boy\ VP
$$

$$
\Rightarrow the\ boy\ V\ NP
$$

$$
\Rightarrow the\ boy\ eats\ NP
$$

$$
\Rightarrow the\ boy\ eats\ DET\ N
$$

$$
\Rightarrow the\ boy\ eats\ an\ apple
$$

## 4.2 Rightmost Derivation

In rightmost derivation, the rightmost non-terminal symbol is expanded first at every step.

Example\:

$$
S \rightarrow NP\ VP
$$

$$
\Rightarrow NP\ V\ NP
$$

$$
\Rightarrow NP\ V\ DET\ N
$$

$$
\Rightarrow NP\ V\ DET\ apple
$$

$$
\Rightarrow NP\ eats\ DET\ apple
$$

$$
\Rightarrow NP\ eats\ an\ apple
$$

$$
\Rightarrow DET\ N\ eats\ an\ apple
$$

$$
\Rightarrow the\ boy\ eats\ an\ apple
$$

### Difference between leftmost and rightmost derivation

| Leftmost derivation | Rightmost derivation |
|--------|--------|
| Expands leftmost non-terminal first. | Expands rightmost non-terminal first. |
| Processes non-terminals from left to right. | Processes non-terminals from right to left. |
| Uses leftmost expansion at each step. | Uses rightmost expansion at each step. |
| Can generate the same sentence as rightmost derivation. | Can generate the same sentence as leftmost derivation. |

---

# 5. Ambiguity in CFG

Ambiguity is an important concept in NLP.

A grammar is ambiguous if a sentence can have more than one distinct parse tree or more than one distinct structural interpretation under that grammar.

In natural languages, ambiguity occurs when a sentence has multiple possible interpretations.

**Example\:**

"I saw a man with a telescope."

This sentence has two possible meanings\:

1. I used a telescope to see a man.
2. I saw a man who was carrying a telescope.

**Interpretation 1: Telescope is used for seeing**

**I used a telescope.**

The prepositional phrase "with a telescope" is associated with the verb phrase.

**Interpretation 2: Man has a telescope**

**The man has a telescope.**

The prepositional phrase "with a telescope" is associated with the noun phrase "a man".

### Types of ambiguity

**1\. Lexical Ambiguity**

Occurs when a word has multiple meanings.

Example: "He went to the bank."

Bank may mean\:

- Financial institution.
- Riverbank.

**2\. Syntactic Ambiguity**

Occurs when a sentence has multiple possible grammatical structures.

Example: "I saw the girl with binoculars."

The phrase "with binoculars" can modify the action or the girl.

**3\. Semantic Ambiguity**

Occurs when a sentence has multiple possible interpretations of meaning, even if its grammatical structure is clear.

Example: "Every student read a book."

This could mean\:

- All students read the same book.
- Each student read a different book.

### Why is ambiguity a problem in NLP?

- Makes sentence interpretation difficult.
- Creates challenges in machine translation.
- Affects information extraction.
- Reduces the accuracy of question-answering systems.
- Makes syntactic parsing more complex.

NLP systems use contextual information, statistical models, and semantic analysis to resolve ambiguity.

---

# 6. Normal Forms of CFG

Normal forms are standardized representations of CFG production rules.

They simplify grammar structures and make parsing algorithms easier to implement.

Two important normal forms are\:

## 6.1 Chomsky Normal Form (CNF)

A CFG is in Chomsky Normal Form when its production rules have one of the following forms\:

$$
A \rightarrow BC
$$

or

$$
A \rightarrow a
$$

Where\:

- A, B, C are non-terminal symbols.
- a is a terminal symbol.

The start symbol may also produce ε (empty string) under certain conditions.

**Examples\:**

Valid CNF rules\:

$$
S \rightarrow NP\ VP
$$

$$
NP \rightarrow DET\ N
$$

$$
N \rightarrow boy
$$

Invalid CNF rules\:

$$
A \rightarrow BCD
$$

$$
A \rightarrow aB
$$

$$
A \rightarrow BCd
$$

These rules are invalid because they do not follow CNF production formats.

**Advantages of CNF\:**

- Simplifies grammar representation.
- Useful in the CYK parsing algorithm.
- Makes theoretical analysis of CFG easier.
- Provides a standardized grammar structure.

## 6.2 Greibach Normal Form (GNF)

A CFG is in Greibach Normal Form when every production rule begins with a terminal symbol, followed by zero or more non-terminal symbols.

General form\:

$$
A \rightarrow a\alpha
$$

Where\:

- A is a non-terminal.
- a is a terminal.
- α is a sequence of zero or more non-terminals.

Examples\:

$$
S \rightarrow aAB
$$

$$
A \rightarrow bB
$$

$$
B \rightarrow c
$$

**Advantages of GNF\:**

- Every derivation step introduces a terminal.
- Useful in formal language theory.
- Helps study derivations and parsing properties.

### CNF vs GNF

| CNF | GNF |
|--------|--------|
| A → BC or A → a | A → aα |
| Starts with non-terminals or a terminal alone. | Always starts with a terminal. |
| Commonly used in CYK parsing. | Useful in formal grammar analysis. |
| Limits the right-hand side to two non-terminals or one terminal. | Allows a terminal followed by multiple non-terminals. |

---

# 7. Parsing in NLP

Parsing is the process of analyzing a sentence to determine its grammatical structure according to a grammar.

It identifies how words are grouped into phrases and how those phrases relate to one another.

There are two major parsing approaches.

## 7.1 Top-Down Parsing

Top-down parsing starts from the starting symbol (S) and attempts to generate the input sentence by applying grammar rules.

It works from the root of the parse tree toward the leaf nodes.

**Example\:**

Sentence: "The boy eats rice."

Starting symbol\:

$$
S
$$

Apply rules\:

$$
S \rightarrow NP\ VP
$$

$$
NP \rightarrow DET\ N
$$

$$
VP \rightarrow V\ NP
$$

Finally, match the generated terminals with the input words.

**Top-down parsing**

Start: S

Expand: NP + VP

Expand phrases into words

Match input sentence

**Advantages\:**

- Easy to understand and implement.
- Begins with the overall sentence structure.
- Useful for grammars with clear production rules.

**Disadvantages\:**

- May explore unnecessary grammar rules.
- Can suffer from infinite recursion with left-recursive grammars.
- May require backtracking.

## 7.2 Bottom-Up Parsing

Bottom-up parsing starts from the actual words of the input sentence and combines them into larger grammatical structures until it reaches the starting symbol S.

It works from the leaf nodes toward the root of the parse tree.

Example\:

Sentence: "The boy eats rice."

Start with words\:

$$
The,\ boy,\ eats,\ rice
$$

Identify grammatical categories\:

$$
DET,\ N,\ V,\ N
$$

Combine them\:

$$
DET+N \rightarrow NP
$$

$$
V+NP \rightarrow VP
$$

Finally\:

$$
NP+VP \rightarrow S
$$

**Bottom-up parsing**

Input words

Identify grammatical categories

Combine into phrases

Generate complete sentence (S)

**Advantages\:**

- Uses actual input words.
- Can handle a wide range of grammar structures.
- Does not need to predict the entire structure before examining the input.

**Disadvantages\:**

- May generate many possible combinations.
- Can be computationally expensive.
- May require additional mechanisms to resolve ambiguity.

### Top-Down vs Bottom-Up Parsing

| Top-Down | Bottom-Up |
|--------|--------|
| Starts from S. | Starts from input words. |
| Moves from root to leaves. | Moves from leaves to root. |
| Applies grammar rules to predict structure. | Combines words into grammatical structures. |
| May generate unnecessary structures. | May generate unnecessary combinations. |
| Example: Recursive descent parser. | Example: Shift-reduce parser. |

---

# 8. Parsing Algorithms Used with CFG

Several algorithms are used to parse sentences based on grammatical rules.

### 8.1 CYK Algorithm (Cocke–Younger–Kasami)

CYK is a bottom-up dynamic programming parsing algorithm used to determine whether a given sentence can be generated by a CFG in Chomsky Normal Form.

**Working\:**

1. Convert grammar into CNF.
2. Divide the sentence into individual words.
3. Determine which non-terminals can generate each word.
4. Combine adjacent substrings using grammar rules.
5. Continue until the entire sentence is covered.
6. If the starting symbol S generates the complete sentence, the sentence is accepted by the grammar.

**Advantages\:**

- Efficient dynamic programming approach.
- Can determine whether a sentence belongs to a grammar.
- Can construct parse trees.

**Time complexity\:**

$$
O(n^3 |G|)
$$

Here, n is the number of words in the sentence and &#124;G&#124; represents grammar size.

### 8.2 Recursive Descent Parsing

Recursive descent parsing is a top-down parsing method in which each non-terminal is implemented as a recursive procedure.

For example\:

- Sentence parser calls NP parser.
- Sentence parser calls VP parser.
- NP parser identifies determiners and nouns.
- VP parser identifies verbs and other phrases.

It is relatively simple but can face problems with left recursion.

### 8.3 Shift-Reduce Parsing

Shift-reduce parsing is a bottom-up parsing technique that uses a stack to construct grammatical structures.

It performs four main operations\:

| Operation | Meaning |
|--------|--------|
| Shift | Move the next input word onto the stack. |
| Reduce | Replace symbols on the stack with a non-terminal using a grammar rule. |
| Accept | Successfully parse the complete sentence. |
| Error | Parsing cannot proceed using the available rules. |

Example\:

For "The boy"\:

1. Shift `The`\.
2. Reduce `The` to DET.
3. Shift `boy`\.
4. Reduce `boy` to N.
5. Reduce DET N to NP.

---

# 9. CFG Implementation in Python (NLP)

We can implement a simple CFG using the NLTK (Natural Language Toolkit) library.

NLTK provides tools for natural language processing, including grammar definition and parsing.

### Step 1: Install NLTK

```bash
pip install nltk
```

### Step 2: Define CFG

```python
import nltk

grammar = nltk.CFG.fromstring("""
    S -> NP VP

    NP -> DET N
    VP -> V NP

    DET -> 'the' | 'an'
    N -> 'boy' | 'apple'
    V -> 'eats'
""")
```

Here, we define the production rules for our grammar.

### Step 3: Create a parser

```python
parser = nltk.ChartParser(grammar)
```

ChartParser uses a chart-based parsing approach to find valid grammatical structures.

### Step 4: Parse a sentence

```python
sentence = "the boy eats an apple"

tokens = sentence.split()

for tree in parser.parse(tokens):
    tree.pretty_print()
```

Output\:

```text
              S
             / \
           NP   VP
          / \   / \
        DET  N  V  NP
         |   |  |  / \
        the boy eats DET N
                    |   |
                    an apple
```

This demonstrates how a CFG can analyze the grammatical structure of a sentence.

### Step 5: Check grammatical validity

```python
sentence1 = "the boy eats an apple"
sentence2 = "boy the apple eats an"

def check_sentence(sentence):
    tokens = sentence.split()

    parses = list(parser.parse(tokens))

    if parses:
        print("Grammatically accepted")
    else:
        print("Not accepted by grammar")

check_sentence(sentence1)
check_sentence(sentence2)
```

The first sentence is accepted by our grammar, while the second is rejected.

**Important\:** CFG only checks whether a sentence follows the rules we defined. It does not guarantee that the sentence is semantically meaningful or that the grammar covers every valid English sentence.

---

# 10. Applications of CFG in NLP

CFG is useful in several NLP applications\:

1. **Syntactic Parsing\:** Determines the grammatical structure of sentences.
2. **Machine Translation\:** Helps analyze and generate grammatical sentence structures.
3. **Grammar Checking\:** Identifies sentences that do not follow defined grammatical rules.
4. **Question Answering\:** Helps identify relationships between words and phrases.
5. **Speech Recognition\:** Can provide grammatical constraints to help analyze recognized word sequences.
6. **Information Extraction\:** Identifies subjects, objects, and other grammatical components.
7. **Natural Language Generation\:** Helps generate sentences following grammatical rules.

# 11. Limitations of CFG in NLP

Although CFG is useful, it has several limitations when processing natural languages.

1. **Ambiguity\:** A sentence may have multiple parse trees.
2. **Context Independence\:** CFG rules do not directly account for the broader context or meaning of sentences.
3. **Long-Distance Dependencies\:** Basic CFG does not naturally capture certain complex relationships between distant words.
4. **Agreement Problems\:** Basic CFG may not enforce subject-verb agreement without additional grammar rules.
5. **Complexity\:** Large natural languages require many grammar rules.
6. **Semantic Limitations\:** CFG describes syntax, not the complete meaning of a sentence.

For example\:

"The boys eats an apple."

A basic CFG might accept this sentence if its rules allow `N → boys` and `V → eats`, even though subject-verb agreement is incorrect.

---

# 12. Important Concepts to Remember for Exams

| Concept | Key point |
|--------|--------|
| Sentence Structuring | Organizing words into grammatically meaningful sentences. |
| POS | Classification of words based on grammatical functions. |
| Phrase | Group of words functioning as a grammatical unit. |
| NP | Noun Phrase. |
| VP | Verb Phrase. |
| PP | Prepositional Phrase. |
| CFG | Formal grammar that describes sentence structures using production rules. |
| Non-terminal | Symbol representing a grammatical category. |
| Terminal | Actual word or token. |
| Production Rule | Rule defining how symbols can be expanded. |
| Starting Symbol | Symbol from which derivation begins. |
| Derivation | Process of generating a sentence using grammar rules. |
| Parse Tree | Tree representation of grammatical structure. |
| Ambiguity | Multiple possible structural interpretations. |
| CNF | Chomsky Normal Form. |
| GNF | Greibach Normal Form. |
| Top-Down Parsing | Starts from the starting symbol. |
| Bottom-Up Parsing | Starts from input words. |
| CYK | Dynamic programming parsing algorithm for CNF grammars. |

---

## Final understanding: How everything connects

The relationship between sentence structuring, CFG, and parsing is important\:

**Input Sentence**

"The boy eats an apple."

**POS Tagging**

DET · N · V · DET · N

**CFG Production Rules**

S → NP VP

**Parsing**

Identify grammatical relationships

**Parse Tree**

Hierarchical sentence representation

**The key distinction\:** Sentence structuring describes how words form grammatical sentences; CFG provides formal rules for representing those structures; parsing applies those rules to analyze an actual sentence.

This is the foundation of syntactic analysis in traditional NLP.

---