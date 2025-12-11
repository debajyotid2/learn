# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "polars==1.31.0",
#     "nltk==3.9.1",
#     "wordcloud",
# ]
# ///

import marimo

__generated_with = "0.16.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Querying Dataframes with SQL

    Author: [Deb Debnath](https://github.com/debajyotid2)
    """
    )
    return


@app.cell(hide_code=True)
def _():
    import string
    import nltk
    import polars as pl
    return nltk, string


@app.cell
def _():
    corpus = """
    "You are old, Father William," the young man said,
    "And your hair has become very white;
    And yet you incessantly stand on your head —
    Do you think, at your age, it is right?"

    "In my youth," Father William replied to his son,
    "I feared it might injure the brain;
    But, now that I'm perfectly sure I have none,
    Why, I do it again and again."

    "You are old," said the youth, "as I mentioned before,
    And have grown most uncommonly fat;
    Yet you turned a back-somersault in at the door —
    Pray, what is the reason of that?"

    "In my youth," said the sage, as he shook his grey locks,
    "I kept all my limbs very supple
    By the use of this ointment — one shilling the box —
    Allow me to sell you a couple?"

    "You are old," said the youth, "and your jaws are too weak
    For anything tougher than suet;
    Yet you finished the goose, with the bones and the beak —
    Pray, how did you manage to do it?"

    "In my youth," said his father, "I took to the law
    And argued each case with my wife;
    And the muscular strength, which it gave to my jaw,
    Has lasted the rest of my life."

    "You are old," said the youth, "one would hardly suppose
    That your eye was as steady as ever;
    Yet you balanced an eel on the end of your nose —
    What made you so awfully clever?"

    "I have answered three questions, and that is enough,"
    Said his father; "don't give yourself airs!
    Do you think I can listen all day to such stuff?
    Be off, or I'll kick you down stairs!"
    """
    return (corpus,)


@app.cell
def _(nltk):
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except:
        nltk.download("averaged_perceptron_tagger_eng")
    try:
        nltk.data.find("chunkers/maxent_ne_chunker_tab")
    except LookupError:
        nltk.download("maxent_ne_chunker_tab")
    try:
        nltk.data.find("corpora/words")
    except LookupError:
        nltk.download("words")
    return


@app.cell
def _(nltk, string):
    punctuation = set(string.punctuation)
    stop_words = set(nltk.corpus.stopwords.words("english"))
    return punctuation, stop_words


@app.cell
def _(corpus, nltk):
    sentences = nltk.tokenize.sent_tokenize(corpus)
    return (sentences,)


@app.cell
def _():
    pos_category_map = {
        "NN": "Noun",
        "NNS": "Noun",
        "NNP": "Noun",
        "NNPS": "Noun",
        "PRP": "Pronoun",
        "PRP$": "Pronoun",
        "VB": "Verb",
        "VBD": "Verb",
        "VBG": "Verb",
        "VBN": "Verb",
        "VBP": "Verb",
        "VBZ": "Verb",
        "JJ": "Adjective",
        "JJR": "Adjective",
        "JJS": "Adjective",
        "RB": "Adverb",
        "RBR": "Adverb",
        "RBS": "Adverb",
        "IN": "Preposition",
        "DT": "Determiner",
        "CC": "Conjunction",
        "CD": "Cardinal Digit",
        "MD": "Modal",
        "EX": "Existential there",
        "FW": "Foreign Word",
        "LS": "List Item Marker",
        "PDT": "Predeterminer",
        "POS": "Possessive Ending",
        "RP": "Particle",
        "SYM": "Symbol",
        "TO": "to",
        "UH": "Interjection",
        "WDT": "Wh-determiner",
        "WP": "Wh-pronoun",
        "WP$": "Possessive wh-pronoun",
        "WRB": "Wh-adverb",
        ".": "Punctuation",
        ",": "Punctuation",
        ":": "Punctuation",
        "(": "Punctuation",
        ")": "Punctuation",
        "``": "Punctuation",
        "''": "Punctuation",
        "$": "Punctuation",
        "#": "Punctuation",
    }
    return (pos_category_map,)


@app.cell
def _(nltk, pos_category_map, punctuation, sentences, stop_words):
    all_tokens_data = []
    for idx, sentence in enumerate(sentences):
        raw_word_tokens = nltk.tokenize.word_tokenize(sentence)
        word_count = len(raw_word_tokens)

        pos_tagged_word_tokens = nltk.pos_tag(raw_word_tokens)

        named_entities = {}
        ne_tree = nltk.ne_chunk(pos_tagged_word_tokens)
        curr_word_idx = 0

        for ent in ne_tree:
            if isinstance(ent, nltk.tree.Tree):
                ent_type = ent.label()
                ent_words = [word for word, _ in ent.leaves()]
                ent_text = " ".join(ent_words)
                for i, word in enumerate(ent_words):
                    named_entities[curr_word_idx + i] = ent_type, ent_text
                curr_word_idx += len(ent_words)
            else:
                curr_word_idx += 1

        for word_idx, (orig_word, pos_tag) in enumerate(pos_tagged_word_tokens):
            word_clean = "".join(c for c in word.lower() if c not in punctuation)
            if word_clean in stop_words:
                word_clean = ""
            pos_category = pos_category_map.get(pos_tag, "Other")
            ent_type, ent_text = named_entities.get(word_idx, (None, None))
            all_tokens_data.append(
                dict(
                    sentence_id=idx,
                    sentence_word_count=word_count,
                    token_id_in_sentence=word_idx,
                    original_word=orig_word,
                    cleaned_word=word_clean,
                    is_stopword=orig_word.lower() in stop_words,
                    is_punctuation=orig_word in punctuation,
                    word_length=len(orig_word),
                    pos_tag=pos_tag,
                    pos_category=pos_category,
                    named_entity_type=ent_type,
                    named_entity_full_text=ent_text,
                )
            )
    return (all_tokens_data,)


@app.cell
def _(all_tokens_data):
    all_tokens_data
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # References
    1. https://docs.marimo.io/guides/working_with_data/sql/#example
    2. https://docs.marimo.io/guides/working_with_data/sql/#reference-the-output-of-a-sql-cell
    3. https://docs.pola.rs/user-guide/sql/intro/
    """
    )
    return


@app.cell(hide_code=True)
def _():
    import marimo as mo
    return (mo,)


if __name__ == "__main__":
    app.run()
