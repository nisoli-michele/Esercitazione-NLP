"""
Tokenizzatore flessibile per l'italiano.

Permette di scegliere fra tre backend di tokenizzazione:
- "nltk": tokenizzazione sintattica con NLTK (word_tokenize, italiano)
- "spacy": tokenizzazione linguistica con SpaCy (it_core_news_lg)
- "bert": tokenizzazione sub-word WordPiece (dbmdz/bert-base-italian-cased)

In tutti i casi il testo viene normalizzato in minuscolo. Il mantenimento
della punteggiatura e (per SpaCy) il filtro sui POS tag da mantenere sono
parametrici.
"""

import string
from typing import Optional

BackendName = str  # "nltk" | "spacy" | "bert"


class Tokenizer:
    """Tokenizzatore configurabile per testo in italiano."""

    def __init__(
        self,
        backend: BackendName = "nltk",
        keep_punctuation: bool = False,
        pos_to_keep: Optional[list[str]] = None,
        lemmatize: bool = False,
        spacy_model: str = "it_core_news_lg",
        bert_model: str = "dbmdz/bert-base-italian-cased",
    ):
        """
        Args:
            backend: uno fra "nltk", "spacy", "bert".
            keep_punctuation: se False, i token di sola punteggiatura vengono scartati.
            pos_to_keep: usato solo con backend "spacy". Se valorizzato, mantiene
                solo i token il cui POS tag (token.pos_) è nella lista
                (es. ["NOUN", "VERB", "ADJ"]). Se None, non applica alcun filtro.
            lemmatize: usato solo con backend "spacy". Se True, restituisce il
                lemma (token.lemma_) al posto della forma di superficie.
            spacy_model: nome del modello SpaCy da caricare (backend "spacy").
            bert_model: nome del modello Hugging Face da caricare (backend "bert").
        """
        if backend not in ("nltk", "spacy", "bert"):
            raise ValueError(f"Backend non supportato: {backend}")

        self.backend = backend
        self.keep_punctuation = keep_punctuation
        self.pos_to_keep = set(pos_to_keep) if pos_to_keep else None
        self.lemmatize = lemmatize

        self._nlp = None
        self._bert_tokenizer = None

        if backend == "spacy":
            import spacy
            self._nlp = spacy.load(spacy_model)
        elif backend == "bert":
            from transformers import AutoTokenizer
            self._bert_tokenizer = AutoTokenizer.from_pretrained(bert_model)

    def tokenize(self, text: str) -> list[str]:
        """Tokenizza il testo secondo il backend configurato."""
        text = text.lower()

        if self.backend == "nltk":
            return self._tokenize_nltk(text)
        elif self.backend == "spacy":
            return self._tokenize_spacy(text)
        else:
            return self._tokenize_bert(text)

    def _tokenize_nltk(self, text: str) -> list[str]:
        from nltk.tokenize import word_tokenize

        tokens = word_tokenize(text, language="italian")
        tokens = [part for t in tokens for part in self._split_elisions(t)]
        if not self.keep_punctuation:
            tokens = [t for t in tokens if t not in string.punctuation]
        return tokens

    @staticmethod
    def _split_elisions(token: str) -> list[str]:
        """Separa le elisioni italiane (es. "nell'aria" -> "nell", "aria"),
        che NLTK non gestisce nativamente."""
        if "'" not in token:
            return [token]

        idx = token.index("'")
        left, right = token[:idx], token[idx + 1 :]
        return [part for part in (left, right) if part]

    def _tokenize_spacy(self, text: str) -> list[str]:
        doc = self._nlp(text)

        tokens = doc
        if not self.keep_punctuation:
            tokens = [t for t in tokens if not t.is_punct]
        if self.pos_to_keep is not None:
            tokens = [t for t in tokens if t.pos_ in self.pos_to_keep]

        if self.lemmatize:
            return [t.lemma_.lower() for t in tokens]
        return [t.text for t in tokens]

    def _tokenize_bert(self, text: str) -> list[str]:
        tokens = self._bert_tokenizer.tokenize(text)
        if not self.keep_punctuation:
            tokens = [t for t in tokens if t not in string.punctuation]
        return tokens
