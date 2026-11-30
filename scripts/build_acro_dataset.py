import argparse
import csv
import logging
import os
import re
import sqlite3
from collections import Counter

from bs4 import BeautifulSoup

from velimir import cyrlat
from velimir.domain_models import InputPoem
from velimir.io import read_poem_xml
from velimir.logger import LoggingSettings
from velimir.nlp import morph_analyzer
from velimir.parsers import parse_input_lines, remove_accent_marks
from velimir.settings import METADATA_TABLE, InputDialect
from web.rnc_url import build_rnc_url

WORD_RE = re.compile(r"[а-яё]+")

DICTIONARY_FILENAME = "acro_dictionary.sqlite"

SCHEMA = """
CREATE TABLE lexeme (
    id        INTEGER PRIMARY KEY,
    lemma     TEXT    NOT NULL,
    frequency INTEGER NOT NULL,
    is_name   INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE form (
    form      TEXT    PRIMARY KEY,
    lexeme_id INTEGER NOT NULL REFERENCES lexeme(id)
) WITHOUT ROWID;

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

TOTAL_TOKENS = "total_tokens"


def normalize_yo(word: str) -> str:
    return word.replace("ё", "е").replace("Ё", "Е")


def extract_first_char(line):
    subbed = re.sub("[^а-яё]", "", line.text.lower())
    return subbed[0] if subbed else ""


def extract_first_letters(xml_str: str) -> str:
    lines, _ = parse_input_lines(xml_str, allow_latin=True)

    if len(lines) < 4:
        return ""

    if len(lines) > 30:
        lines = lines[:30]

    return "".join(map(extract_first_char, lines))


def is_marked_as_acro(genre: str) -> bool:
    return "акростих" in genre.lower()


def build_sequences():
    with open(METADATA_TABLE, "r", encoding="utf8") as csv_file:
        input_reader = csv.DictReader(csv_file, dialect=InputDialect)

        for i, row in enumerate(input_reader):
            if (i + 1) % 100 == 0:
                logging.info("Processing %d poem", i + 1)

            poem = InputPoem.from_row(row)
            xml_str = read_poem_xml(poem.path)
            sequence = extract_first_letters(xml_str)

            if not sequence:
                continue

            yield poem, sequence


def save_sequences(sequences, path: str) -> None:
    cache_directory = os.path.dirname(path)
    if cache_directory:
        os.makedirs(cache_directory, exist_ok=True)

    with open(path, "w", encoding="utf8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "author",
                "path",
                "created",
                "sequence",
                "corpus_url",
                "rnc_marks_as_acro",
            ]
        )

        for poem, sequence in sequences:
            writer.writerow(
                [
                    poem.author,
                    poem.path,
                    poem.created,
                    sequence,
                    build_rnc_url(poem.path),
                    str(is_marked_as_acro(poem.genre_fi)).lower(),
                ]
            )

    logging.info("Saved sequences to %s", path)


def extract_xml_words(xml_str: str):
    soup = BeautifulSoup(xml_str, "xml")

    for text in soup.stripped_strings:
        if cyrlat.detect(text) == cyrlat.DetectionResult.CYRLAT:
            text = cyrlat.fix(text)

        text = remove_accent_marks(text)

        yield from WORD_RE.findall(text.lower())


def build_corpus_forms() -> Counter[str]:
    forms: Counter[str] = Counter()

    with open(METADATA_TABLE, "r", encoding="utf8") as csv_file:
        input_reader = csv.DictReader(csv_file, dialect=InputDialect)

        for i, row in enumerate(input_reader):
            if (i + 1) % 100 == 0:
                logging.info("Building dictionary, processed %d poem", i + 1)

            poem = InputPoem.from_row(row)
            xml_str = read_poem_xml(poem.path)

            forms.update(normalize_yo(word) for word in extract_xml_words(xml_str))

    return forms


def candidate_lemmas(form: str) -> dict[str, float]:
    """Map each known normal form to its best parse score."""
    candidates: dict[str, float] = {}

    for parse in morph_analyzer.parse(form):
        if not parse.is_known:
            continue

        lemma = normalize_yo(parse.normal_form)
        candidates[lemma] = max(candidates.get(lemma, 0.0), parse.score)

    return candidates


def choose_lexemes(
    corpus_forms: Counter[str],
) -> tuple[Counter[str], set[str]]:
    """Count the lexemes and return the ones the analyzer knows.

    A homonym's whole count goes to the reading whose lexeme is more frequent,
    so the frequencies sum up to the number of word occurrences.
    """
    candidates: dict[str, dict[str, float]] = {}
    known_lemmas: set[str] = set()

    for form in corpus_forms:
        lemmas = candidate_lemmas(form)
        candidates[form] = lemmas or {form: 0.0}
        known_lemmas.update(lemmas)

    provisional: Counter[str] = Counter()

    for form, count in corpus_forms.items():
        for lemma in candidates[form]:
            provisional[lemma] += count

    chosen: dict[str, str] = {}

    for form, lemmas in candidates.items():
        if len(lemmas) == 1:
            chosen[form] = next(iter(lemmas))
            continue

        chosen[form] = max(
            lemmas,
            key=lambda lemma: (provisional[lemma], lemmas[lemma], lemma),
        )

    frequencies: Counter[str] = Counter()

    for form, lemma in chosen.items():
        frequencies[lemma] += corpus_forms[form]

    return frequencies, known_lemmas


def passes_threshold(lemma: str, frequency: int, known_lemmas: set[str]) -> bool:
    if len(lemma) >= 5:
        return True

    if len(lemma) == 4:
        return frequency > 20

    if len(lemma) == 3:
        return frequency > 30

    if len(lemma) == 2:
        return frequency > 50 and lemma in known_lemmas

    return False


def is_form_allowed(form: str) -> bool:
    if len(form) < 2:
        return False

    return len(set(form)) > 1 or form == "ее"


def lexeme_forms(lemma: str) -> list[str]:
    """Spell every form of the lemma, or the lemma itself if unknown.

    Every reading contributes: the singular-only reading of «кит» has no
    plural, the ordinary one does.
    """
    forms: list[str] = []
    seen: set[str] = set()

    for parse in morph_analyzer.parse(lemma):
        if not parse.is_known or normalize_yo(parse.normal_form) != lemma:
            continue

        for word in morph_analyzer.get_lexeme(parse):
            form = normalize_yo(word.word)

            if form not in seen:
                seen.add(form)
                forms.append(form)

    return forms or [lemma]


def build_dictionary(
    corpus_forms: Counter[str], connection: sqlite3.Connection
) -> None:
    frequencies, known_lemmas = choose_lexemes(corpus_forms)

    kept = sorted(
        (
            lemma
            for lemma, frequency in frequencies.items()
            if passes_threshold(lemma, frequency, known_lemmas)
        ),
        key=lambda lemma: (-frequencies[lemma], lemma),
    )

    connection.executescript(SCHEMA)

    with connection:
        connection.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            (TOTAL_TOKENS, str(sum(corpus_forms.values()))),
        )

        for lemma in kept:
            cursor = connection.execute(
                "INSERT INTO lexeme (lemma, frequency) VALUES (?, ?)",
                (lemma, frequencies[lemma]),
            )
            lexeme_id = cursor.lastrowid

            for form in lexeme_forms(lemma):
                if not is_form_allowed(form):
                    continue

                connection.execute(
                    "INSERT OR IGNORE INTO form (form, lexeme_id) VALUES (?, ?)",
                    (form, lexeme_id),
                )

    logging.info(
        "Corpus forms: %d, lexemes: %d, kept: %d, dictionary forms: %d",
        len(corpus_forms),
        len(frequencies),
        len(kept),
        connection.execute("SELECT COUNT(*) FROM form").fetchone()[0],
    )


def build_database(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    corpus_forms = build_corpus_forms()

    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")

    try:
        build_dictionary(corpus_forms, connection)
        connection.execute("VACUUM")
        connection.execute("ANALYZE")
    finally:
        connection.close()

    logging.info("Saved dictionary to %s", path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the acrostic searcher datasets from the RNC corpus."
    )
    parser.add_argument("--target", required=True, help="Target directory")
    args = parser.parse_args()

    LoggingSettings.setup()

    build_database(os.path.join(args.target, DICTIONARY_FILENAME))
    save_sequences(build_sequences(), os.path.join(args.target, "rnc_sequences.csv"))


if __name__ == "__main__":
    main()
