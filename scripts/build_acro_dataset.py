import argparse
import csv
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass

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


@dataclass(frozen=True)
class WordInfo:
    frequency: int = 0
    is_name: bool = False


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
        writer.writerow(["author", "path", "created", "sequence", "corpus_url"])

        for poem, sequence in sequences:
            writer.writerow(
                [
                    poem.author,
                    poem.path,
                    poem.created,
                    sequence,
                    build_rnc_url(poem.path),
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


def build_corpus_first_letter_counts(corpus_forms: Counter[str]) -> Counter[str]:
    letter_counts: Counter[str] = Counter()

    for form, count in corpus_forms.items():
        if form:
            letter_counts[form[0]] += count

    return letter_counts


def save_dictionary(path: str, forms: dict[str, WordInfo]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", encoding="utf8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["form", "frequency", "is_name"])

        for form, info in sorted(forms.items()):
            if len(form) == 1:
                continue

            if len(set(form)) == 1 and form != "ее":
                continue

            writer.writerow([form, info.frequency, 1 if info.is_name else 0])

    logging.info("Saved dictionary to %s", path)


def save_char_probabilities(path: str, probabilities: dict[str, float]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", encoding="utf8") as cache_file:
        for char, probability in sorted(probabilities.items()):
            cache_file.write(f"{char}\t{probability!r}\n")

    logging.info("Saved char probabilities to %s", path)


def normalize_corpus_forms(
    corpus_forms: Counter[str],
) -> tuple[Counter[str], set[str]]:
    normalized_forms: Counter[str] = Counter()
    known_normals: set[str] = set()

    for form, count in corpus_forms.items():
        parses = [parse for parse in morph_analyzer.parse(form) if parse.is_known]

        if not parses:
            normalized_forms[form] += count
            continue

        for normal_form in {normalize_yo(parse.normal_form) for parse in parses}:
            normalized_forms[normal_form] += count
            known_normals.add(normal_form)

    return normalized_forms, known_normals


def passes_threshold(form: str, count: int, known_normals: set[str]) -> bool:
    if len(form) >= 5:
        return True

    if len(form) == 4:
        return count > 20

    if len(form) == 3:
        return count > 30

    if len(form) == 2:
        return count > 50 and form in known_normals

    return False


NAME_GRAMMEMES = {"Name", "Surn", "Patr"}


def extract_name_forms() -> set[str]:
    candidates = {
        normalize_yo(word)
        for word, tag, normal_form, *_ in morph_analyzer.dictionary.iter_known_words()
        if tag.grammemes & NAME_GRAMMEMES and len(normal_form) > 2
    }

    forms = {
        form
        for form in candidates
        if (parses := morph_analyzer.parse(form))
        and parses[0].tag.grammemes & NAME_GRAMMEMES
    }

    logging.info(
        "Extracted %d name forms from %d pymorphy candidates",
        len(forms),
        len(candidates),
    )

    return forms


def build_dictionary(corpus_forms: Counter[str]) -> dict[str, WordInfo]:
    normalized_forms, known_normals = normalize_corpus_forms(corpus_forms)

    forms: dict[str, WordInfo] = {}

    for form, count in normalized_forms.items():
        if not passes_threshold(form, count, known_normals):
            continue

        forms[form] = WordInfo(count)

        if form not in known_normals:
            continue

        for parse in morph_analyzer.parse(form):
            if parse.is_known and normalize_yo(parse.normal_form) == form:
                for word in morph_analyzer.get_lexeme(parse):
                    lexeme_form = normalize_yo(word.word)
                    forms.setdefault(lexeme_form, WordInfo(count))

    logging.info(
        "Corpus forms: %d, normalized: %d, after threshold validation: %d",
        len(corpus_forms),
        len(normalized_forms),
        len(forms),
    )

    added_name_forms = 0

    for form in extract_name_forms():
        info = forms.get(form)

        if info is None:
            forms[form] = WordInfo(corpus_forms.get(form, 0), is_name=True)
            added_name_forms += 1
        elif not info.is_name:
            forms[form] = WordInfo(info.frequency, is_name=True)

    logging.info(
        "Added %d name forms, total dictionary forms: %d",
        added_name_forms,
        len(forms),
    )

    return forms


def build_char_probabilities(corpus_forms: Counter[str]) -> dict[str, float]:
    letter_counts = build_corpus_first_letter_counts(corpus_forms)
    total = sum(letter_counts.values())

    if not total:
        raise ValueError("Corpus contains no words")

    probabilities = {
        letter: count / total for letter, count in sorted(letter_counts.items())
    }

    logging.info(
        "Built char probabilities for %d first letters from %d corpus words",
        len(probabilities),
        total,
    )

    return probabilities


def build_acro_data() -> tuple[dict[str, WordInfo], dict[str, float]]:
    corpus_forms = build_corpus_forms()

    forms = build_dictionary(corpus_forms)
    probabilities = build_char_probabilities(corpus_forms)

    return forms, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the acrostic searcher datasets from the RNC corpus."
    )
    parser.add_argument("--target", required=True, help="Target directory")
    args = parser.parse_args()

    LoggingSettings.setup()

    forms, probabilities = build_acro_data()

    save_dictionary(os.path.join(args.target, "acro_dictionary.csv"), forms)
    save_char_probabilities(
        os.path.join(args.target, "acro_char_probabilities.txt"), probabilities
    )
    save_sequences(build_sequences(), os.path.join(args.target, "rnc_sequences.csv"))


if __name__ == "__main__":
    main()
