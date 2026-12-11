from dataclasses import dataclass, field
from enum import IntEnum

from ..domain_models import CodeIntEnum

RHYME_SCHEMA_ALPHABET = "абвгдежзийкл"


class RhymeType(CodeIntEnum):
    CROSS = 0, "перекрестная"
    PAIRED = 1, "парная"
    ENCIRCLING = 2, "охватная"
    COMPLEX = 3, "сложная"
    FREE = 4, "вольная"
    SPORADIC = 5, "спорадическая"
    MONORHYME = 6, "монорим"
    EVEN = 7, "четная"
    ODD = 8, "нечетная"
    DELAYED = 9, "затянутая"
    SLIDING = 10, "скользящая"
    TRIPLE = 11, "тройная"
    QUADRUPLE = 12, "четверная"
    QUINTUPLE = 13, "пятерная"
    REGULAR = 14, "регулярная"
    CHAIN = 15, "цепная"
    NONE = 16, "0"
    UNKNOWN = 17, "неизвестно"


SCHEMALESS_TYPES = [
    RhymeType.MONORHYME,
    RhymeType.FREE,
    RhymeType.NONE,
    RhymeType.SPORADIC,
    RhymeType.FREE,
]


class SpecialRhymeEntry(IntEnum):
    NO_RHYME = -1
    TAUTO = -2
    MONO = -3
    REFRAIN = -4


@dataclass
class RhymeFormula:
    rhyme_type: RhymeType
    formula: list[list[int]] = field(default_factory=list)

    def to_str(self) -> str:
        if self.rhyme_type not in SCHEMALESS_TYPES and self.formula:
            formatted_schema = " ".join(map(format_rhyme_subschema, self.formula))
            return f"{self.rhyme_type.to_str()} : {formatted_schema}"

        else:
            return self.rhyme_type.to_str()


def format_rhyme_subschema(schema: list[int]) -> str:
    letters = []

    for entry in schema:
        match entry:
            case SpecialRhymeEntry.NO_RHYME:
                letters.append("х")
            case SpecialRhymeEntry.TAUTO:
                letters.append("т")
            case SpecialRhymeEntry.MONO:
                letters.append("м")
            case SpecialRhymeEntry.REFRAIN:
                letters.append("р")
            case _:
                letters.append(RHYME_SCHEMA_ALPHABET[entry])

    return "".join(letters)


def schema_letter_to_int(let: str) -> int:
    match let.lower():
        case "х":  # нет рифмы
            return SpecialRhymeEntry.NO_RHYME
        case "т":  # тавторифма
            return SpecialRhymeEntry.TAUTO
        case "м":  # монотонная рифма
            return SpecialRhymeEntry.MONO
        case "р":  # рефрен
            return SpecialRhymeEntry.REFRAIN
        case _:
            return abs(1072 - ord(let))
