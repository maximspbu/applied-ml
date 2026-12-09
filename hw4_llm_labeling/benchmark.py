"""The routing benchmark and output contract shared by local and hosted experiments."""

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

LABELS = ("billing", "cancel", "shipment", "item", "account")
LABEL_PATTERN = "|".join(LABELS)
EN = """Route each online store support message by what the customer is asking for.
billing: payment, charge, receipt or an already approved refund.
cancel: cancel or remove an order or return an unwanted item.
shipment: location, receipt or delivery details of a parcel.
item: product question, wrong, missing, incomplete or faulty item.
account: profile access or login, registration or stored profile details."""
RU = """Определи категорию обращения в поддержку интернет-магазина по просьбе клиента.
billing: оплата, списание, чек или уже одобренный возврат денег.
cancel: отменить заказ или позицию либо вернуть товар, который больше не нужен.
shipment: местоположение, получение или параметры доставки посылки.
item: вопрос о товаре, неверный, отсутствующий, неполный или неисправный товар.
account: доступ к профилю или вход, регистрация или данные, сохранённые в профиле."""
EN_OUTPUT = (
    "Explain your decision in one short Russian sentence, then print 'Label: ' "
    "followed by one label on a new line."
)
RU_OUTPUT = (
    "Объясни решение одним коротким предложением по-русски, затем с новой строки "
    "напечатай 'Label: ' и одну метку."
)
MINIMAL_OUTPUT = (
    "Use the shortest answer that completes the task. Return a single exact label with no explanation."
)


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    label: str
    text: str


def read_examples(path: Path) -> dict[str, list[Example]]:
    with path.open(encoding="utf-8", newline="") as file:
        examples = [Example(**row) for row in csv.DictReader(file, delimiter="\t")]
    assert len({example.id for example in examples}) == len(examples)
    assert len({example.text for example in examples}) == len(examples)
    splits = {
        name: [example for example in examples if example.split == name] for name in ("train", "dev", "test")
    }
    assert sum(map(len, splits.values())) == len(examples)
    for name, examples in splits.items():
        assert all(example.label in LABELS for example in examples)
        random.Random(42).shuffle(examples)
        assert set(example.label for example in examples) == set(LABELS), name
    return splits


def parse_one(response: str) -> str:
    pattern = rf"(?im)^(?:\s*\*{{0,2}}label\s*:\s*\*{{0,2}}\s*)?({LABEL_PATTERN})[ .*]*$"
    lines = re.findall(pattern, response.strip())
    return lines[-1].lower() if lines else "invalid"
