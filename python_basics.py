"""Заготовки задач на базовый Python."""

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    vowels = 'aeiouAEIOU'
    answer = 0
    for symbol in data.value:
        if symbol in vowels:
            answer = answer + 1
    return answer


def has_unique_characters(data: TextInput) -> bool:
    text = data.value
    for i in range(len(text)):
        if text[i] in text[i + 1:]:
            return False
    return True


def count_one_bits(data: PositiveIntegerInput) -> int:
    number = data.value
    ones = 0
    while number > 0:
        ones = ones + number % 2
        number = number // 2
    return ones


def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    steps = 0
    while number > 9:
        multiplication = 1
        while number > 0:
            digit = number % 10
            multiplication = multiplication * digit
            number = number // 10
        number = multiplication
        steps += 1
    return steps


def mse(data: VectorPairInput) -> float:
    errors = []
    for i in range(len(data.predicted)):
        difference = int(data.predicted[i]) - int(data.expected[i])
        errors.append(difference ** 2)
    return sum(errors) / len(errors)


def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    factor = 2
    parts = []
    while factor * factor <= number:
        times = 0
        while number % factor == 0:
            number = number // factor
            times += 1
        if times > 1:
            parts.append(f'({factor}**{times})')
        elif times == 1:
            parts.append(f'({factor})')
        factor += 1

    if number > 1:
        parts.append(f'({number})')
    return ''.join(parts)


def pyramid(data: PositiveIntegerInput) -> int | str:
    remaining = data.value
    height = 0
    while remaining > 0:
        height += 1
        remaining -= height * height
    if remaining == 0:
        return height
    return 'It is impossible'


def is_balanced_number(data: PositiveIntegerInput) -> bool:
    text = str(data.value)
    size = (len(text) - 1) // 2
    left_sum = 0
    right_sum = 0
    for digit in text[:size]:
        left_sum += int(digit)
    for digit in text[len(text) - size:]:
        right_sum += int(digit)
    return left_sum == right_sum