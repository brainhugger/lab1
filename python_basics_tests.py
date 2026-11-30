import python_basics as pb
from grader_contracts.python_basics import TextInput, PositiveIntegerInput, VectorPairInput


# 1. Подсчёт гласных
def test_count_vowels():
    assert pb.count_vowels(TextInput('Hello')) == 2
    assert pb.count_vowels(TextInput('AEIOU')) == 5
    assert pb.count_vowels(TextInput('')) == 0
    assert pb.count_vowels(TextInput('xyz')) == 0


# 2. Уникальность символов
def test_has_unique_characters():
    assert pb.has_unique_characters(TextInput('abc'))
    assert not pb.has_unique_characters(TextInput('aba'))
    assert pb.has_unique_characters(TextInput(''))
    assert pb.has_unique_characters(TextInput('aA'))


# 3. Единичные биты
def test_count_one_bits():
    assert pb.count_one_bits(PositiveIntegerInput(7)) == 3
    assert pb.count_one_bits(PositiveIntegerInput(8)) == 1
    assert pb.count_one_bits(PositiveIntegerInput(1)) == 1


# 4. Мультипликативная устойчивость
def test_multiplicative_persistence():
    assert pb.multiplicative_persistence(PositiveIntegerInput(39)) == 3
    assert pb.multiplicative_persistence(PositiveIntegerInput(4)) == 0
    assert pb.multiplicative_persistence(PositiveIntegerInput(999)) == 4
    assert pb.multiplicative_persistence(PositiveIntegerInput(10)) == 1


# 5. Средняя квадратичная ошибка
def test_mse():
    assert pb.mse(VectorPairInput([1, 2], [3, 2])) == 2
    assert pb.mse(VectorPairInput([1], [1])) == 0
    assert pb.mse(VectorPairInput([-2], [1])) == 9


# 6. Простые множители
def test_prime_factorization():
    assert pb.prime_factorization(PositiveIntegerInput(86240)) == '(2**5)(5)(7**2)(11)'
    assert pb.prime_factorization(PositiveIntegerInput(13)) == '(13)'
    assert pb.prime_factorization(PositiveIntegerInput(1)) == ''
    assert pb.prime_factorization(PositiveIntegerInput(49)) == '(7**2)'


# 7. Пирамида
def test_pyramid():
    assert pb.pyramid(PositiveIntegerInput(14)) == 3
    assert pb.pyramid(PositiveIntegerInput(1)) == 1
    assert pb.pyramid(PositiveIntegerInput(15)) == 'It is impossible'


# 8. Сбалансированное число
def test_is_balanced_number():
    assert pb.is_balanced_number(PositiveIntegerInput(1234006))
    assert not pb.is_balanced_number(PositiveIntegerInput(123456))
    assert pb.is_balanced_number(PositiveIntegerInput(7))
    assert pb.is_balanced_number(PositiveIntegerInput(12))
    assert pb.is_balanced_number(PositiveIntegerInput(1231))


