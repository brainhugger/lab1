import numpy as np
import numpy_tasks as nt
from grader_contracts.numpy_tasks import (
    MatrixVectorBatchInput, BinarizeInput, MatrixInput, RandomMatrixInput,
    ChessInput, RectangleInput, EllipseInput, TimeSeriesInput, OneHotInput,
)


# 1. Произведение матриц и векторов
def test_sum_prod():
    matrices = np.array([[[1, 0], [0, 1]], [[2, 0], [0, 2]]])
    vectors = np.array([[[1], [2]], [[3], [4]]])
    assert np.array_equal(nt.sum_prod(MatrixVectorBatchInput(matrices, vectors)), [[7], [10]])
    assert np.array_equal(nt.sum_prod(MatrixVectorBatchInput([[[2]]], [[[3]]])), [[6]])


# 2. Бинаризация
def test_binarize():
    matrix = np.array([[0, 0.5, 1]])
    assert np.array_equal(nt.binarize(BinarizeInput(matrix)), [[0, 0, 1]])
    assert np.array_equal(matrix, [[0, 0.5, 1]])
    assert np.array_equal(nt.binarize(BinarizeInput([[-1]], -1)), [[0]])


# 3. Уникальные элементы
def test_unique_elements():
    data = MatrixInput([[3, 1, 3], [2, 1, 2]])
    assert nt.unique_rows(data) == [[1, 3], [1, 2]]
    assert nt.unique_columns(data) == [[2, 3], [1], [2, 3]]
    assert nt.unique_rows(MatrixInput([[7]])) == [[7]]
    assert nt.unique_columns(MatrixInput([[7]])) == [[7]]


# 4. Статистики матрицы
def test_matrix_statistics():
    stats = nt.matrix_statistics(RandomMatrixInput(2, 3, 5, 0))
    assert np.array_equal(stats.matrix, np.full((2, 3), 5))
    assert np.array_equal(stats.row_means, [5, 5])
    assert np.array_equal(stats.column_means, [5, 5, 5])
    assert np.array_equal(stats.row_variances, [0, 0])
    assert np.array_equal(stats.column_variances, [0, 0, 0])
    stats = nt.matrix_statistics(RandomMatrixInput(2, 3, seed=10))
    assert np.allclose(stats.row_means, stats.matrix.mean(axis=1))
    assert np.allclose(stats.column_variances, stats.matrix.var(axis=0))
    assert np.array_equal(stats.matrix, nt.matrix_statistics(RandomMatrixInput(2, 3, seed=10)).matrix)


# 5. Шахматная матрица
def test_chess():
    assert np.array_equal(nt.chess(ChessInput(3, 4, 0, 1)), [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
    assert np.array_equal(nt.chess(ChessInput(1, 1, 8, 2)), [[8]])


# 6. Прямоугольник и эллипс
def test_draw_shapes():
    red = (255, 0, 0)
    black = (0, 0, 0)
    rectangle = nt.draw_rectangle(RectangleInput(3, 1, 5, 5, red, black))
    assert rectangle.shape == (5, 5, 3)
    assert np.count_nonzero(rectangle[:, :, 0]) == 3
    assert np.array_equal(rectangle[2, 2], red)
    assert np.array_equal(rectangle[0, 0], black)
    assert np.array_equal(nt.draw_rectangle(RectangleInput(1, 1, 1, 1, red, black)), [[red]])
    ellipse = nt.draw_ellipse(EllipseInput(1, 1, 5, 5, red, black))
    assert ellipse.shape == (5, 5, 3)
    assert np.count_nonzero(ellipse[:, :, 0]) == 5
    assert np.array_equal(ellipse[2, 2], red)
    assert np.array_equal(ellipse[0, 0], black)
    assert np.array_equal(nt.draw_ellipse(EllipseInput(1, 1, 1, 1, red, black)), [[red]])


# 7. Временной ряд
def test_analyze_time_series():
    stats = nt.analyze_time_series(TimeSeriesInput([1, 3, 1, 4, 2], 2))
    assert np.array_equal(stats.local_maxima_indices, [1, 3])
    assert np.array_equal(stats.local_minima_indices, [2])
    assert np.allclose(stats.moving_average, [2, 2, 2.5, 3])
    assert np.isclose(stats.mean, 2.2)
    assert np.isclose(stats.variance, 1.36)
    assert np.isclose(stats.std, np.sqrt(1.36))
    stats = nt.analyze_time_series(TimeSeriesInput([5], 1))
    assert len(stats.local_maxima_indices) == 0
    assert len(stats.local_minima_indices) == 0
    assert np.array_equal(stats.moving_average, [5])
    stats = nt.analyze_time_series(TimeSeriesInput([2, 2, 2], 3))
    assert len(stats.local_maxima_indices) == len(stats.local_minima_indices) == 0
    assert np.array_equal(stats.moving_average, [2])


# 8. One-hot encoding
def test_one_hot():
    assert np.array_equal(nt.one_hot(OneHotInput([0, 2, 3, 0])), [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
    assert np.array_equal(nt.one_hot(OneHotInput([1], 4)), [[0, 1, 0, 0]])
    assert nt.one_hot(OneHotInput([], 3)).shape == (0, 3)
    assert np.array_equal(nt.one_hot(OneHotInput([0])), [[1]])
