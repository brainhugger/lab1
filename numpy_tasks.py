import numpy as np
from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices = np.asarray(data.matrices)
    vectors = np.asarray(data.vectors)
    size = matrices.shape[1]
    result = np.zeros((size, 1), dtype=np.result_type(matrices, vectors))
    for i in range(len(matrices)):
        column = vectors[i].reshape(-1, 1)
        product = np.matmul(matrices[i], column)
        result = result + product
    return result


def binarize(data: BinarizeInput) -> np.ndarray:
    matrix = np.asarray(data.matrix)
    result = np.zeros(matrix.shape, dtype=int)
    result[matrix > data.threshold] = 1
    return result


def unique_rows(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    answer = []
    for i in range(matrix.shape[0]):
        values = np.unique(matrix[i])
        answer.append(values.tolist())
    return answer


def unique_columns(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    answer = []
    for column in matrix.T:
        values = np.unique(column)
        answer.append(values.tolist())
    return answer


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    generator = np.random.default_rng(data.seed)
    matrix = generator.normal(data.mean, data.std, (data.rows, data.columns))
    row_means = matrix.mean(axis=1)
    column_means = matrix.mean(axis=0)
    row_variances = matrix.var(axis=1)
    column_variances = matrix.var(axis=0)
    return MatrixStatistics(matrix, row_means, column_means,
                            row_variances, column_variances)


def chess(data: ChessInput) -> np.ndarray:
    board = np.zeros((data.rows, data.columns))
    for i in range(data.rows):
        if i % 2 == 0:
            board[i, ::2] = data.first
            board[i, 1::2] = data.second
        else:
            board[i, ::2] = data.second
            board[i, 1::2] = data.first
    return board


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    image = np.zeros((data.image_height, data.image_width, 3), dtype=np.uint8)
    image[:] = data.background_color
    left = (data.image_width - data.width) // 2
    top = (data.image_height - data.height) // 2
    right = left + data.width
    bottom = top + data.height
    left = max(0, left)
    top = max(0, top)
    right = min(data.image_width, right)
    bottom = min(data.image_height, bottom)
    image[top:bottom, left:right] = data.shape_color
    return image


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    image = np.zeros((data.image_height, data.image_width, 3), dtype=np.uint8)
    image[:] = data.background_color
    center_x = (data.image_width - 1) / 2
    center_y = (data.image_height - 1) / 2
    for y in range(data.image_height):
        for x in range(data.image_width):
            horizontal = (x - center_x) / data.semi_axis_x
            vertical = (y - center_y) / data.semi_axis_y
            if horizontal ** 2 + vertical ** 2 <= 1:
                image[y, x] = data.shape_color
    return image


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    series = np.asarray(data.values, dtype=float)
    peaks = []
    valleys = []
    averages = []
    for i in range(1, len(series) - 1):
        previous = series[i - 1]
        current = series[i]
        following = series[i + 1]
        if previous < current and following < current:
            peaks.append(i)
        elif previous > current and following > current:
            valleys.append(i)
    for end in range(data.window, len(series) + 1):
        part = series[end - data.window:end]
        averages.append(part.mean())
    return TimeSeriesStatistics(
        float(series.mean()), float(series.var()), float(series.std()),
        np.array(peaks, dtype=int), np.array(valleys, dtype=int),
        np.array(averages, dtype=float),
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    labels = np.asarray(data.labels, dtype=int)
    count = data.class_count
    if count is None:
        count = 0
        for label in labels:
            if label >= count:
                count = int(label) + 1
    answer = np.zeros((len(labels), count), dtype=int)
    for i in range(len(labels)):
        column = labels[i]
        answer[i, column] = 1
    return answer
