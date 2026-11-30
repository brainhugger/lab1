import matplotlib.pyplot as plt
import numpy as np
from numpy_tasks import matrix_statistics
from grader_contracts.numpy_tasks import RandomMatrixInput


def show_histograms():
    data = RandomMatrixInput(4, 5, mean=2, std=1, seed=17)
    matrix = matrix_statistics(data).matrix
    bins = np.histogram_bin_edges(matrix, bins=6)

    plt.figure()
    for i in range(data.rows):
        plt.hist(matrix[i], bins=bins, alpha=0.5, label=f'Строка {i + 1}')
    plt.title('Значения в строках')
    plt.xlabel('Значение')
    plt.ylabel('Частота')
    plt.legend()

    plt.figure()
    for i in range(data.columns):
        plt.hist(matrix[:, i], bins=bins, alpha=0.5, label=f'Столбец {i + 1}')
    plt.title('Значения в столбцах')
    plt.xlabel('Значение')
    plt.ylabel('Частота')
    plt.legend()
    plt.show()

show_histograms()