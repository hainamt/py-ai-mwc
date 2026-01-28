import numpy as np
from scipy.stats import norm

def gauss_split_sequence(sequence: list,
                        min_mean_sequence_length: int = 5,
                        min_subsequence_length: int = 3,
                     total_length_percentage: float =0.05,
                        overlap_ratio: float=0.2,
                        min_percentage:float=0.01):
    sequence_length = len(sequence)
    mean_subseq_length = max(min_mean_sequence_length, int(sequence_length * total_length_percentage))
    min_length = max(min_subsequence_length, int(sequence_length * min_percentage))

    effective_stride = mean_subseq_length * (1 - overlap_ratio)
    num_subseqs = max(3, int(np.ceil(sequence_length / effective_stride)))

    x = np.linspace(-2, 2, num_subseqs)
    gaussian_weights = norm.pdf(x)
    gaussian_weights = gaussian_weights / np.max(gaussian_weights)

    max_length = min(sequence_length, int(mean_subseq_length * 2))
    length_variation = max_length - min_length
    subseq_lengths = np.round(min_length + gaussian_weights * length_variation).astype(int)

    start_positions = [0]
    current_pos = 0
    for i in range(num_subseqs - 1):
        stride = max(1, int(subseq_lengths[i] * (1 - overlap_ratio)))
        current_pos += stride
        if current_pos >= sequence_length:
            break
        start_positions.append(current_pos)

    subsequences = []
    for i, start in enumerate(start_positions):
        length = min(subseq_lengths[min(i, len(subseq_lengths)-1)], sequence_length - start)
        if length >= min_length:
            subsequences.append(sequence[start:start+length])

    return subsequences