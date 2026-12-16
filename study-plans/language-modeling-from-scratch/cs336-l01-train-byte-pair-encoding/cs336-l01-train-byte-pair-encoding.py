def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    if vocab_size <= 256 or not corpus:
        return {"vocab": [], "merges": []}

    # Map every token ID to its raw UTF-8 byte sequence
    token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    sequences: list[list[int]] = [list(text.encode("utf-8")) for text in corpus]

    vocab: list[list] = []
    merges: list[list[int]] = []

    for new_id in range(256, vocab_size):
        pair_counts: dict[tuple[int, int], int] = {}
        for seq in sequences:
            for pair in zip(seq, seq[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        if not pair_counts:
            break

        # Highest frequency wins; ties break by lexicographically greater left bytes, then right bytes
        best_pair = max(
            pair_counts,
            key=lambda p: (pair_counts[p], token_bytes[p[0]], token_bytes[p[1]]),
        )
        left_id, right_id = best_pair
        merged_bytes = token_bytes[left_id] + token_bytes[right_id]

        token_bytes[new_id] = merged_bytes
        vocab.append([new_id, list(merged_bytes)])
        merges.append([left_id, right_id, new_id])

        # Replace non-overlapping occurrences from left to right within each string
        updated_sequences: list[list[int]] = []
        for seq in sequences:
            new_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            updated_sequences.append(new_seq)
        sequences = updated_sequences

    return {"vocab": vocab, "merges": merges}