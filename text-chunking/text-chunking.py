def text_chunking(tokens: list, chunk_size: int, overlap: int) -> list:
    """
    Returns fixed-size token chunks with the requested overlap.
    """
    step = chunk_size - overlap
    n = len(tokens)
    chunks = []

    start = 0
    while start < n:
        end = start + chunk_size
        chunks.append(tokens[start:end])
        if end >= n:
            break
        start += step

    return chunks