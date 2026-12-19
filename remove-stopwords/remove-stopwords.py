def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    return [i for i in tokens if i not in stopwords]
    pass