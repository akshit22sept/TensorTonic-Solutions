class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        a = []
        for i in texts:
            for j in i.lower().split(" "):
                a.append(j)
        
        vocab = [self.pad_token,self.unk_token,self.bos_token,self.eos_token] + sorted(set(a))
        self.word_to_id = dict(zip(vocab,range(len(vocab))))
        self.id_to_word = dict(zip(range(len(vocab)),vocab))
        self.vocab_size = len(vocab)
        pass

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        o = []
        if not text:
            return []
        for i in text.lower().split(" "):
            o.append(self.word_to_id.get(i))
        return [i if i else 1  for i in o]
        pass

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        o = []
        for i in ids:
            o.append(self.id_to_word.get(i))
        return " ".join([i if i else self.unk_token  for i in o])
        pass