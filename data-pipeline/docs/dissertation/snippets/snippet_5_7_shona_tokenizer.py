# CODE SNIPPET 5.7 — Custom Shona Tokenizer (F5-TTS Integration)
# Isolated excerpts from sna_f5_tts/tokenizer/shona_tokenizer.py for
# dissertation inclusion.  Each section is separated by a single banner.

# ═══════════════════ Shona Multi-Character Token Inventory ═══════════════════

# Each entry maps to exactly one Shona phoneme.  By tokenising at the
# digraph/trigraph level (rather than per-character) the text–audio alignment
# F5-TTS learns is cleaner from the very first gradient step, and the vocab
# stays tiny (~120 tokens) so the embedding table is cheap.

_SHONA_MULTI = (
    # 3-char clusters
    "dzv", "mbw", "nzv", "tsv",
    # 2-char clusters — breathy
    "bh", "ch", "dh", "mh", "nh", "sh", "vh", "zh",
    # 2-char clusters — prenasalised
    "mb", "nd", "ng", "nj", "ny", "nz",
    # 2-char clusters — whistled sibilants (Shona's signature sounds)
    "sv", "zv", "ts", "dz",
    # 2-char clusters — other standard combinations
    "bv", "dy", "mv", "pf", "sw", "ty",
    # special: n followed by apostrophe (as in n'anga)
    "n'",
)

_SHONA_SINGLES = tuple(
    "a b d e f g h i j k m n o p r s t u v w y z ' -".split()
)

_PUNCTUATION = (",", ".", "?", "!", ":", ";", "\"")
_SPACE = " "
_PAD, _UNK, _BOS, _EOS = "<pad>", "<unk>", "<bos>", "<eos>"
_SPECIAL_TOKENS = (_PAD, _UNK, _BOS, _EOS)

# ═══════════════════ Default Vocabulary Builder ═══════════════════

# The canonical ordering is deterministic: specials first, then multi-char
# tokens sorted by descending length, then singles, then punctuation.
# This ensures the embedding table is consistent across training runs.

def _build_default_vocab():
    seen = {}                           # ordered set (dict preserves order)
    for t in _SPECIAL_TOKENS:
        seen[t] = None
    seen[_SPACE] = None
    for t in sorted(_SHONA_MULTI, key=lambda x: (-len(x), x)):
        seen[t] = None
    for t in sorted(_SHONA_SINGLES):
        seen[t] = None
    for t in _PUNCTUATION:
        seen[t] = None
    return list(seen.keys())

# ═══════════════════ Trie Construction ═══════════════════

# A character trie enables O(k) lookup at each scan position, where k is
# the length of the longest token (at most 3 for Shona).

def _build_trie(tokens):
    trie = {}
    for tok in tokens:
        node = trie
        for ch in tok:
            node = node.setdefault(ch, {})
        node["__end__"] = True
    return trie

# ═══════════════════ Greedy Maximal-Munch Scanner ═══════════════════

# The core tokenisation algorithm.  For each position we walk the trie as
# far as possible, always emitting the longest matching token.  This
# guarantees that "mbw" is consumed as one token rather than "mb" + "w".

def _greedy_scan(text, trie, unk_id, token2id):
    ids = []
    i, n = 0, len(text)
    while i < n:
        node = trie
        last_end = -1
        j = i
        while j < n and text[j] in node:
            node = node[text[j]]
            j += 1
            if "__end__" in node:
                last_end = j
        if last_end > 0:
            tok = text[i:last_end]
            ids.append(token2id.get(tok, unk_id))
            i = last_end
        else:
            ids.append(unk_id)          # char not in trie → <unk>
            i += 1
    return ids

# ═══════════════════ Encoding Interface ═══════════════════

# The public API normalises text first (NFC, lowercase, strip illegal chars)
# then delegates to the trie scanner.  A Numba-compiled fast path is used
# when available, providing ~40× speed-up for large batches.

def encode(self, text, normalize=True):
    if normalize:
        text = self.normalize(text)
    return _greedy_scan(text, self._trie, self.unk_id, self._token2id)

def encode_batch(self, texts, normalize=True):
    if self._numba_kernel is not None:
        return self._encode_batch_numba(texts, normalize)
    return [self.encode(t, normalize) for t in texts]
