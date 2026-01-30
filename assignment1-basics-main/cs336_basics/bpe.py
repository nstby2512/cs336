import regex as re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pretokenization_example import find_chunk_boundaries


def process_chunck(input_path, start, end, pat, split_pat, special_tokens):
    count = Counter()
    with open(input_path, "rb") as f:
        f.seek(start)   
        raw_chunck = f.read(end - start)
        chunk = raw_chunck.decode('utf-8')
        chunk_split = re.split(split_pat, chunk)  # split by special_tokens
        for part in chunk_split:
            if not part:
                continue
            if part in special_tokens:
                continue
            else:
                matches = re.finditer(pat, part)
                for m in matches:
                    count[m.group().encode('utf-8')] += 1 # bytes
    return count

def BPE(words: Counter):
    '''
    BPE 算法实现部分
    step 1: 初始化, 先把所有的字符对儿匹配出来, 一个counter用来记录merge_pair和对应的数目, 一个dict记录每个pair在的词
    step 2: 每一轮修改最高数目的merge_pair, 并根据它的单词修改它的邻居
    step 3: 直到最高数目的merge_pair = 1
    '''
    pair = Counter()
    words_per_pair = defaultdict(set)
    word_slice = defaultdict(list)
    for word, freq in words.items():
        word_slice[word] = [i for i in word]
        for i in range(len(word) - 1):
            pair[word[i], word[i + 1]] += freq
            words_per_pair[word[i], word[i + 1]].add(word)

    if not pair:
        return
    most_common = pair.most_common(1)[0]
    while most_common[1] > 1:
        left, right = most_common[0]
        new_item = left + right
        words_to_process = list(words_per_pair[left, right])
        for w in words_to_process:
            mark = []
            for i in range(len(word_slice[w]) - 1):
                if word_slice[w][i] == left and word_slice[w][i + 1] == right:
                    if i > 0:
                        l = word_slice[w][i - 1]
                        words_per_pair[l, new_item].add(w)
                        pair[l, new_item] += words[w]
                        pair[l, left] -= words[w]
                        if pair[l, left] <= 0:
                            del pair[l, left]
                            if (l, left) in words_per_pair:
                                del words_per_pair[l, left]
                    if i + 2 < len(word_slice[w]):
                        r = word_slice[w][i + 2]
                        words_per_pair[new_item, r].add(w)
                        pair[new_item, r] += words[w]
                        pair[right, r] -= words[w]
                        if pair[right, r] <= 0:
                            del pair[right, r]
                            if (right, r) in words_per_pair:
                                del words_per_pair[right, r]
                    mark.append(i)
            # slice
            for i in reversed(mark):
                word_slice[w][i] = word_slice[w][i] + word_slice[w][i + 1]
                del word_slice[w][i + 1]
        del pair[left, right]
        del words_per_pair[left, right]
        if pair:
            most_common = pair.most_common(1)[0]
        else:
            break
    return pair


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) \
    -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]: 
    
    V = [bytes(i for i in range(256))] + special_tokens
    total_count = Counter()

    # regex
    pat = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    split_pat = "(" + "|".join(map(re.escape, special_tokens)) + ")"

    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        chunck_boundaries = [[boundaries[i], boundaries[i + 1]] for i in range(len(boundaries) - 1)]
        args = [(input_path, chunck_boundaries[i][0], chunck_boundaries[i][1], pat, split_pat, special_tokens )for i in range(len(chunck_boundaries))]
        with Pool(num_processes) as pool:
            results = pool.starmap(process_chunck, args)
        for res in results:
            total_count.update(res)
        merge_pair = BPE(total_count)
        
    return merge_pair



# test
if __name__ == "__main__":
    cnt = train_bpe('data/TinyStoriesV2-GPT4-train.txt', 0, ['<|endoftext|>'])