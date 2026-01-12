import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from gensim.models import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity

MAX_VOCAB = 50000
EMBED_DIM = 50
WINDOW_SIZE = 2
NEG_SAMPLES = 5
BATCH_SIZE = 512
EPOCHS = 1

with open("text8", "r", encoding="utf-8") as f:
    words = f.read().split()[:5_000_000]

counts = Counter(words)
most_common = counts.most_common(MAX_VOCAB - 1)

vocab = [w for w, _ in most_common]
vocab.append("<UNK>")

word2id = {w: i for i, w in enumerate(vocab)}
id2word = {i: w for w, i in word2id.items()}

word_ids = np.array([word2id.get(w, word2id["<UNK>"]) for w in words])

freqs = np.array([counts[w] for w in vocab], dtype=np.float32)
freqs = freqs ** 0.75
unigram_dist = freqs / freqs.sum()

def negative_sampling(batch_size, k):
    return np.random.choice(len(vocab), size=(batch_size, k), p=unigram_dist)

class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim)
        self.out_embed = nn.Embedding(vocab_size, dim)

    def forward(self, center, context, negatives):
        v = self.in_embed(center)
        u_pos = self.out_embed(context)
        u_neg = self.out_embed(negatives)

        pos_score = torch.sum(v * u_pos, dim=1)
        neg_score = torch.bmm(u_neg, v.unsqueeze(2)).squeeze()

        loss = -torch.mean(
            torch.log(torch.sigmoid(pos_score)) +
            torch.sum(torch.log(torch.sigmoid(-neg_score)), dim=1)
        )
        return loss

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SkipGramNS(len(vocab), EMBED_DIM).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.003)

MAX_STEPS = 2000

for epoch in range(EPOCHS):
    steps = 0
    for i in range(WINDOW_SIZE, len(word_ids) - WINDOW_SIZE, BATCH_SIZE):
        if steps >= MAX_STEPS:
            break
        steps += 1
        centers = []
        contexts = []

        for j in range(i, min(i + BATCH_SIZE, len(word_ids) - WINDOW_SIZE)):
            for w in range(j - WINDOW_SIZE, j + WINDOW_SIZE + 1):
                if w != j:
                    centers.append(word_ids[j])
                    contexts.append(word_ids[w])

        if not centers:
            continue

        center = torch.tensor(centers).to(device)
        context = torch.tensor(contexts).to(device)
        negatives = torch.tensor(
            negative_sampling(len(centers), NEG_SAMPLES)
        ).to(device)

        optimizer.zero_grad()
        loss = model(center, context, negatives)
        loss.backward()
        optimizer.step()

embeddings = model.in_embed.weight.detach().cpu().numpy()

gensim_model = KeyedVectors.load_word2vec_format(
    "GoogleNews-vectors-negative300.bin.gz", binary=True
)



def analogy(a, b, c, topk=5):
    if a not in word2id or b not in word2id or c not in word2id:
        return None
    target = embeddings[word2id[b]] - embeddings[word2id[a]] + embeddings[word2id[c]]
    sims = cosine_similarity(target.reshape(1, -1), embeddings)[0]
    best = np.argsort(-sims)
    return [id2word[i] for i in best if id2word[i] not in [a, b, c]][:topk]

print("king - man + woman:", analogy("man", "king", "woman"))

def bias_score(word, male, female):
    if word not in word2id:
        return None
    w = embeddings[word2id[word]]
    m = np.mean([embeddings[word2id[x]] for x in male if x in word2id], axis=0)
    f = np.mean([embeddings[word2id[x]] for x in female if x in word2id], axis=0)
    return cosine_similarity(w.reshape(1, -1), (m - f).reshape(1, -1))[0][0]

male_words = ["he", "man", "male"]
female_words = ["she", "woman", "female"]

print("Bias doctor:", bias_score("doctor", male_words, female_words))
print("Bias nurse:", bias_score("nurse", male_words, female_words))
