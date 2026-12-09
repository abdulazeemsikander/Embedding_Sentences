import dotenv
dotenv.load_dotenv()
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

def find_closest(query, sentences):
    embedding = model.encode(sentences)
    query_embeddings = model.encode(query)

    closest_index = 0
    closest_score = -1
    for index, vector in enumerate(embedding):
        similarity = util.cos_sim(vector, query_embeddings)
        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index]

def main():
    sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day",
    "Today is a rainy day"
]
    query = "That is a sad person"
    
    closest_sentence = find_closest(query, sentences)
    print(f"Closest sentence to '{query}': {closest_sentence}")

if __name__ == "__main__":
    main()