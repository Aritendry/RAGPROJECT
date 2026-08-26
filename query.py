"""
query.py
========

Interrogation de l'assistant RAG.

Rôle
----
1. Prend une question posée par l'utilisateur.
2. Effectue le *retrieval* (recherche des k fragments les plus pertinents)
   dans la base ChromaDB via l'embedding de la question.
3. Construit un prompt augmenté : contexte (les fragments retrouvés) + question.
   Le système demande explicitement de ne répondre QUE d'après le contexte,
   et de l'indiquer si l'information est absente (anti-hallucination).
4. Appelle l'API OpenRouter (compatible OpenAI) pour générer la réponse.
5. Affiche la réponse ainsi que les sources (fragments) utilisés.

Exemple d'utilisation
---------------------
    python query.py "Comment poser un jour de congé ?"
"""

import argparse
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------
# Constantes / configuration
# ---------------------------------------------------------------
# Répertoire de persistance ChromaDB (défini dans indexer.py).
CHROMA_DIR = Path(__file__).parent / "chroma_db"

# Nom de la collection vectorielle.
COLLECTION_NAME = "documents_internes"

# Modèle d'embedding — doit correspondre à celui utilisé à l'indexation.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Nombre de fragments (top-k) à retrouver.
TOP_K = 4

# Endpoint OpenRouter — API compatible OpenAI.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Modèle LLM utilisé pour la génération via OpenRouter.
# Le nom du modèle est lu depuis la variable MODEL_OPENROUTER du fichier .env
# (format : "fournisseur/nom-du-modèle"). Valeur de repli ci-dessous.
MODEL_ENV = "MODEL_OPENROUTER"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"


def get_llm_model() -> str:
    """Retourne le modèle OpenRouter, depuis le .env ou la valeur par défaut."""
    return os.getenv(MODEL_ENV, DEFAULT_MODEL).strip() or DEFAULT_MODEL

# Prompt système : garantit une réponse strictement fondée sur le contexte.
SYSTEM_PROMPT = (
    "Tu es un assistant interne qui répond uniquement à partir du contexte "
    "fourni. Règles :\n"
    "- Réponds en français.\n"
    "- Utilise exclusivement les informations présentes dans le contexte.\n"
    "- Si l'information demandée est ABSENTE du contexte, réponds clairement : "
    "'Je ne dispose pas de cette information dans la base documentaire.'\n"
    "- N'invente jamais de faits, chiffres ou procédures.\n"
    "- Cite si possible la source du contexte dont tu tires ta réponse."
)


def interroger_bdd(question: str, top_k: int):
    """
    Prépare le client ChromaDB, le modèle d'embedding et la collection,
    puis retourne les `top_k` fragments les plus pertinents pour la question.

    :param question: question posée par l'utilisateur.
    :param top_k: nombre de fragments à retourner.
    :return: dictionnaire {'ids', 'documents', 'distances', 'metadatas'} de ChromaDB.
    """
    modele = SentenceTransformer(EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    # Embedding de la question + requête vectorielle.
    embedding_question = modele.encode(question, normalize_embeddings=True).tolist()
    resultats = collection.query(
        query_embeddings=[embedding_question],
        n_results=top_k,
        include=["documents", "distances", "metadatas"],
    )

    return resultats


def construire_prompt(question: str, documents: list[str], sources: list[str]) -> str:
    """
    Construit le prompt « augmenté » = contexte + question.

    :param question: question de l'utilisateur.
    :param documents: contenu des fragments retrouvés.
    :param sources: noms des fichiers source correspondants.
    :return: prompt final envoyé au LLM.
    """
    # Affiche le contexte de façon lisible (numéroté + source).
    contexte = "\n\n".join(
        f"[Fragment {i + 1} — source : {sources[i]}]\n{doc}"
        for i, doc in enumerate(documents)
    )

    prompt = (
        f"CONTEXTE DOCUMENTAIRE :\n{contexte}\n\n"
        f"QUESTION DE L'UTILISATEUR :\n{question}\n\n"
        "À partir du CONTEXTE ci-dessus uniquement, réponds à la QUESTION."
    )
    return prompt


def appeler_openrouter(prompt: str) -> str:
    """
    Appelle l'API OpenRouter pour générer la réponse.

    :param prompt: prompt augmenté construit précédemment.
    :return: texte de la réponse générée.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "ta_cle_a_remplacer":
        raise RuntimeError(
            "OPENROUTER_API_KEY manquante ou non configurée dans le fichier .env."
        )

    # Client OpenAI pointant vers OpenRouter (API compatible).
    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    modele = get_llm_model()
    print(f"  → génération via OpenRouter ({modele})…")
    reponse = client.chat.completions.create(
        model=modele,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return reponse.choices[0].message.content.strip()


def question_rag(question: str, top_k: int = TOP_K) -> None:
    """
    Pipeline complet : retrieval → prompt → génération → affichage.

    :param question: question de l'utilisateur.
    :param top_k: nombre de fragments retrouvés.
    """
    print("=== Assistant RAG — Documents internes ===\n")

    # 1. Retrieval
    print("1) Recherche des fragments pertinents…")
    resultats = interroger_bdd(question, top_k)

    ids = resultats["ids"][0]
    documents = resultats["documents"][0]
    distances = resultats["distances"][0]
    metadatas = resultats["metadatas"][0]

    sources = [meta["source"] for meta in metadatas]

    print(f"   → {len(documents)} fragment(s) retrouvé(s).")

    # 2. Construction du prompt
    print("2) Construction du prompt augmenté…")
    prompt = construire_prompt(question, documents, sources)

    # 3. Génération via OpenRouter
    print("3) Appel au LLM…")
    reponse = appeler_openrouter(prompt)

    # 4. Affichage des résultats
    print("\n" + "=" * 70)
    print(f"QUESTION : {question}")
    print("=" * 70)
    print("\nRÉPONSE :")
    print("-" * 70)
    print(reponse)
    print("-" * 70)

    print("\nSOURCES / FRAGMENTS UTILISÉS :")
    for i, (fid, src, dist) in enumerate(zip(ids, sources, distances)):
        # Une distance faible = fragment très pertinent.
        print(f"  [{i + 1}] {src} (distance={dist:.4f})")
        print(f"      extrait : {documents[i][:140]}…\n")


def main() -> None:
    """Point d'entrée du script d'interrogation."""
    load_dotenv()  # charge OPENROUTER_API_KEY depuis le fichier .env.

    parser = argparse.ArgumentParser(description="Questionne l'assistant RAG (retrieval + génération).")
    parser.add_argument("question", type=str, help="Question à poser à l'assistant.")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"Nombre de fragments (défaut : {TOP_K}).")
    args = parser.parse_args()

    question_rag(args.question, args.top_k)


class AssistantRAG:
    """
    Assistant RAG réutilisable (mode interactif / serveur).

    La classe charge le modèle d'embedding et le client OpenRouter UNE seule fois à
    l'instanciation, puis permet de poser plusieurs questions sans recharger les
    modèles (gain de temps significatif par rapport aux appels one-shot).
    """

    def __init__(self, top_k: int = TOP_K):
        # Modèle d'embedding partagé (chargé une seule fois).
        print("Chargement du modèle d'embedding…")
        self.modele = SentenceTransformer(EMBEDDING_MODEL)

        # Client ChromaDB partagé.
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)

        self.top_k = top_k

        # Client OpenRouter (préparé une seule fois).
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key or api_key == "ta_cle_a_remplacer":
            raise RuntimeError(
                "OPENROUTER_API_KEY manquante ou non configurée dans le fichier .env."
            )
        self._client_llm = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
        self.modele_llm = get_llm_model()

    def poser_question(self, question: str) -> dict:
        """
        Pose une question et retourne un dictionnaire structuré de résultats.

        :param question: question de l'utilisateur.
        :return: dict avec les clés question, reponse, sources, extraits, distances.
        """
        # 1. Retrieval
        embedding_question = self.modele.encode(question, normalize_embeddings=True).tolist()
        resultats = self.collection.query(
            query_embeddings=[embedding_question],
            n_results=self.top_k,
            include=["documents", "distances", "metadatas"],
        )

        documents = resultats["documents"][0]
        distances = resultats["distances"][0]
        sources = [meta["source"] for meta in resultats["metadatas"][0]]

        # 2. Prompt augmenté
        prompt = construire_prompt(question, documents, sources)

        # 3. Génération
        reponse_llm = self._client_llm.chat.completions.create(
            model=self.modele_llm,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        reponse = reponse_llm.choices[0].message.content.strip()

        return {
            "question": question,
            "reponse": reponse,
            "sources": sources,
            "extraits": documents,
            "distances": distances,
        }


if __name__ == "__main__":
    main()
