

import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from indexer import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    indexer_documents,
    load_documents,
)

# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------
INDEXER = Path(__file__).parent / "indexer.py"
TEST_QUESTIONS = Path(__file__).parent / "test_questions.py"

# Charge les variables d'environnement (clé API + modèle) depuis le .env.
load_dotenv()


def base_est_indexee() -> bool:
    """
    Vérifie si la base ChromaDB existe et contient au moins un fragment.

    :return: True si la collection existe et est non vide, sinon False.
    """
    if not CHROMA_DIR.exists():
        return False
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        noms = {c.name for c in client.list_collections()}
        if COLLECTION_NAME not in noms:
            return False
        return client.get_collection(name=COLLECTION_NAME).count() > 0
    except Exception:
        return False


def indexer_automatiquement() -> None:
    """
    Indexe automatiquement les documents si la base est absente ou vide.

    Rend le projet « clonable et utilisable » en une commande : après un
    git clone + pip install, lancer main.py suffit.
    """
    if base_est_indexee():
        print("✔ Base documentaire déjà indexée, rien à faire.")
        return

    print("\n⚠ Aucune base indexée détectée — lancement automatique de l'indexation…")
    try:
        documents = load_documents(DATA_DIR)
        # Paramètres cohérents avec les valeurs par défaut d'indexer.py.
        indexer_documents(documents, chunk_size=600, overlap=100)
        print("✔ Indexation automatique terminée.\n")
    except Exception as err:
        print(f"✘ Indexation automatique impossible : {err}")
        print("  Vérifiez que le dossier data/ contient des documents texte.")


def afficher_banniere() -> None:
    """Affiche un titre clair pour la console."""
    print("=" * 60)
    print("   ASSISTANT RAG — Base documentaire interne")
    print("=" * 60)


def afficher_menu() -> None:
    """Affiche les options disponibles."""
    print("\nMenu :")
    print("  1) Indexer les documents (ChromaDB)")
    print("  2) Poser une question (mode dialogue)")
    print("  3) Lancer la suite de tests")
    print("  4) Quitter")


def lancer_indexation() -> None:
    """Ré-indexe les documents dans ChromaDB (action manuelle du menu)."""
    print("\n--- Indexation des documents ---")
    code = subprocess.run([sys.executable, str(INDEXER)], check=False)
    if code.returncode == 0:
        print("\n✔ Indexation terminée avec succès.")
    else:
        print("\n✘ L'indexation a échoué (voir messages ci-dessus).")


def mode_dialogue() -> None:
    """
    Mode conversationnel : pose plusieurs questions à la suite.
    Les modèles (embedding + LLM) sont chargés une seule fois.
    """
    from query import AssistantRAG

    print("\n--- Mode dialogue ---")
    print("Tapez votre question, ou 'quit'/Ctrl+C pour revenir au menu.\n")

    try:
        assistant = AssistantRAG()
    except Exception as err:  # ex. clé API manquante
        print(f"\n✘ Impossible d'initialiser l'assistant : {err}")
        print("  Vérifiez votre clé dans le fichier .env.")
        return

    print(f"✔ Assistant prêt (modèle LLM : {assistant.modele_llm}).\n")

    while True:
        try:
            question = input("Votre question > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFin du mode dialogue.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Fin du mode dialogue.")
            break

        print("\n  → recherche des fragments pertinents…")
        try:
            resultat = assistant.poser_question(question)

            print("\n" + "-" * 60)
            print(f"QUESTION : {resultat['question']}")
            print("-" * 60)
            print("\nRÉPONSE :")
            print(resultat["reponse"])
            print("\nSOURCES / FRAGMENTS UTILISÉS :")
            for i, (src, dist) in enumerate(
                zip(resultat["sources"], resultat["distances"])
            ):
                print(f"  [{i + 1}] {src} (distance={dist:.4f})")
                print(f"      extrait : {resultat['extraits'][i][:140]}…\n")
        except Exception as err:
            print(f"✘ Erreur lors de la génération : {err}")
            print("  Vérifiez votre connexion et votre clé OpenRouter.")


def lancer_tests() -> None:
    """Exécute la suite de tests automatisée."""
    print("\n--- Suite de tests ---")
    code = subprocess.run([sys.executable, str(TEST_QUESTIONS)], check=False)
    if code.returncode != 0:
        print("\n✘ La suite de tests s'est terminée avec des erreurs.")


def main() -> None:
    """Boucle principale du menu."""
    afficher_banniere()
    indexer_automatiquement()  # ← build automatique après un clone

    while True:
        afficher_menu()
        try:
            choix = input("\nVotre choix > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir !")
            break

        if choix == "1":
            lancer_indexation()
        elif choix == "2":
            mode_dialogue()
        elif choix == "3":
            lancer_tests()
        elif choix == "4":
            print("Au revoir !")
            break
        else:
            print("Choix invalide. Veuillez saisir 1, 2, 3 ou 4.")


if __name__ == "__main__":
    main()
